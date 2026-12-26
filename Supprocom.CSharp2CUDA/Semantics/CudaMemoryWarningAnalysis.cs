using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// Emits default-Warning memory and concurrency diagnostics (CS2CUDA055–CS2CUDA060)
/// on modules that otherwise transpile cleanly. Never aborts transpilation.
/// </summary>
internal sealed partial class CudaMemoryWarningAnalysis(
    CudaEmissionPlan plan,
    ImmutableArray<Diagnostic>.Builder diagnostics)
{
    private const int SafeLocalStorageBytes = 4096;
    private const int SafeLocalStorageElements = 1024;
    private const int ScalarRegisterSizeLimit = 8;

    public void Analyze()
    {
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal)
                continue;
            AnalyzeFunction(function);
        }
    }

    private void AnalyzeFunction(CudaFunctionPlan function)
    {
        var root = GetBodyOperation(function);
        if (root is null)
            return;

        var state = new FunctionState(function);
        CollectThreadVaryingLocals(root, state);
        CheckExcessiveLocalStorage(function, root, state);
        WalkOperation(root, state);
    }

    private static IOperation? GetBodyOperation(CudaFunctionPlan function)
    {
        if (function.Syntax.Body is { } block)
            return function.Model.GetOperation(block);
        if (function.Syntax.OperationBodyExpression is { } expression)
            return function.Model.GetOperation(expression);
        return null;
    }

    private void WalkOperation(IOperation operation, FunctionState state)
    {
        switch (operation)
        {
            case IBlockOperation block:
                WalkBlock(block, state);
                return;
            case IVariableDeclarationGroupOperation group:
                foreach (var declaration in group.Declarations)
                    WalkVariableDeclaration(declaration, state);
                return;
            case IVariableDeclarationOperation declaration:
                WalkVariableDeclaration(declaration, state);
                return;
            case IConditionalOperation conditional:
                WalkConditional(conditional, state);
                return;
            case ISwitchOperation switchOperation:
                WalkSwitch(switchOperation, state);
                return;
            case IForLoopOperation forLoop:
                WalkForLoop(forLoop, state);
                return;
            case IWhileLoopOperation whileLoop:
                WalkWhileLoop(whileLoop, state);
                return;
            case IReturnOperation returnOperation:
                WalkReturn(returnOperation, state);
                return;
            case ISimpleAssignmentOperation assignment:
                WalkAssignment(assignment, state);
                return;
            case ICompoundAssignmentOperation compound:
                WalkCompoundAssignment(compound, state);
                return;
            case IIncrementOrDecrementOperation increment:
                WalkIncrement(increment, state);
                return;
            case IInvocationOperation invocation:
                WalkInvocation(invocation, state);
                return;
            case ILocalFunctionOperation:
                // Local functions are analyzed as their own planned functions when emitted.
                return;
            case IAnonymousFunctionOperation:
                return;
        }

        CheckExpressionWarnings(operation, state, isWrite: false);
        foreach (var child in operation.ChildOperations)
            WalkOperation(child, state);
    }

    private void WalkBlock(IBlockOperation block, FunctionState state)
    {
        state.PushScope();
        var savedGuarded = state.IsThreadGuarded;
        foreach (var statement in block.Operations)
        {
            WalkOperation(statement, state);
            if (statement is IConditionalOperation conditional &&
                conditional.WhenFalse is null &&
                IsSingleThreadDisqualifyingGuard(conditional.Condition, state) &&
                AlwaysExits(conditional.WhenTrue))
            {
                state.IsThreadGuarded = true;
            }
        }
        state.IsThreadGuarded = savedGuarded;
        state.PopScope(diagnostics);
    }

    private void WalkConditional(IConditionalOperation conditional, FunctionState state)
    {
        WalkOperation(conditional.Condition, state);
        var savedGuarded = state.IsThreadGuarded;
        if (IsSingleThreadGuard(conditional.Condition, state))
            state.IsThreadGuarded = true;
        WalkOperation(conditional.WhenTrue, state);
        state.IsThreadGuarded = savedGuarded;
        if (conditional.WhenFalse is not null)
        {
            if (IsSingleThreadDisqualifyingGuard(conditional.Condition, state))
                state.IsThreadGuarded = true;
            WalkOperation(conditional.WhenFalse, state);
            state.IsThreadGuarded = savedGuarded;
        }
    }

    private void WalkSwitch(ISwitchOperation switchOperation, FunctionState state)
    {
        WalkOperation(switchOperation.Value, state);
        var savedGuarded = state.IsThreadGuarded;
        var switchOnThreadCoord = IsThreadVarying(switchOperation.Value, state);
        foreach (var section in switchOperation.Cases)
        {
            state.PushScope();
            state.IsThreadGuarded = savedGuarded || (switchOnThreadCoord && HasOnlySingleValueClauses(section));
            foreach (var statement in section.Body)
                WalkOperation(statement, state);
            state.PopScope(diagnostics);
        }
        state.IsThreadGuarded = savedGuarded;
    }

    private void WalkForLoop(IForLoopOperation loop, FunctionState state)
    {
        state.PushScope();
        foreach (var before in loop.Before)
            WalkOperation(before, state);
        if (loop.Condition is not null)
            WalkOperation(loop.Condition, state);
        WalkOperation(loop.Body, state);
        foreach (var after in loop.AtLoopBottom)
            WalkOperation(after, state);
        state.PopScope(diagnostics);
    }

    private void WalkWhileLoop(IWhileLoopOperation loop, FunctionState state)
    {
        state.PushScope();
        if (loop.Condition is not null && loop.ConditionIsTop)
            WalkOperation(loop.Condition, state);
        WalkOperation(loop.Body, state);
        if (loop.Condition is not null && !loop.ConditionIsTop)
            WalkOperation(loop.Condition, state);
        state.PopScope(diagnostics);
    }

    private void WalkVariableDeclaration(IVariableDeclarationOperation declaration, FunctionState state)
    {
        foreach (var declarator in declaration.Declarators)
        {
            var local = declarator.Symbol;
            state.DeclareLocal(local);
            var initializer = declarator.Initializer?.Value;
            if (initializer is not null)
            {
                if (local.RefKind == RefKind.None)
                    WalkOperation(initializer, state);
                RegisterLocalBinding(local, initializer, state);
            }
            else if (CudaEmissionPlan.IsSkipLocalsInit(local) && local.RefKind == RefKind.None)
            {
                state.MarkUninitialized(local, local.Name, isShared: false);
            }
            else if (TryGetStoragePlanForLocal(local) is { } storage)
            {
                RegisterCudaStorage(local, storage, state);
            }
        }
    }

    private void RegisterLocalBinding(ILocalSymbol local, IOperation initializer, FunctionState state)
    {
        var unwrapped = UnwrapExpression(initializer);
        if (TryGetStoragePlanForLocal(local) is { } storage)
        {
            RegisterCudaStorage(local, storage, state);
            return;
        }
        if (TryGetEmulationSharedInfo(unwrapped, out var sharedName, out var sharedLength))
        {
            var key = SharedKey(sharedName);
            state.BindAlias(local, key);
            if (!state.InitializedKeys.Contains(key))
                state.MarkUninitializedKey(key, sharedName, isShared: true);
            if (sharedLength > 0)
                state.KnownLengths[local] = new BoundedStorage(sharedName, sharedLength, 0, GetPointeeOrElementSize(local.Type));
            if (local.Type is IPointerTypeSymbol)
                state.SharedLocals.Add(local);
            else if (sharedName.Length > 0)
                state.SharedViewLocals.Add(local);
            return;
        }
        if (unwrapped is IInvocationOperation dynamicView &&
            plan.IsCudaDynamicSharedViewMethod(dynamicView.TargetMethod) &&
            dynamicView.Arguments.Length >= 1 &&
            ResolveAliasKey(dynamicView.Arguments[0].Value, state) is { } rawKey)
        {
            state.BindAlias(local, rawKey);
            state.SharedLocals.Add(local);
            return;
        }
        if (TryGetStackAllocLength(unwrapped, state.Function.Model, out var stackLength, out var hasInitializers))
        {
            if (local.Type is IPointerTypeSymbol)
                state.KnownLengths[local] = new BoundedStorage(local.Name, stackLength, 0, GetPointeeOrElementSize(local.Type));
            if (!hasInitializers && CudaEmissionPlan.IsSkipLocalsInit(local))
                state.MarkUninitialized(local, local.Name, isShared: false);
            return;
        }
        if (local.Type is IPointerTypeSymbol)
        {
            BindPointerFacts(local, initializer, state);
        }
        else if (local.RefKind != RefKind.None && unwrapped is ILocalReferenceOperation refSource)
        {
            state.BindAlias(local, state.Aliases.TryGetValue(refSource.Local, out var refAlias) ? refAlias : refSource.Local);
        }
        else if (unwrapped is ILocalReferenceOperation sourceLocal &&
                 state.Aliases.TryGetValue(sourceLocal.Local, out var sourceAlias))
        {
            state.BindAlias(local, sourceAlias);
        }
    }

    private void RegisterCudaStorage(ILocalSymbol local, CudaStoragePlan storage, FunctionState state)
    {
        state.SharedLocals.Add(local);
        state.MarkUninitialized(local, local.Name, isShared: true);
        if (storage.Kind == CudaStorageKind.SharedArray && storage.Length > 0)
        {
            plan.TryGetTypeLayout(storage.ElementType, out var elemSize, out _);
            state.KnownLengths[local] = new BoundedStorage(local.Name, storage.Length, 0, elemSize);
        }
    }

    private void BindPointerFacts(ILocalSymbol local, IOperation initializer, FunctionState state)
    {
        if (ResolveBoundedStorage(initializer, state) is { } bounded)
            state.KnownLengths[local] = bounded;
        if (ResolveAliasKey(initializer, state) is { } alias)
        {
            state.BindAlias(local, alias);
            if (IsSharedSource(initializer, state))
                state.SharedLocals.Add(local);
        }
        if (IsGlobalPointerSource(initializer, state))
            state.GlobalLocals.Add(local);
        if (ResolvePointerAlignment(initializer, state) is { } alignInfo)
            state.Alignments[local] = alignInfo;
        var targets = CollectLocalTargets(initializer, state);
        if (targets.Count > 0)
            state.SetPointsTo(local, targets);
    }

    private void WalkReturn(IReturnOperation returnOperation, FunctionState state)
    {
        if (returnOperation.ReturnedValue is not { } value)
            return;
        WalkOperation(value, state);
        if (state.Function.Symbol.ReturnType is IPointerTypeSymbol)
        {
            foreach (var target in CollectLocalTargets(value, state))
                ReportDangling(target, value.Syntax.GetLocation(), state);
        }
    }

    private void WalkAssignment(ISimpleAssignmentOperation assignment, FunctionState state)
    {
        WalkOperation(assignment.Value, state);
        var target = assignment.Target;
        CheckTargetBeforeWrite(target, state, assignment.Value);
        CheckRaceOnWrite(target, state);

        if (UnwrapExpression(target) is ILocalReferenceOperation localRef)
        {
            var local = localRef.Local;
            state.MarkInitialized(local);
            if (local.Type is IPointerTypeSymbol)
            {
                state.ClearPointerFacts(local);
                BindPointerFacts(local, assignment.Value, state);
            }
            return;
        }

        if (IsCallerMemoryWrite(target, state))
        {
            foreach (var escaped in CollectLocalTargets(assignment.Value, state))
                ReportDangling(escaped, assignment.Syntax.GetLocation(), state);
        }

        MarkTargetWritten(target, state);
    }

    private void WalkCompoundAssignment(ICompoundAssignmentOperation compound, FunctionState state)
    {
        WalkOperation(compound.Value, state);
        CheckExpressionWarnings(compound.Target, state, isWrite: true);
        CheckRaceOnWrite(compound.Target, state);
        MarkTargetWritten(compound.Target, state);
        if (UnwrapExpression(compound.Target) is ILocalReferenceOperation localRef &&
            localRef.Local.Type is IPointerTypeSymbol)
        {
            if (TryGetConstantInt(compound.Value, out var delta) &&
                state.KnownLengths.TryGetValue(localRef.Local, out var bounded))
            {
                var signedDelta = compound.OperatorKind == BinaryOperatorKind.Subtract ? -delta : delta;
                state.KnownLengths[localRef.Local] = bounded with { Offset = bounded.Offset + signedDelta };
            }
            else
            {
                state.KnownLengths.Remove(localRef.Local);
            }
            if (TryGetConstantInt(compound.Value, out var alignDelta) &&
                localRef.Local.Type is IPointerTypeSymbol ptr &&
                plan.TryGetTypeLayout(ptr.PointedAtType, out var elemSize, out _) &&
                state.Alignments.TryGetValue(localRef.Local, out var info))
            {
                var byteDelta = (compound.OperatorKind == BinaryOperatorKind.Subtract ? -alignDelta : alignDelta) * elemSize;
                state.Alignments[localRef.Local] = info with { Offset = info.Offset + byteDelta };
            }
            else
            {
                state.Alignments.Remove(localRef.Local);
            }
        }
    }

    private void WalkIncrement(IIncrementOrDecrementOperation increment, FunctionState state)
    {
        CheckExpressionWarnings(increment.Target, state, isWrite: true);
        CheckRaceOnWrite(increment.Target, state);
        MarkTargetWritten(increment.Target, state);
        if (UnwrapExpression(increment.Target) is ILocalReferenceOperation localRef &&
            localRef.Local.Type is IPointerTypeSymbol)
        {
            var step = increment.Kind == OperationKind.Increment ? 1 : -1;
            if (state.KnownLengths.TryGetValue(localRef.Local, out var bounded))
                state.KnownLengths[localRef.Local] = bounded with { Offset = bounded.Offset + step };
            if (localRef.Local.Type is IPointerTypeSymbol ptr &&
                plan.TryGetTypeLayout(ptr.PointedAtType, out var elemSize, out _) &&
                state.Alignments.TryGetValue(localRef.Local, out var info))
            {
                state.Alignments[localRef.Local] = info with { Offset = info.Offset + (step * elemSize) };
            }
        }
    }

    private void WalkInvocation(IInvocationOperation invocation, FunctionState state)
    {
        var method = invocation.TargetMethod;
        if (TryGetEmulationSharedInfo(invocation, out var sharedName, out var sharedLength))
        {
            var key = SharedKey(sharedName);
            if (sharedLength == 0 && !state.InitializedKeys.Contains(key))
                state.MarkUninitializedKey(key, sharedName, isShared: true);
            return;
        }
        if (IsSpanClearingOrFillingCall(invocation, out var destination))
        {
            if (invocation.Instance is not null && !ReferenceEquals(invocation.Instance, destination))
                WalkOperation(invocation.Instance, state);
            foreach (var argument in invocation.Arguments)
            {
                if (!ReferenceEquals(argument.Value, destination))
                    WalkOperation(argument.Value, state);
            }
            MarkTargetWritten(destination, state);
            return;
        }
        if (invocation.Instance is not null)
            WalkOperation(invocation.Instance, state);

        var isAtomic = plan.IsAtomicMethod(method);
        var isDynamicSharedView = plan.IsCudaDynamicSharedViewMethod(method);
        var isVolatileStore = plan.IsCudaVolatileStoreMethod(method) ||
            (CudaEmulationMetadata.TryGetMethodCallPlan(method, out var emu) &&
             emu.Kind == CudaCallKind.EmulationVolatileStore);

        if (isVolatileStore && invocation.Arguments.Length >= 1)
            CheckRaceOnRawPointerWrite(invocation.Arguments[0].Value, state);

        if (isAtomic && invocation.Instance is not null)
            MarkTargetWritten(invocation.Instance, state);

        foreach (var argument in invocation.Arguments)
        {
            var value = argument.Value;
            var parameter = argument.Parameter;
            if (isDynamicSharedView && parameter?.Ordinal == 0)
                continue;
            var writesArg = !isDynamicSharedView && parameter is not null &&
                (parameter.RefKind is RefKind.Ref or RefKind.Out ||
                 isVolatileStore && parameter.Ordinal == 0 ||
                 (parameter.Type is IPointerTypeSymbol &&
                  !plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName)));
            if (writesArg || isAtomic)
            {
                CheckExpressionWarnings(value, state, isWrite: writesArg);
                MarkTargetWritten(value, state);
                foreach (var child in value.ChildOperations)
                    WalkOperation(child, state);
            }
            else
            {
                WalkOperation(value, state);
            }
        }
    }

    private void CheckTargetBeforeWrite(IOperation target, FunctionState state, IOperation assignedValue)
    {
        _ = assignedValue;
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef &&
            localRef.Local.Type is not IPointerTypeSymbol)
        {
            // Direct overwrite of a scalar local does not read it.
            return;
        }
        CheckOutOfBounds(target, state, isWrite: true);
        CheckDanglingUse(target, state);
        if (target is IPropertyReferenceOperation or IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation)
        {
            if (GetElementBase(target) is { } elementBase)
                CheckDanglingUse(elementBase, state);
            foreach (var child in target.ChildOperations)
            {
                if (!ReferenceEquals(child, GetElementBase(target)))
                    WalkOperation(child, state);
            }
        }
        else if (CudaStorageAnalysis.IsPointerElement(target))
        {
            if (target.Syntax is ElementAccessExpressionSyntax elementSyntax &&
                state.Function.Model.GetOperation(elementSyntax.Expression) is { } elementBase)
            {
                CheckDanglingUse(elementBase, state);
            }
            foreach (var child in target.ChildOperations.Skip(1))
                WalkOperation(child, state);
        }
        else if (CudaStorageAnalysis.IsPointerIndirection(target))
        {
            foreach (var child in target.ChildOperations)
                CheckDanglingUse(child, state);
        }
        else if (target is IFieldReferenceOperation { Instance: { } instance })
        {
            WalkOperation(instance, state);
        }
    }

    private void CheckExpressionWarnings(IOperation operation, FunctionState state, bool isWrite)
    {
        CheckOutOfBounds(operation, state, isWrite);
        CheckDanglingUse(operation, state);
        CheckMisalignedCast(operation, state);
        if (!isWrite)
            CheckUninitializedRead(operation, state);
    }

    private void CheckOutOfBounds(IOperation operation, FunctionState state, bool isWrite)
    {
        if (!TryExtractPointerIndexAccess(operation, state, out var bounded, out var index))
            return;
        var effectiveIndex = bounded.Offset + index;
        if (effectiveIndex >= 0 && effectiveIndex < bounded.Length)
            return;
        if (!state.ReportedOob.Add(operation.Syntax.Span))
            return;
        var verb = isWrite ? "writes" : "reads";
        var effect = isWrite ? "changes" : "reads";
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.OutOfBoundsAccess,
            operation.Syntax.GetLocation(),
            bounded.Name,
            bounded.Length,
            verb,
            effectiveIndex,
            effect,
            bounded.Length - 1));
    }

    private bool TryExtractPointerIndexAccess(
        IOperation operation,
        FunctionState state,
        out BoundedStorage bounded,
        out long index)
    {
        bounded = default!;
        index = 0;

        if (CudaStorageAnalysis.IsPointerElement(operation) &&
            operation.Syntax is ElementAccessExpressionSyntax { ArgumentList.Arguments.Count: 1 } elementSyntax &&
            state.Function.Model.GetOperation(elementSyntax.Expression) is { } baseOp &&
            state.Function.Model.GetOperation(elementSyntax.ArgumentList.Arguments[0].Expression) is { } idxOp &&
            TryGetConstantInt(idxOp, out index) &&
            ResolveBoundedStorage(baseOp, state) is { } baseBound)
        {
            bounded = baseBound;
            return true;
        }

        if (operation is IArrayElementReferenceOperation { Indices.Length: 1 } arrayElement &&
            TryGetConstantInt(arrayElement.Indices[0], out index) &&
            ResolveBoundedStorage(arrayElement.ArrayReference, state) is { } arrBound)
        {
            bounded = arrBound;
            return true;
        }

        if (operation is IImplicitIndexerReferenceOperation indexer &&
            TryGetConstantInt(indexer.Argument, out index) &&
            indexer.Instance is not null &&
            ResolveBoundedStorage(indexer.Instance, state) is { } idxBound)
        {
            bounded = idxBound;
            return true;
        }

        if (operation is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase, Arguments.Length: 1 } propIndexer &&
            TryGetConstantInt(propIndexer.Arguments[0].Value, out index) &&
            ResolveBoundedStorage(propBase, state) is { } spanBound)
        {
            bounded = spanBound;
            return true;
        }

        if (CudaStorageAnalysis.IsPointerIndirection(operation) &&
            operation.ChildOperations.FirstOrDefault() is { } addrOp &&
            ResolveBoundedStorage(addrOp, state) is { } ptrBound)
        {
            bounded = ptrBound;
            index = 0;
            return true;
        }

        return false;
    }

    private void CheckUninitializedRead(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped is ILocalReferenceOperation localRef)
        {
            // Reading a pointer/shared handle itself is only a read when dereferenced or when it's a scalar value.
            if (localRef.Local.Type is IPointerTypeSymbol &&
                (IsPointerBaseOfIndexOrIndirection(unwrapped) || unwrapped.Parent is IVariableInitializerOperation))
            {
                return;
            }
            if (IsViewOrSpanType(localRef.Local.Type) &&
                unwrapped.Parent is IPropertyReferenceOperation { Property.IsIndexer: true } or IImplicitIndexerReferenceOperation)
            {
                return;
            }
            if (state.TryGetUninitialized(localRef.Local, out var name, out var isShared) &&
                state.ReportedUninitialized.Add(ResolveAliasKey(unwrapped, state) ?? localRef.Local))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), name, isShared);
            }
            return;
        }
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) ||
            CudaStorageAnalysis.IsPointerIndirection(unwrapped) ||
            unwrapped is IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation or
                IPropertyReferenceOperation { Property.IsIndexer: true })
        {
            var baseKey = ResolveAliasKey(unwrapped, state);
            if (baseKey is not null &&
                !state.InitializedKeys.Contains(baseKey) &&
                state.UninitializedKeys.TryGetValue(baseKey, out var baseInfo) &&
                state.ReportedUninitialized.Add(baseKey))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), baseInfo.Name, baseInfo.IsShared);
            }
            return;
        }
        if (TryGetEmulationSharedInfo(unwrapped, out var sharedName, out _))
        {
            var key = SharedKey(sharedName);
            if (state.UninitializedKeys.TryGetValue(key, out var info) &&
                !state.InitializedKeys.Contains(key) &&
                state.ReportedUninitialized.Add(key))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), info.Name, info.IsShared);
            }
        }
    }

    private void ReportUninitialized(Location location, string name, bool isShared)
    {
        var detail = isShared
            ? "Shared memory is not zero-initialized in CUDA. Write to it before reading"
            : "Because [SkipLocalsInit] skips zero-initialization, its initial contents are undefined. Write to it before reading, or remove [SkipLocalsInit]";
        diagnostics.Add(Diagnostic.Create(CudaDiagnostics.UninitializedRead, location, name, detail));
    }

    private void CheckDanglingUse(IOperation operation, FunctionState state)
    {
        if (UnwrapExpression(operation) is not ILocalReferenceOperation localRef ||
            localRef.Local.Type is not IPointerTypeSymbol ||
            !state.DanglingLocals.TryGetValue(localRef.Local, out var deadTarget))
        {
            return;
        }
        // Reassigning p = ... overwrites p without dereferencing the dangling address.
        if (operation.Parent is ISimpleAssignmentOperation assignment && ReferenceEquals(assignment.Target, operation))
            return;
        ReportDangling(deadTarget, operation.Syntax.GetLocation(), state);
    }

    private void ReportDangling(ILocalSymbol target, Location location, FunctionState state)
    {
        if (!state.ReportedDangling.Add((target, location.SourceSpan)))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.DanglingLocalPointer,
            location,
            target.Name,
            state.Function.Symbol.Name));
    }

    private void CheckExcessiveLocalStorage(CudaFunctionPlan function, IOperation root, FunctionState state)
    {
        _ = state;
        long totalBytes = 0;
        long totalElements = 0;
        var seenStackAllocs = new HashSet<SyntaxNode>();
        var seenLocals = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);

        foreach (var node in root.DescendantsAndSelf())
        {
            if (TryGetStackAllocLength(node, function.Model, out var length, out _) &&
                seenStackAllocs.Add(node.Syntax) &&
                node.Type is { } allocType &&
                TryGetElementType(allocType, out var elemType) &&
                plan.TryGetTypeLayout(elemType, out var elemSize, out _))
            {
                totalElements += length;
                totalBytes += (long)length * elemSize;
            }
            else if (node is IVariableDeclaratorOperation declarator &&
                     seenLocals.Add(declarator.Symbol) &&
                     declarator.Symbol.RefKind == RefKind.None &&
                     TryGetStoragePlanForLocal(declarator.Symbol) is null &&
                     declarator.Symbol.Type.IsValueType &&
                     !IsStackAllocInitializer(declarator) &&
                     plan.TryGetTypeLayout(declarator.Symbol.Type, out var size, out _) &&
                     size > ScalarRegisterSizeLimit)
            {
                totalBytes += size;
                totalElements += 1;
            }
        }

        if (totalBytes <= SafeLocalStorageBytes && totalElements <= SafeLocalStorageElements)
            return;

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ExcessiveLocalStorage,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            totalBytes.ToString(CultureInfo.InvariantCulture),
            totalElements.ToString(CultureInfo.InvariantCulture),
            SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)));
    }

    private static bool IsStackAllocInitializer(IVariableDeclaratorOperation declarator) =>
        declarator.Initializer is { Value: { } value } &&
        UnwrapExpression(value).Syntax is StackAllocArrayCreationExpressionSyntax or
            ImplicitStackAllocArrayCreationExpressionSyntax;

    private static bool TryGetElementType(ITypeSymbol type, out ITypeSymbol elementType)
    {
        if (type is IPointerTypeSymbol pointer)
        {
            elementType = pointer.PointedAtType;
            return true;
        }
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
            named.Name is "Span" or "ReadOnlySpan")
        {
            elementType = named.TypeArguments[0];
            return true;
        }
        elementType = null!;
        return false;
    }

    private CudaStoragePlan? TryGetStoragePlanForLocal(ILocalSymbol local)
    {
        foreach (var reference in local.DeclaringSyntaxReferences)
        {
            if (reference.GetSyntax().AncestorsAndSelf().OfType<LocalDeclarationStatementSyntax>().FirstOrDefault() is { } decl &&
                plan.TryGetStorageDeclaration(decl, out var storage))
            {
                return storage;
            }
        }
        return null;
    }

    private static bool TryGetStackAllocLength(
        IOperation operation,
        SemanticModel model,
        out int length,
        out bool hasInitializers)
    {
        var syntax = UnwrapExpression(operation).Syntax;
        if (syntax is StackAllocArrayCreationExpressionSyntax explicitAlloc)
        {
            hasInitializers = explicitAlloc.Initializer is { Expressions.Count: > 0 };
            if (explicitAlloc.Type is ArrayTypeSyntax { RankSpecifiers.Count: 1 } arrayType &&
                arrayType.RankSpecifiers[0].Sizes.Count == 1 &&
                arrayType.RankSpecifiers[0].Sizes[0] is var sizeSyntax &&
                sizeSyntax is not OmittedArraySizeExpressionSyntax &&
                model.GetConstantValue(sizeSyntax) is { HasValue: true, Value: { } raw })
            {
                length = Convert.ToInt32(raw, CultureInfo.InvariantCulture);
                return length >= 0;
            }
            if (explicitAlloc.Initializer is { Expressions.Count: > 0 } init)
            {
                length = init.Expressions.Count;
                return true;
            }
            length = 0;
            return false;
        }
        if (syntax is ImplicitStackAllocArrayCreationExpressionSyntax implicitAlloc)
        {
            hasInitializers = implicitAlloc.Initializer.Expressions.Count > 0;
            length = implicitAlloc.Initializer.Expressions.Count;
            return length >= 0;
        }
        length = 0;
        hasInitializers = false;
        return false;
    }

    private static bool TryGetEmulationSharedInfo(IOperation operation, out string name, out int length)
    {
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped is IInvocationOperation invocation &&
            CudaEmulationMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var emulation))
        {
            if (emulation.Kind == CudaCallKind.EmulationSharedDynamic)
            {
                name = $"__dynamic_shared_{invocation.TargetMethod.TypeArguments.FirstOrDefault()?.Name ?? "bytes"}";
                length = 0;
                return true;
            }
            if (emulation.Kind is CudaCallKind.EmulationShared or CudaCallKind.EmulationSharedArray &&
                invocation.Arguments.FirstOrDefault(static a => a.Parameter?.Ordinal == 0)?.Value.ConstantValue is
                { HasValue: true, Value: string sharedName })
            {
                name = sharedName;
                if (emulation.Kind == CudaCallKind.EmulationSharedArray &&
                    invocation.Arguments.FirstOrDefault(static a => a.Parameter?.Ordinal == 1)?.Value is { } lengthArg &&
                    TryGetConstantInt(lengthArg, out var len) &&
                    len > 0 &&
                    len <= int.MaxValue)
                {
                    length = (int)len;
                }
                else
                {
                    length = 0;
                }
                return true;
            }
        }
        name = string.Empty;
        length = 0;
        return false;
    }

    private int GetPointeeOrElementSize(ITypeSymbol type)
    {
        if (TryGetElementType(type, out var elementType) &&
            plan.TryGetTypeLayout(elementType, out var elemSize, out _))
        {
            return elemSize;
        }
        return 0;
    }

    private BoundedStorage? ResolveBoundedStorage(IOperation operation, FunctionState state)
    {
        switch (operation)
        {
            case IParenthesizedOperation parenthesized:
                return ResolveBoundedStorage(parenthesized.Operand, state);
            case IConversionOperation { Type: IPointerTypeSymbol targetPtr } conversion:
                return RescaleBoundedStorage(ResolveBoundedStorage(conversion.Operand, state), targetPtr.PointedAtType);
            case ILocalReferenceOperation localRef:
                return state.KnownLengths.TryGetValue(localRef.Local, out var localBound) ? localBound : null;
            case IInvocationOperation invocation
                when TryGetEmulationSharedInfo(invocation, out var name, out var length) && length > 0:
                return new BoundedStorage(name, length, 0, GetPointeeOrElementSize(invocation.Type!));
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                {
                    if (ResolveBoundedStorage(binary.LeftOperand, state) is { } leftBound &&
                        TryGetConstantInt(binary.RightOperand, out var rightOffset))
                    {
                        var delta = binary.OperatorKind == BinaryOperatorKind.Subtract ? -rightOffset : rightOffset;
                        return leftBound with { Offset = leftBound.Offset + delta };
                    }
                    if (binary.OperatorKind == BinaryOperatorKind.Add &&
                        ResolveBoundedStorage(binary.RightOperand, state) is { } rightBound &&
                        TryGetConstantInt(binary.LeftOperand, out var leftOffset))
                    {
                        return rightBound with { Offset = rightBound.Offset + leftOffset };
                    }
                    return null;
                }
            default:
                return null;
        }
    }

    private BoundedStorage? RescaleBoundedStorage(BoundedStorage? storage, ITypeSymbol targetPointee)
    {
        if (storage is null)
            return null;
        if (!plan.TryGetTypeLayout(targetPointee, out var targetSize, out _) || targetSize <= 0)
            return null;
        if (storage.ElementSize == targetSize)
            return storage;
        if (storage.ElementSize <= 0)
            return null;
        var totalBytes = (long)storage.Length * storage.ElementSize;
        var offsetBytes = storage.Offset * storage.ElementSize;
        if (offsetBytes % targetSize != 0)
            return null;
        return new BoundedStorage(
            storage.Name,
            (int)(totalBytes / targetSize),
            offsetBytes / targetSize,
            targetSize);
    }

    private static string SharedKey(string name) => "shared:" + name;

    private static object? ResolveAliasKey(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            ILocalReferenceOperation localRef =>
                state.Aliases.TryGetValue(localRef.Local, out var alias) ? alias : localRef.Local,
            IInvocationOperation invocation when TryGetEmulationSharedInfo(invocation, out var name, out _) =>
                SharedKey(name),
            IAddressOfOperation address => ResolveAliasKey(address.Reference, state),
            IFieldReferenceOperation { Instance: { } instance } => ResolveAliasKey(instance, state),
            IArrayElementReferenceOperation arrayElement => ResolveAliasKey(arrayElement.ArrayReference, state),
            IImplicitIndexerReferenceOperation { Instance: { } instance } => ResolveAliasKey(instance, state),
            IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase } => ResolveAliasKey(propBase, state),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                ResolveAliasKey(binary.LeftOperand, state) ?? ResolveAliasKey(binary.RightOperand, state),
            _ when CudaStorageAnalysis.IsPointerElement(unwrapped) &&
                   unwrapped.Syntax is ElementAccessExpressionSyntax element &&
                   state.Function.Model.GetOperation(element.Expression) is { } baseOp =>
                ResolveAliasKey(baseOp, state),
            _ when CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                   unwrapped.ChildOperations.FirstOrDefault() is { } operandOp =>
                ResolveAliasKey(operandOp, state),
            _ => null
        };
    }

    private static void MarkTargetWritten(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef)
            state.MarkInitialized(localRef.Local);
        if (ResolveAliasKey(unwrapped, state) is { } key)
            state.InitializedKeys.Add(key);
    }

    private static bool IsSpanClearingOrFillingCall(IInvocationOperation invocation, out IOperation destination)
    {
        if (invocation.Instance is not null &&
            invocation.TargetMethod.Name is "Clear" or "Fill")
        {
            destination = invocation.Instance;
            return true;
        }
        if (invocation.Instance is not null &&
            invocation.TargetMethod.Name is "CopyTo" or "TryCopyTo" &&
            invocation.Arguments.Length >= 1)
        {
            destination = invocation.Arguments[0].Value;
            return true;
        }
        destination = null!;
        return false;
    }

    private static bool IsPointerBaseOfIndexOrIndirection(IOperation operation)
    {
        if (operation.Parent is { } parent &&
            (CudaStorageAnalysis.IsPointerElement(parent) ||
             CudaStorageAnalysis.IsPointerIndirection(parent) ||
             parent is IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } ||
             parent is IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation))
        {
            return true;
        }
        if (operation.Syntax.Parent is ElementAccessExpressionSyntax element &&
            ReferenceEquals(element.Expression, operation.Syntax))
        {
            return true;
        }
        return false;
    }

    private static IOperation? GetElementBase(IOperation target) => target switch
    {
        IArrayElementReferenceOperation arrayElement => arrayElement.ArrayReference,
        IImplicitIndexerReferenceOperation indexer => indexer.Instance,
        IPropertyReferenceOperation { Property.IsIndexer: true } prop => prop.Instance,
        _ => null
    };

    private static HashSet<ILocalSymbol> CollectLocalTargets(IOperation operation, FunctionState state)
    {
        var result = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped)
        {
            case IAddressOfOperation address:
                if (GetRootLocalOfAddress(address.Reference) is { } target)
                    result.Add(target);
                break;
            case ILocalReferenceOperation localRef when state.PointsTo.TryGetValue(localRef.Local, out var existing):
                result.UnionWith(existing);
                break;
            case IConditionalOperation conditional:
                result.UnionWith(CollectLocalTargets(conditional.WhenTrue, state));
                if (conditional.WhenFalse is not null)
                    result.UnionWith(CollectLocalTargets(conditional.WhenFalse, state));
                break;
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                result.UnionWith(CollectLocalTargets(binary.LeftOperand, state));
                result.UnionWith(CollectLocalTargets(binary.RightOperand, state));
                break;
        }
        return result;
    }

    private static ILocalSymbol? GetRootLocalOfAddress(IOperation target)
    {
        var current = UnwrapExpression(target);
        while (true)
        {
            switch (current)
            {
                case ILocalReferenceOperation localRef:
                    return localRef.Local;
                case IFieldReferenceOperation { Instance: { } instance } field
                    when !CudaStorageAnalysis.IsPointerMember(field):
                    current = UnwrapExpression(instance);
                    continue;
                default:
                    return null;
            }
        }
    }

    private static bool IsCallerMemoryWrite(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is IParameterReferenceOperation parameter &&
            parameter.Parameter.RefKind is RefKind.Ref or RefKind.Out)
        {
            return true;
        }
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            state.Function.Model.GetOperation(element.Expression) is { } baseOp &&
            IsGlobalPointerSource(baseOp, state))
        {
            return true;
        }
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            unwrapped.Syntax is PrefixUnaryExpressionSyntax prefix &&
            state.Function.Model.GetOperation(prefix.Operand) is { } operand &&
            IsGlobalPointerSource(operand, state))
        {
            return true;
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field &&
            CudaStorageAnalysis.IsPointerMember(field) &&
            IsGlobalPointerSource(instance, state))
        {
            return true;
        }
        return false;
    }

    private static IOperation UnwrapExpression(IOperation operation)
    {
        while (operation is IParenthesizedOperation or IConversionOperation)
        {
            operation = operation switch
            {
                IParenthesizedOperation p => p.Operand,
                IConversionOperation c => c.Operand,
                _ => operation
            };
        }
        return operation;
    }

    private static bool TryGetConstantInt(IOperation operation, out long value)
    {
        if (operation.ConstantValue is { HasValue: true, Value: { } raw })
        {
            switch (raw)
            {
                case sbyte v: value = v; return true;
                case byte v: value = v; return true;
                case short v: value = v; return true;
                case ushort v: value = v; return true;
                case int v: value = v; return true;
                case uint v: value = v; return true;
                case long v: value = v; return true;
                case ulong v when v <= long.MaxValue: value = (long)v; return true;
            }
        }
        value = 0;
        return false;
    }

    private static bool AlwaysExits(IOperation? operation) => operation switch
    {
        IReturnOperation or IThrowOperation => true,
        IBlockOperation block when block.Operations.Length > 0 => AlwaysExits(block.Operations[^1]),
        _ => false
    };

    private sealed record BoundedStorage(string Name, int Length, long Offset, int ElementSize);
    private sealed record AlignmentInfo(int BaseAlignment, long Offset);
    private sealed record UninitializedInfo(string Name, bool IsShared);

    private sealed class FunctionState(CudaFunctionPlan function)
    {
        public CudaFunctionPlan Function { get; } = function;
        public bool IsThreadGuarded { get; set; }
        public int ScopeDepth { get; private set; }
        public Dictionary<ILocalSymbol, int> LocalDepths { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, BoundedStorage> KnownLengths { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, AlignmentInfo> Alignments { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, object> Aliases { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<object, UninitializedInfo> UninitializedKeys { get; } = [];
        public HashSet<object> InitializedKeys { get; } = [];
        public Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> PointsTo { get; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, ILocalSymbol> DanglingLocals { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> SharedLocals { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> SharedViewLocals { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> GlobalLocals { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> ThreadVaryingLocals { get; } = new(SymbolEqualityComparer.Default);
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedOob { get; } = [];
        public HashSet<object> ReportedUninitialized { get; } = [];
        public HashSet<(ILocalSymbol, Microsoft.CodeAnalysis.Text.TextSpan)> ReportedDangling { get; } = [];
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedRaces { get; } = [];
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedMisaligned { get; } = [];

        public void PushScope() => ScopeDepth++;

        public void DeclareLocal(ILocalSymbol local) => LocalDepths[local] = ScopeDepth;

        public void PopScope(ImmutableArray<Diagnostic>.Builder _)
        {
            var deadDepth = ScopeDepth;
            ScopeDepth--;
            var dead = LocalDepths
                .Where(pair => pair.Value == deadDepth)
                .Select(static pair => pair.Key)
                .ToHashSet(SymbolEqualityComparer.Default);
            if (dead.Count == 0)
                return;
            foreach (var (pointer, targets) in PointsTo)
            {
                if (dead.Contains(pointer))
                    continue;
                if (targets.FirstOrDefault(target => dead.Contains(target)) is { } deadTarget)
                    DanglingLocals[pointer] = deadTarget;
            }
        }

        public void BindAlias(ILocalSymbol local, object key) => Aliases[local] = key;

        public void MarkUninitialized(ILocalSymbol local, string name, bool isShared) =>
            MarkUninitializedKey(Aliases.TryGetValue(local, out var alias) ? alias : local, name, isShared);

        public void MarkUninitializedKey(object key, string name, bool isShared)
        {
            if (!InitializedKeys.Contains(key))
                UninitializedKeys[key] = new UninitializedInfo(name, isShared);
        }

        public void MarkInitialized(ILocalSymbol local)
        {
            InitializedKeys.Add(local);
            if (Aliases.TryGetValue(local, out var alias))
                InitializedKeys.Add(alias);
        }

        public bool TryGetUninitialized(ILocalSymbol local, out string name, out bool isShared)
        {
            var key = Aliases.TryGetValue(local, out var alias) ? alias : local;
            if (!InitializedKeys.Contains(key) && UninitializedKeys.TryGetValue(key, out var info))
            {
                name = info.Name;
                isShared = info.IsShared;
                return true;
            }
            name = string.Empty;
            isShared = false;
            return false;
        }

        public void SetPointsTo(ILocalSymbol local, HashSet<ILocalSymbol> targets) =>
            PointsTo[local] = targets;

        public void ClearPointerFacts(ILocalSymbol local)
        {
            KnownLengths.Remove(local);
            Alignments.Remove(local);
            Aliases.Remove(local);
            PointsTo.Remove(local);
            DanglingLocals.Remove(local);
            SharedLocals.Remove(local);
            SharedViewLocals.Remove(local);
            GlobalLocals.Remove(local);
        }
    }
}
