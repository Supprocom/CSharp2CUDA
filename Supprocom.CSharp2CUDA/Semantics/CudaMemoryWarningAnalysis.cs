using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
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

    private readonly Dictionary<SyntaxTree, SemanticModel> semanticModels = [];
    private bool? currentUsesFunctionsSyntax;

    public void Analyze()
    {
        foreach (var function in plan.Functions)
        {
            if (function.IsExternal || function.HasAsmAttribute)
                continue;
            AnalyzeFunction(function);
        }
    }

    private void AnalyzeFunction(CudaFunctionPlan function)
    {
        var root = GetBodyOperation(function);
        if (root is null)
            return;

        currentUsesFunctionsSyntax = null;
        var state = new FunctionState(function);
        var candidates = new List<ThreadVaryingCandidate>();
        CollectFunctionFacts(root, function.Model, candidates, out var totalBytes, out var totalElements);
        ResolveThreadVaryingLocals(candidates, state);
        CheckExcessiveLocalStorage(function, totalBytes, totalElements);
        WalkOperation(root, state);
    }

    private SemanticModel GetSemanticModel(SyntaxNode syntax, CudaFunctionPlan function)
    {
        if (ReferenceEquals(syntax.SyntaxTree, function.Model.SyntaxTree))
            return function.Model;
        if (!semanticModels.TryGetValue(syntax.SyntaxTree, out var cached))
        {
            cached = function.Model.Compilation.GetSemanticModel(syntax.SyntaxTree);
            semanticModels[syntax.SyntaxTree] = cached;
        }
        return cached;
    }

    private IOperation? GetCachedOperation(SyntaxNode syntax, FunctionState state)
    {
        if (!state.OperationCache.TryGetValue(syntax, out var operation))
        {
            operation = GetSemanticModel(syntax, state.Function).GetOperation(syntax);
            state.OperationCache[syntax] = operation;
        }
        return operation;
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
        state.PopScope();
    }

    private void WalkConditional(IConditionalOperation conditional, FunctionState state)
    {
        WalkOperation(conditional.Condition, state);
        var entry = state.Clone();
        var singleThreadGuard = IsSingleThreadGuard(conditional.Condition, entry);

        var thenState = entry.Clone();
        if (singleThreadGuard)
            thenState.IsThreadGuarded = true;
        WalkOperation(conditional.WhenTrue, thenState);
        thenState.IsThreadGuarded = entry.IsThreadGuarded;
        var thenExits = AlwaysExits(conditional.WhenTrue);

        if (conditional.WhenFalse is null)
        {
            if (thenExits)
                return;
            var joined = FunctionState.Join(entry, thenState);
            if (singleThreadGuard)
                RecordPendingBarrierSharedWrites(entry, thenState, joined);
            state.Adopt(joined);
            return;
        }

        var elseState = entry.Clone();
        if (IsSingleThreadDisqualifyingGuard(conditional.Condition, entry))
            elseState.IsThreadGuarded = true;
        WalkOperation(conditional.WhenFalse, elseState);
        elseState.IsThreadGuarded = entry.IsThreadGuarded;
        var elseExits = AlwaysExits(conditional.WhenFalse);

        if (thenExits && !elseExits)
            state.Adopt(elseState);
        else if (elseExits && !thenExits)
            state.Adopt(thenState);
        else if (!thenExits && !elseExits)
            state.Adopt(FunctionState.Join(thenState, elseState));
    }

    private static void RecordPendingBarrierSharedWrites(
        FunctionState entry,
        FunctionState singleThreadBranch,
        FunctionState joined)
    {
        foreach (var key in singleThreadBranch.InitializedKeys)
        {
            if (!entry.InitializedKeys.Contains(key) &&
                entry.UninitializedKeys.TryGetValue(key, out var info) &&
                info.IsShared)
            {
                joined.PendingBarrierInitKeys.Add(key);
            }
        }
    }

    private void WalkSwitch(ISwitchOperation switchOperation, FunctionState state)
    {
        WalkOperation(switchOperation.Value, state);
        var entry = state.Clone();
        var switchOnThreadCoord = IsIntraBlockThreadVarying(switchOperation.Value, entry);
        var hasDefault = HasDefaultClause(switchOperation);
        FunctionState? merged = hasDefault ? null : entry.Clone();

        foreach (var section in switchOperation.Cases)
        {
            var sectionState = entry.Clone();
            sectionState.PushScope();
            sectionState.IsThreadGuarded = entry.IsThreadGuarded ||
                (switchOnThreadCoord && HasOnlySingleValueClauses(section));
            foreach (var statement in section.Body)
                WalkOperation(statement, sectionState);
            sectionState.IsThreadGuarded = entry.IsThreadGuarded;
            sectionState.PopScope();

            if (section.Body.Length > 0 && AlwaysExits(section.Body[^1]))
                continue;
            merged = merged is null ? sectionState : FunctionState.Join(merged, sectionState);
        }

        if (merged is not null)
            state.Adopt(merged);
    }

    private void WalkForLoop(IForLoopOperation loop, FunctionState state)
    {
        state.PushScope();
        foreach (var before in loop.Before)
            WalkOperation(before, state);
        if (loop.Condition is not null)
            WalkOperation(loop.Condition, state);
        var beforeBody = state.Clone();
        WalkOperation(loop.Body, state);
        foreach (var after in loop.AtLoopBottom)
            WalkOperation(after, state);
        state.Adopt(FunctionState.Join(beforeBody, state));
        state.PopScope();
    }

    private void WalkWhileLoop(IWhileLoopOperation loop, FunctionState state)
    {
        state.PushScope();
        if (loop.Condition is not null && loop.ConditionIsTop)
        {
            WalkOperation(loop.Condition, state);
            var beforeBody = state.Clone();
            WalkOperation(loop.Body, state);
            state.Adopt(FunctionState.Join(beforeBody, state));
        }
        else
        {
            WalkOperation(loop.Body, state);
            if (loop.Condition is not null)
                WalkOperation(loop.Condition, state);
        }
        state.PopScope();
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
        if (TryGetFunctionsSharedInfo(unwrapped, out var sharedName, out var sharedLength))
        {
            var key = SharedKey(sharedName);
            state.BindAlias(local, key);
            if (!state.InitializedKeys.Contains(key))
                state.MarkUninitializedKey(key, sharedName, isShared: true);
            if (sharedLength > 0)
                state.KnownLengths[local] = new BoundedStorage(sharedName, sharedLength, 0, GetPointeeOrElementSize(local.Type));
            if (local.RefKind != RefKind.None && sharedLength == 0)
                state.SharedScalarLocals.Add(local);
            else if (local.Type is IPointerTypeSymbol)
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
        if (TryGetStackAllocLength(unwrapped, GetSemanticModel(unwrapped.Syntax, state.Function), out var stackLength, out var hasInitializers))
        {
            if (local.Type is IPointerTypeSymbol)
                state.KnownLengths[local] = new BoundedStorage(local.Name, stackLength, 0, GetPointeeOrElementSize(local.Type));
            if (!hasInitializers && CudaEmissionPlan.IsSkipLocalsInit(local))
                state.MarkUninitialized(local, local.Name, isShared: false);
            return;
        }
        if (local.Type is IPointerTypeSymbol)
        {
            var facts = CapturePointerFacts(initializer, state);
            ApplyPointerFacts(local, facts, state);
        }
        else if (local.RefKind != RefKind.None && unwrapped is ILocalReferenceOperation refSource)
        {
            state.BindAlias(local, state.Aliases.TryGetValue(refSource.Local, out var refAlias) ? refAlias : refSource.Local);
            if (state.SharedScalarLocals.Contains(refSource.Local))
                state.SharedScalarLocals.Add(local);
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
        if (storage.Kind == CudaStorageKind.SharedScalar)
            state.SharedScalarLocals.Add(local);
        state.MarkUninitialized(local, local.Name, isShared: true);
        if (storage.Kind == CudaStorageKind.SharedArray && storage.Length > 0)
        {
            plan.TryGetTypeLayout(storage.ElementType, out var elemSize, out _);
            state.KnownLengths[local] = new BoundedStorage(local.Name, storage.Length, 0, elemSize);
        }
    }

    private PointerFacts CapturePointerFacts(IOperation source, FunctionState state)
    {
        var unwrapped = UnwrapExpression(source);
        var bounded = ResolveBoundedStorage(source, state);
        var alias = ResolveAliasKey(unwrapped, state);
        var isShared = alias is not null && IsSharedSource(unwrapped, state);
        var isGlobal = IsGlobalPointerSource(unwrapped, state);
        var alignment = ResolvePointerAlignment(source, state);
        var targets = CollectLocalTargets(unwrapped, state);
        var dangling = FindFirstDeadLocal(targets, state.DeadLocals);
        return new PointerFacts(bounded, alias, isShared, isGlobal, alignment, targets, dangling);
    }

    private static void ApplyPointerFacts(ILocalSymbol local, PointerFacts facts, FunctionState state)
    {
        if (facts.Bounded is not null)
            state.KnownLengths[local] = facts.Bounded;
        if (facts.Alias is not null)
        {
            state.BindAlias(local, facts.Alias);
            if (facts.IsShared)
                state.SharedLocals.Add(local);
        }
        if (facts.IsGlobal)
            state.GlobalLocals.Add(local);
        if (facts.Alignment is not null)
            state.Alignments[local] = facts.Alignment;
        if (facts.Targets.Count > 0)
            state.SetPointsTo(local, facts.Targets);
        if (facts.DanglingTarget is not null)
            state.DanglingLocals[local] = facts.DanglingTarget;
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
        CheckTargetBeforeWrite(target, state);
        CheckRaceOnWrite(target, state);

        if (UnwrapExpression(target) is ILocalReferenceOperation localRef)
        {
            var local = localRef.Local;
            if (local.Type is IPointerTypeSymbol)
            {
                var facts = CapturePointerFacts(assignment.Value, state);
                state.ClearPointerFacts(local);
                ApplyPointerFacts(local, facts, state);
                return;
            }
            state.MarkInitialized(local);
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
        if (UnwrapExpression(compound.Target) is ILocalReferenceOperation localRef &&
            localRef.Local.Type is IPointerTypeSymbol ptr)
        {
            AdvancePointerHandle(localRef.Local, ptr, compound.OperatorKind == BinaryOperatorKind.Subtract, compound.Value, state);
            return;
        }
        CheckExpressionWarnings(compound.Target, state, isWrite: true);
        CheckUninitializedRead(compound.Target, state);
        CheckRaceOnWrite(compound.Target, state);
        MarkTargetWritten(compound.Target, state);
    }

    private void WalkIncrement(IIncrementOrDecrementOperation increment, FunctionState state)
    {
        if (UnwrapExpression(increment.Target) is ILocalReferenceOperation localRef &&
            localRef.Local.Type is IPointerTypeSymbol ptr)
        {
            var delta = increment.Kind == OperationKind.Increment ? 1L : -1L;
            ApplyPointerStep(localRef.Local, ptr, delta, state);
            return;
        }
        CheckExpressionWarnings(increment.Target, state, isWrite: true);
        CheckUninitializedRead(increment.Target, state);
        CheckRaceOnWrite(increment.Target, state);
        MarkTargetWritten(increment.Target, state);
    }

    private void AdvancePointerHandle(
        ILocalSymbol local,
        IPointerTypeSymbol pointerType,
        bool subtract,
        IOperation amount,
        FunctionState state)
    {
        if (TryGetConstantInt(amount, out var delta))
        {
            ApplyPointerStep(local, pointerType, subtract ? -delta : delta, state);
            return;
        }
        state.KnownLengths.Remove(local);
        state.Alignments.Remove(local);
    }

    private void ApplyPointerStep(
        ILocalSymbol local,
        IPointerTypeSymbol pointerType,
        long elementDelta,
        FunctionState state)
    {
        if (state.KnownLengths.TryGetValue(local, out var bounded))
            state.KnownLengths[local] = bounded with { Offset = bounded.Offset + elementDelta };
        if (plan.TryGetTypeLayout(pointerType.PointedAtType, out var elemSize, out _) &&
            state.Alignments.TryGetValue(local, out var info))
        {
            state.Alignments[local] = info with { Offset = info.Offset + (elementDelta * elemSize) };
        }
    }

    private void WalkInvocation(IInvocationOperation invocation, FunctionState state)
    {
        var method = invocation.TargetMethod;
        if (plan.IsSyncThreadsMethod(method))
        {
            state.PromotePendingBarrierInits();
            return;
        }
        if (TryGetFunctionsSharedInfo(invocation, out var sharedName, out var sharedLength))
        {
            var key = SharedKey(sharedName);
            if (sharedLength == 0 && !state.InitializedKeys.Contains(key))
                state.MarkUninitializedKey(key, sharedName, isShared: true);
            return;
        }
        if (IsSpanClearingOrFillingCall(invocation, out var destination))
        {
            WalkSpanTransferCall(invocation, destination, state);
            return;
        }
        if (invocation.Instance is not null)
            WalkOperation(invocation.Instance, state);

        WalkInvocationArguments(invocation, state);
    }

    private void WalkSpanTransferCall(IInvocationOperation invocation, IOperation destination, FunctionState state)
    {
        if (invocation.Instance is not null && !ReferenceEquals(invocation.Instance, destination))
            WalkOperation(invocation.Instance, state);
        foreach (var argument in invocation.Arguments)
        {
            if (!ReferenceEquals(argument.Value, destination))
                WalkOperation(argument.Value, state);
        }
        MarkTargetWritten(destination, state);
    }

    private void WalkInvocationArguments(IInvocationOperation invocation, FunctionState state)
    {
        var method = invocation.TargetMethod;
        var isAtomic = plan.IsAtomicMethod(method);
        var isDynamicSharedView = plan.IsCudaDynamicSharedViewMethod(method);
        var isVolatileStore = plan.IsCudaVolatileStoreMethod(method) ||
            (CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var functionCall) &&
             functionCall.Kind == CudaCallKind.FunctionsVolatileStore);

        if (isVolatileStore && invocation.Arguments.Length >= 1)
        {
            var storeTarget = invocation.Arguments[0].Value;
            if (storeTarget.Type is IPointerTypeSymbol)
                CheckRaceOnRawPointerWrite(storeTarget, state);
            else
                CheckRaceOnWrite(storeTarget, state);
        }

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

    private void CheckTargetBeforeWrite(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef &&
            localRef.Local.Type is not IPointerTypeSymbol)
        {
            return;
        }
        CheckOutOfBounds(target, state, isWrite: true);
        CheckDanglingUse(target, state);
        if (target is IPropertyReferenceOperation or IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation)
        {
            var elementBase = GetElementBase(target);
            if (elementBase is not null)
                CheckDanglingUse(elementBase, state);
            foreach (var child in target.ChildOperations)
            {
                if (!ReferenceEquals(child, elementBase))
                    WalkOperation(child, state);
            }
        }
        else if (CudaStorageAnalysis.IsPointerElement(target))
        {
            if (target.Syntax is ElementAccessExpressionSyntax elementSyntax &&
                GetCachedOperation(elementSyntax.Expression, state) is { } elementBase)
            {
                CheckDanglingUse(elementBase, state);
            }
            var first = true;
            foreach (var child in target.ChildOperations)
            {
                if (first)
                {
                    first = false;
                    continue;
                }
                WalkOperation(child, state);
            }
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
        if (bounded.Length <= 0)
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
            GetCachedOperation(elementSyntax.Expression, state) is { } baseOp &&
            GetCachedOperation(elementSyntax.ArgumentList.Arguments[0].Expression, state) is { } idxOp &&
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
            GetFirstChild(operation) is { } addrOp &&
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
        if (TryGetFunctionsSharedInfo(unwrapped, out var sharedName, out _))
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

    private void CheckExcessiveLocalStorage(CudaFunctionPlan function, long totalBytes, long totalElements)
    {
        if (totalBytes <= SafeLocalStorageBytes && totalElements <= SafeLocalStorageElements)
            return;

        var exceeded = (totalBytes > SafeLocalStorageBytes, totalElements > SafeLocalStorageElements) switch
        {
            (true, true) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte and {SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limits",
            (true, false) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte safe limit",
            _ => $"{SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limit"
        };
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ExcessiveLocalStorage,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            totalBytes.ToString(CultureInfo.InvariantCulture),
            totalElements.ToString(CultureInfo.InvariantCulture),
            exceeded));
    }

    private void CollectFunctionFacts(
        IOperation root,
        SemanticModel model,
        List<ThreadVaryingCandidate> candidates,
        out long totalBytes,
        out long totalElements)
    {
        totalBytes = 0;
        totalElements = 0;
        var seenStackAllocs = new HashSet<SyntaxNode>();
        var seenLocals = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        var stack = new Stack<(IOperation Node, bool InsideNested)>();
        stack.Push((root, false));
        while (stack.Count > 0)
        {
            var (node, insideNested) = stack.Pop();
            RecordThreadVaryingCandidate(node, candidates);
            var nextNested = insideNested || node is ILocalFunctionOperation or IAnonymousFunctionOperation;
            if (!nextNested)
                AccumulateLocalStorage(node, model, seenStackAllocs, seenLocals, ref totalBytes, ref totalElements);
            foreach (var child in node.ChildOperations)
                stack.Push((child, nextNested));
        }
    }

    private void AccumulateLocalStorage(
        IOperation node,
        SemanticModel model,
        HashSet<SyntaxNode> seenStackAllocs,
        HashSet<ILocalSymbol> seenLocals,
        ref long totalBytes,
        ref long totalElements)
    {
        if (TryGetStackAllocLength(node, model, out var length, out _) &&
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
            for (var node = reference.GetSyntax(); node is not null; node = node.Parent)
            {
                if (node is LocalDeclarationStatementSyntax decl)
                {
                    if (plan.TryGetStorageDeclaration(decl, out var storage))
                        return storage;
                    break;
                }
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
                TryConvertConstantLength(model.GetConstantValue(sizeSyntax), out length))
            {
                return true;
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

    private static bool TryConvertConstantLength(Optional<object?> constant, out int length)
    {
        length = 0;
        if (!constant.HasValue || constant.Value is null)
            return false;
        switch (constant.Value)
        {
            case sbyte v when v >= 0: length = v; return true;
            case byte v: length = v; return true;
            case short v when v >= 0: length = v; return true;
            case ushort v: length = v; return true;
            case int v when v >= 0: length = v; return true;
            case uint v when v <= int.MaxValue: length = (int)v; return true;
            case long v when v is >= 0 and <= int.MaxValue: length = (int)v; return true;
            case ulong v when v <= int.MaxValue: length = (int)v; return true;
            default: return false;
        }
    }

    private static bool TryGetFunctionsSharedInfo(IOperation operation, out string name, out int length)
    {
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped is IInvocationOperation invocation &&
            CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall))
        {
            if (functionCall.Kind == CudaCallKind.FunctionsSharedDynamic)
            {
                var typeArgs = invocation.TargetMethod.TypeArguments;
                name = $"__dynamic_shared_{(typeArgs.Length > 0 ? typeArgs[0].Name : "bytes")}";
                length = 0;
                return true;
            }
            if (functionCall.Kind is CudaCallKind.FunctionsShared or CudaCallKind.FunctionsSharedArray &&
                FindArgumentByOrdinal(invocation.Arguments, 0)?.Value.ConstantValue is
                { HasValue: true, Value: string sharedName })
            {
                name = sharedName;
                if (functionCall.Kind == CudaCallKind.FunctionsSharedArray &&
                    FindArgumentByOrdinal(invocation.Arguments, 1)?.Value is { } lengthArg &&
                    TryGetConstantInt(lengthArg, out var len) &&
                    len is > 0 and <= int.MaxValue)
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
                when TryGetFunctionsSharedInfo(invocation, out var name, out var length) && length > 0:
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
        if (storage is null || storage.ElementSize <= 0)
            return null;
        if (!plan.TryGetTypeLayout(targetPointee, out var targetSize, out _) || targetSize <= 0)
            return null;
        if (storage.ElementSize == targetSize)
            return storage;
        var totalBytes = (long)storage.Length * storage.ElementSize;
        var offsetBytes = storage.Offset * storage.ElementSize;
        var rescaledLength = totalBytes / targetSize;
        if (rescaledLength is <= 0 or > int.MaxValue || offsetBytes % targetSize != 0)
            return null;
        return new BoundedStorage(storage.Name, (int)rescaledLength, offsetBytes / targetSize, targetSize);
    }

    private static string SharedKey(string name) => "shared:" + name;

    private object? ResolveAliasKey(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            ILocalReferenceOperation localRef =>
                state.Aliases.TryGetValue(localRef.Local, out var alias) ? alias : localRef.Local,
            IInvocationOperation invocation when TryGetFunctionsSharedInfo(invocation, out var name, out _) =>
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
                   GetCachedOperation(element.Expression, state) is { } baseOp =>
                ResolveAliasKey(baseOp, state),
            _ when CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                   GetFirstChild(unwrapped) is { } operandOp =>
                ResolveAliasKey(operandOp, state),
            _ => null
        };
    }

    private void MarkTargetWritten(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef)
            state.MarkInitialized(localRef.Local);
        if (ResolveAliasKey(unwrapped, state) is { } key)
            state.InitializedKeys.Add(key);
    }

    private static bool IsSpanClearingOrFillingCall(IInvocationOperation invocation, out IOperation destination)
    {
        destination = null!;
        var method = invocation.TargetMethod;
        var containing = method.ContainingType;
        if (containing is null ||
            containing.ContainingNamespace is not { Name: "System", ContainingNamespace.IsGlobalNamespace: true })
        {
            return false;
        }
        var isSpan = containing.Name is "Span" or "ReadOnlySpan";
        var isMemoryExtensions = string.Equals(containing.Name, "MemoryExtensions", StringComparison.Ordinal);
        if (!isSpan && !isMemoryExtensions)
            return false;

        if (invocation.Instance is not null && method.Name is "Clear" or "Fill")
        {
            destination = invocation.Instance;
            return true;
        }
        if (invocation.Instance is not null &&
            string.Equals(method.Name, "CopyTo", StringComparison.Ordinal) &&
            invocation.Arguments.Length >= 1)
        {
            destination = invocation.Arguments[0].Value;
            return true;
        }
        return false;
    }

    private static bool IsPointerBaseOfIndexOrIndirection(IOperation operation)
    {
        for (var parent = operation.Parent; parent is not null; parent = parent.Parent)
        {
            if (parent is IParenthesizedOperation or IConversionOperation)
                continue;
            if (CudaStorageAnalysis.IsPointerElement(parent) ||
                CudaStorageAnalysis.IsPointerIndirection(parent) ||
                parent is IArrayElementReferenceOperation or IImplicitIndexerReferenceOperation or
                    IBinaryOperation
                {
                    OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or
                        BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals or
                        BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
                        BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual
                })
            {
                return true;
            }
            break;
        }
        return operation.Syntax.Parent is ElementAccessExpressionSyntax element &&
            ReferenceEquals(element.Expression, operation.Syntax);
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

    private bool IsCallerMemoryWrite(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is IParameterReferenceOperation parameter &&
            parameter.Parameter.RefKind is RefKind.Ref or RefKind.Out)
        {
            return true;
        }
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            GetCachedOperation(element.Expression, state) is { } baseOp &&
            IsGlobalPointerSource(baseOp, state))
        {
            return true;
        }
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            GetFirstChild(unwrapped) is { } operand &&
            IsGlobalPointerSource(operand, state))
        {
            return true;
        }
        return unwrapped is IFieldReferenceOperation { Instance: { } instance } field &&
            CudaStorageAnalysis.IsPointerMember(field) &&
            IsGlobalPointerSource(instance, state);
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
    private readonly record struct PointerFacts(
        BoundedStorage? Bounded,
        object? Alias,
        bool IsShared,
        bool IsGlobal,
        AlignmentInfo? Alignment,
        HashSet<ILocalSymbol> Targets,
        ILocalSymbol? DanglingTarget);

    private sealed partial class FunctionState(CudaFunctionPlan function)
    {
        public CudaFunctionPlan Function { get; } = function;
        public bool IsThreadGuarded { get; set; }
        public int ScopeDepth { get; private set; }
        public Dictionary<ILocalSymbol, int> LocalDepths { get; private set; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, BoundedStorage> KnownLengths { get; private set; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, AlignmentInfo> Alignments { get; private set; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, object> Aliases { get; private set; } = new(SymbolEqualityComparer.Default);
        public Dictionary<object, UninitializedInfo> UninitializedKeys { get; private set; } = [];
        public HashSet<object> InitializedKeys { get; private set; } = [];
        public HashSet<object> PendingBarrierInitKeys { get; private set; } = [];
        public Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> PointsTo { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> DeadLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public Dictionary<ILocalSymbol, ILocalSymbol> DanglingLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> SharedLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> SharedScalarLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> SharedViewLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> GlobalLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<ILocalSymbol> ThreadVaryingLocals { get; private set; } = new(SymbolEqualityComparer.Default);
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedOob { get; private set; } = [];
        public HashSet<object> ReportedUninitialized { get; private set; } = [];
        public HashSet<(ILocalSymbol, Microsoft.CodeAnalysis.Text.TextSpan)> ReportedDangling { get; private set; } = [];
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedRaces { get; private set; } = [];
        public HashSet<Microsoft.CodeAnalysis.Text.TextSpan> ReportedMisaligned { get; private set; } = [];
        public Dictionary<SyntaxNode, IOperation?> OperationCache { get; private set; } = [];

        public void PushScope() => ScopeDepth++;

        public void DeclareLocal(ILocalSymbol local) => LocalDepths[local] = ScopeDepth;

        public void PopScope()
        {
            var deadDepth = ScopeDepth;
            ScopeDepth--;
            List<ILocalSymbol>? deadList = null;
            foreach (var (local, depth) in LocalDepths)
            {
                if (depth == deadDepth)
                {
                    deadList ??= [];
                    deadList.Add(local);
                }
            }
            if (deadList is null)
                return;
            var deadSpan = CollectionsMarshal.AsSpan(deadList);
            if (deadSpan.Length == 1)
            {
                var soleDead = deadSpan[0];
                DeadLocals.Add(soleDead);
                MarkDanglingForSoleDead(soleDead);
                return;
            }
            MarkDanglingForDeadSet(deadSpan);
        }

        private void MarkDanglingForDeadSet(Span<ILocalSymbol> deadSpan)
        {
            var dead = new HashSet<ILocalSymbol>(deadSpan.Length, SymbolEqualityComparer.Default);
            foreach (ref readonly var local in deadSpan)
            {
                dead.Add(local);
                DeadLocals.Add(local);
            }
            foreach (var (pointer, targets) in PointsTo)
            {
                if (dead.Contains(pointer))
                    continue;
                if (FindFirstDeadLocal(targets, dead) is { } deadTarget)
                    DanglingLocals[pointer] = deadTarget;
            }
        }

        private void MarkDanglingForSoleDead(ILocalSymbol soleDead)
        {
            foreach (var (pointer, targets) in PointsTo)
            {
                if (SymbolEqualityComparer.Default.Equals(pointer, soleDead))
                    continue;
                if (targets.Contains(soleDead))
                    DanglingLocals[pointer] = soleDead;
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

        public void PromotePendingBarrierInits()
        {
            if (PendingBarrierInitKeys.Count == 0)
                return;
            InitializedKeys.UnionWith(PendingBarrierInitKeys);
            PendingBarrierInitKeys.Clear();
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
            SharedScalarLocals.Remove(local);
            SharedViewLocals.Remove(local);
            GlobalLocals.Remove(local);
        }
    }
}
