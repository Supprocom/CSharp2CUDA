using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;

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
    private const int ParallelFunctionThreshold = 2;
    private const int InitialWalkStackCapacity = 32;

    private static readonly HashSet<ILocalSymbol> EmptyLocalSet = new(SymbolEqualityComparer.Default);

    private readonly ConcurrentDictionary<ITypeSymbol, (bool Found, int Size, int Alignment)> typeLayoutCache =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<IParameterSymbol, bool> readOnlyParameterCache =
        new(SymbolEqualityComparer.Default);

    public void Analyze()
    {
        var functions = plan.Functions;
        if (functions.Length < ParallelFunctionThreshold)
        {
            foreach (var function in functions)
            {
                if (function.IsExternal || function.HasAsmAttribute)
                    continue;
                if (AnalyzeFunction(function) is { } perFunction)
                    diagnostics.AddRange(perFunction);
            }
            return;
        }

        var slots = new List<Diagnostic>?[functions.Length];
        Parallel.For(0, functions.Length, index =>
        {
            var function = functions[index];
            if (function.IsExternal || function.HasAsmAttribute)
                return;
            slots[index] = AnalyzeFunction(function);
        });
        foreach (var slot in slots)
        {
            if (slot is not null)
                diagnostics.AddRange(slot);
        }
    }

    private List<Diagnostic>? AnalyzeFunction(CudaFunctionPlan function)
    {
        var root = function.Syntax.GetBodyRoot(function.Model);
        if (root is null)
            return null;

        var shared = new FunctionSharedContext(function);
        var state = new FunctionState(shared);
        CollectFunctionFacts(root, shared, out var candidates, out var totalBytes, out var totalElements);
        if (candidates is { Count: > 0 })
            ResolveThreadVaryingLocals(candidates, shared);
        CheckExcessiveLocalStorage(function, totalBytes, totalElements, shared);
        WalkOperation(root, state);
        return shared.Diagnostics;
    }

    private SemanticModel GetSemanticModel(SyntaxNode syntax, CudaFunctionPlan function) =>
        ReferenceEquals(syntax.SyntaxTree, function.Model.SyntaxTree)
            ? function.Model
            : plan.GetSemanticModel(syntax);

    private bool HasReadOnlyAttribute(IParameterSymbol parameter)
    {
        if (parameter.GetAttributes().IsEmpty)
            return false;
        if (readOnlyParameterCache.TryGetValue(parameter, out var cached))
            return cached;
        var result = plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
        readOnlyParameterCache.TryAdd(parameter, result);
        return result;
    }

    private bool TryGetTypeLayout(ITypeSymbol type, out int size, out int alignment)
    {
        if (TryGetFastTypeLayout(type, out size, out alignment))
            return true;
        if (typeLayoutCache.TryGetValue(type, out var cached))
        {
            size = cached.Size;
            alignment = cached.Alignment;
            return cached.Found;
        }
        var found = plan.TryGetTypeLayout(type, out size, out alignment);
        typeLayoutCache.TryAdd(type, (found, size, alignment));
        return found;
    }

    private static bool TryGetFastTypeLayout(ITypeSymbol type, out int size, out int alignment)
    {
        if (type is IPointerTypeSymbol)
        {
            size = alignment = 8;
            return true;
        }
        (size, alignment) = type.SpecialType switch
        {
            SpecialType.System_Boolean or
            SpecialType.System_SByte or
            SpecialType.System_Byte => (1, 1),
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char => (2, 2),
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Single => (4, 4),
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Double => (8, 8),
            _ => (0, 0)
        };
        return size != 0;
    }

    private IOperation? GetCachedOperation(SyntaxNode syntax, FunctionState state)
    {
        if (state.Function.Syntax.TryGetSyntaxOperation(syntax, out var prebound))
            return prebound;
        var cache = state.Shared.GetOperationCache();
        if (!cache.TryGetValue(syntax, out var operation))
        {
            operation = GetSemanticModel(syntax, state.Function).GetOperation(syntax);
            cache[syntax] = operation;
        }
        return operation;
    }

    private bool TryGetPointerElementBase(IOperation operation, FunctionState state, out IOperation baseOp)
    {
        var enumerator = operation.ChildOperations.GetEnumerator();
        if (enumerator.MoveNext())
        {
            var first = enumerator.Current;
            if (enumerator.MoveNext() && !enumerator.MoveNext())
            {
                baseOp = first;
                return true;
            }
        }
        if (operation.Syntax is ElementAccessExpressionSyntax elementSyntax &&
            GetCachedOperation(elementSyntax.Expression, state) is { } fallbackBase)
        {
            baseOp = fallbackBase;
            return true;
        }
        baseOp = null!;
        return false;
    }

    private bool TryGetPointerElementParts(
        IOperation operation,
        FunctionState state,
        out IOperation baseOp,
        out IOperation indexOp)
    {
        var enumerator = operation.ChildOperations.GetEnumerator();
        if (enumerator.MoveNext())
        {
            var first = enumerator.Current;
            if (enumerator.MoveNext())
            {
                var second = enumerator.Current;
                if (!enumerator.MoveNext())
                {
                    baseOp = first;
                    indexOp = second;
                    return true;
                }
            }
        }
        if (operation.Syntax is ElementAccessExpressionSyntax { ArgumentList.Arguments.Count: 1 } elementSyntax &&
            GetCachedOperation(elementSyntax.Expression, state) is { } fallbackBase &&
            GetCachedOperation(elementSyntax.ArgumentList.Arguments[0].Expression, state) is { } fallbackIndex)
        {
            baseOp = fallbackBase;
            indexOp = fallbackIndex;
            return true;
        }
        baseOp = null!;
        indexOp = null!;
        return false;
    }

    private void WalkOperation(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.Block:
                WalkBlock((IBlockOperation)operation, state);
                return;
            case OperationKind.VariableDeclarationGroup:
                foreach (var declaration in ((IVariableDeclarationGroupOperation)operation).Declarations)
                    WalkVariableDeclaration(declaration, state);
                return;
            case OperationKind.VariableDeclaration:
                WalkVariableDeclaration((IVariableDeclarationOperation)operation, state);
                return;
            case OperationKind.Conditional:
                WalkConditional((IConditionalOperation)operation, state);
                return;
            case OperationKind.Switch:
                WalkSwitch((ISwitchOperation)operation, state);
                return;
            case OperationKind.Loop when operation is IForLoopOperation forLoop:
                WalkForLoop(forLoop, state);
                return;
            case OperationKind.Loop when operation is IWhileLoopOperation whileLoop:
                WalkWhileLoop(whileLoop, state);
                return;
            case OperationKind.Return:
                WalkReturn((IReturnOperation)operation, state);
                return;
            case OperationKind.SimpleAssignment:
                WalkAssignment((ISimpleAssignmentOperation)operation, state);
                return;
            case OperationKind.CompoundAssignment:
                WalkCompoundAssignment((ICompoundAssignmentOperation)operation, state);
                return;
            case OperationKind.Increment:
            case OperationKind.Decrement:
                WalkIncrement((IIncrementOrDecrementOperation)operation, state);
                return;
            case OperationKind.Invocation:
                WalkInvocation((IInvocationOperation)operation, state);
                return;
            case OperationKind.LocalFunction:
            case OperationKind.AnonymousFunction:
            case OperationKind.Literal:
            case OperationKind.ParameterReference:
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
        var checkThreadGuard = state.Function.Kind == CudaFunctionKind.Global;
        foreach (var statement in block.Operations)
        {
            WalkOperation(statement, state);
            if (checkThreadGuard &&
                !state.IsThreadGuarded &&
                statement is IConditionalOperation conditional &&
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
        var isGlobal = state.Function.Kind == CudaFunctionKind.Global;
        var needSingleThreadGuard =
            (isGlobal && !state.IsThreadGuarded) ||
            (conditional.WhenFalse is null && state.HasUninitializedKeys);
        var singleThreadGuard = needSingleThreadGuard && IsSingleThreadGuard(conditional.Condition, state);

        var thenState = state.Clone();
        if (singleThreadGuard)
            thenState.IsThreadGuarded = true;
        WalkOperation(conditional.WhenTrue, thenState);
        thenState.IsThreadGuarded = state.IsThreadGuarded;
        var thenExits = AlwaysExits(conditional.WhenTrue);

        if (conditional.WhenFalse is null)
        {
            if (thenExits)
                return;
            var joined = FunctionState.Join(state, thenState);
            if (singleThreadGuard)
                FunctionState.RecordPendingBarrierSharedWrites(state, thenState, joined);
            state.Adopt(joined);
            return;
        }

        var elseState = state.Clone();
        if (isGlobal && !state.IsThreadGuarded && IsSingleThreadDisqualifyingGuard(conditional.Condition, state))
            elseState.IsThreadGuarded = true;
        WalkOperation(conditional.WhenFalse, elseState);
        elseState.IsThreadGuarded = state.IsThreadGuarded;
        var elseExits = AlwaysExits(conditional.WhenFalse);

        if (thenExits && !elseExits)
            state.Adopt(elseState);
        else if (elseExits && !thenExits)
            state.Adopt(thenState);
        else if (!thenExits && !elseExits)
            state.Adopt(FunctionState.Join(thenState, elseState));
    }

    private void WalkSwitch(ISwitchOperation switchOperation, FunctionState state)
    {
        WalkOperation(switchOperation.Value, state);
        var switchOnThreadCoord =
            state.Function.Kind == CudaFunctionKind.Global &&
            !state.IsThreadGuarded &&
            IsIntraBlockThreadVarying(switchOperation.Value, state);
        var hasDefault = HasDefaultClause(switchOperation);
        FunctionState? merged = hasDefault ? null : state.Clone();

        foreach (var section in switchOperation.Cases)
        {
            var sectionState = state.Clone();
            sectionState.PushScope();
            sectionState.IsThreadGuarded = state.IsThreadGuarded ||
                (switchOnThreadCoord && HasOnlySingleValueClauses(section));
            foreach (var statement in section.Body)
                WalkOperation(statement, sectionState);
            sectionState.IsThreadGuarded = state.IsThreadGuarded;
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
            else if (local.RefKind == RefKind.None && IsSkipLocalsInit(local, state))
            {
                state.MarkUninitialized(local, local.Name, isShared: false);
            }
            else if (state.Shared.TryGetLocalStoragePlan(local) is { } storage)
            {
                RegisterCudaStorage(local, storage, state);
            }
        }
    }

    private static bool IsSkipLocalsInit(ILocalSymbol local, FunctionState state) =>
        SymbolEqualityComparer.Default.Equals(local.ContainingSymbol, state.Function.Symbol)
            ? state.Shared.GetFunctionSkipLocalsInit(local)
            : CudaEmissionPlan.IsSkipLocalsInit(local);

    private void RegisterLocalBinding(ILocalSymbol local, IOperation initializer, FunctionState state)
    {
        var unwrapped = UnwrapExpression(initializer);
        if (state.Shared.TryGetLocalStoragePlan(local) is { } storage)
        {
            RegisterCudaStorage(local, storage, state);
            return;
        }
        if (TryGetFunctionsSharedInfo(unwrapped, out var sharedName, out var sharedLength))
        {
            RegisterFunctionsSharedLocal(local, sharedName, sharedLength, state);
            return;
        }
        if (unwrapped is IInvocationOperation dynamicView &&
            plan.IsCudaDynamicSharedViewMethod(dynamicView.TargetMethod) &&
            dynamicView.Arguments.Length >= 1 &&
            ResolveAliasKey(dynamicView.Arguments[0].Value, state) is { } rawKey)
        {
            state.BindAlias(local, rawKey);
            state.AddSharedLocal(local);
            return;
        }
        if (TryGetStackAllocLength(unwrapped, state.Function, out var stackLength, out var hasInitializers))
        {
            if (local.Type is IPointerTypeSymbol)
                state.SetKnownLength(local, new BoundedStorage(local.Name, stackLength, 0, GetPointeeOrElementSize(local.Type)));
            if (!hasInitializers && IsSkipLocalsInit(local, state))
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
            state.BindAlias(local, state.TryGetAlias(refSource.Local, out var refAlias) ? refAlias : refSource.Local);
            if (state.IsSharedScalarLocal(refSource.Local))
                state.AddSharedScalarLocal(local);
        }
        else if (unwrapped is ILocalReferenceOperation sourceLocal &&
                 state.TryGetAlias(sourceLocal.Local, out var sourceAlias))
        {
            state.BindAlias(local, sourceAlias);
            if (state.IsSharedLocal(sourceLocal.Local))
                state.AddSharedLocal(local);
            if (state.IsSharedViewLocal(sourceLocal.Local))
                state.AddSharedViewLocal(local);
            if (state.IsSharedScalarLocal(sourceLocal.Local))
                state.AddSharedScalarLocal(local);
        }
    }

    private void RegisterFunctionsSharedLocal(
        ILocalSymbol local,
        string sharedName,
        int sharedLength,
        FunctionState state)
    {
        var key = SharedKey(sharedName);
        state.BindAlias(local, key);
        if (!state.IsKeyInitialized(key))
            state.MarkUninitializedKey(key, sharedName, isShared: true);
        if (sharedLength > 0)
            state.SetKnownLength(local, new BoundedStorage(sharedName, sharedLength, 0, GetPointeeOrElementSize(local.Type)));
        if (local.RefKind != RefKind.None && sharedLength == 0)
            state.AddSharedScalarLocal(local);
        else if (local.Type is IPointerTypeSymbol)
            state.AddSharedLocal(local);
        else if (sharedName.Length > 0)
            state.AddSharedViewLocal(local);
    }

    private void RegisterCudaStorage(ILocalSymbol local, CudaStoragePlan storage, FunctionState state)
    {
        state.AddSharedLocal(local);
        if (storage.Kind == CudaStorageKind.SharedScalar)
            state.AddSharedScalarLocal(local);
        state.MarkUninitialized(local, local.Name, isShared: true);
        if (storage.Kind == CudaStorageKind.SharedArray && storage.Length > 0)
        {
            TryGetTypeLayout(storage.ElementType, out var elemSize, out _);
            state.SetKnownLength(local, new BoundedStorage(local.Name, storage.Length, 0, elemSize));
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
        var dangling = targets is not null ? state.FindFirstDeadTarget(targets) : null;
        return new PointerFacts(bounded, alias, isShared, isGlobal, alignment, targets, dangling);
    }

    private static void ApplyPointerFacts(ILocalSymbol local, PointerFacts facts, FunctionState state)
    {
        if (facts.Bounded is not null)
            state.SetKnownLength(local, facts.Bounded);
        if (facts.Alias is not null)
        {
            state.BindAlias(local, facts.Alias);
            if (facts.IsShared)
                state.AddSharedLocal(local);
        }
        if (facts.IsGlobal)
            state.AddGlobalLocal(local);
        if (facts.Alignment is not null)
            state.SetAlignment(local, facts.Alignment);
        if (facts.Targets is not null)
            state.SetPointsTo(local, facts.Targets);
        if (facts.DanglingTarget is not null)
            state.SetDanglingLocal(local, facts.DanglingTarget);
    }

    private void WalkReturn(IReturnOperation returnOperation, FunctionState state)
    {
        if (returnOperation.ReturnedValue is not { } value)
            return;
        WalkOperation(value, state);
        if (state.Function.Symbol.ReturnType is IPointerTypeSymbol)
            ReportLocalTargetsAsDangling(value, value.Syntax.GetLocation(), state);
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
            ReportLocalTargetsAsDangling(assignment.Value, assignment.Syntax.GetLocation(), state);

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
        state.RemoveKnownLength(local);
        state.RemoveAlignment(local);
    }

    private void ApplyPointerStep(
        ILocalSymbol local,
        IPointerTypeSymbol pointerType,
        long elementDelta,
        FunctionState state)
    {
        if (state.TryGetKnownLength(local, out var bounded))
            state.SetKnownLength(local, bounded with { Offset = bounded.Offset + elementDelta });
        if (state.TryGetAlignment(local, out var info) &&
            TryGetTypeLayout(pointerType.PointedAtType, out var elemSize, out _))
        {
            state.SetAlignment(local, info with { Offset = info.Offset + (elementDelta * elemSize) });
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
            if (sharedLength == 0 && !state.IsKeyInitialized(key))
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
                  !HasReadOnlyAttribute(parameter)));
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
            if (TryGetPointerElementBase(target, state, out var elementBase))
                CheckDanglingUse(elementBase, state);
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
        if (operation.Kind == OperationKind.Conversion)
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
        if (!state.Shared.TryAddReportedOob(operation.Syntax.Span))
            return;
        var verb = isWrite ? "writes" : "reads";
        var effect = isWrite ? "changes" : "reads";
        state.Shared.AddDiagnostic(Diagnostic.Create(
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
            TryGetPointerElementParts(operation, state, out var baseOp, out var idxOp) &&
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
        if (!state.HasUninitializedKeys)
            return;
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped is ILocalReferenceOperation localRef)
        {
            if (localRef.Local.Type is IPointerTypeSymbol &&
                (IsPointerBaseOfIndexOrIndirection(unwrapped) || unwrapped.Parent is IVariableInitializerOperation))
            {
                return;
            }
            if (IsViewOrSpanType(localRef.Local.Type) &&
                unwrapped.Parent is IPropertyReferenceOperation { Property.IsIndexer: true } or IImplicitIndexerReferenceOperation or IVariableInitializerOperation)
            {
                return;
            }
            if (state.TryGetUninitialized(localRef.Local, out var name, out var isShared) &&
                state.Shared.TryAddReportedUninitialized(ResolveAliasKey(unwrapped, state) ?? localRef.Local))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), name, isShared, state);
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
                !state.IsKeyInitialized(baseKey) &&
                state.TryGetUninitializedKey(baseKey, out var baseInfo) &&
                state.Shared.TryAddReportedUninitialized(baseKey))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), baseInfo.Name, baseInfo.IsShared, state);
            }
            return;
        }
        if (TryGetFunctionsSharedInfo(unwrapped, out var sharedName, out _))
        {
            var key = SharedKey(sharedName);
            if (state.TryGetUninitializedKey(key, out var info) &&
                !state.IsKeyInitialized(key) &&
                state.Shared.TryAddReportedUninitialized(key))
            {
                ReportUninitialized(operation.Syntax.GetLocation(), info.Name, info.IsShared, state);
            }
        }
    }

    private static void ReportUninitialized(Location location, string name, bool isShared, FunctionState state)
    {
        var detail = isShared
            ? "Shared memory is not zero-initialized in CUDA. Write to it before reading"
            : "Because [SkipLocalsInit] skips zero-initialization, its initial contents are undefined. Write to it before reading, or remove [SkipLocalsInit]";
        state.Shared.AddDiagnostic(Diagnostic.Create(CudaDiagnostics.UninitializedRead, location, name, detail));
    }

    private static void CheckDanglingUse(IOperation operation, FunctionState state)
    {
        if (!state.HasDanglingLocals)
            return;
        if (UnwrapExpression(operation) is not ILocalReferenceOperation localRef ||
            localRef.Local.Type is not IPointerTypeSymbol ||
            !state.TryGetDanglingLocal(localRef.Local, out var deadTarget))
        {
            return;
        }
        if (operation.Parent is ISimpleAssignmentOperation assignment && ReferenceEquals(assignment.Target, operation))
            return;
        ReportDangling(deadTarget, operation.Syntax.GetLocation(), state);
    }

    private static void ReportDangling(ILocalSymbol target, Location location, FunctionState state)
    {
        if (!state.Shared.TryAddReportedDangling(target, location.SourceSpan))
            return;
        state.Shared.AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.DanglingLocalPointer,
            location,
            target.Name,
            state.Function.Symbol.Name));
    }

    private static void CheckExcessiveLocalStorage(
        CudaFunctionPlan function,
        long totalBytes,
        long totalElements,
        FunctionSharedContext shared)
    {
        if (totalBytes <= SafeLocalStorageBytes && totalElements <= SafeLocalStorageElements)
            return;

        var exceeded = (totalBytes > SafeLocalStorageBytes, totalElements > SafeLocalStorageElements) switch
        {
            (true, true) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte and {SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limits",
            (true, false) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte safe limit",
            _ => $"{SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limit"
        };
        shared.AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.ExcessiveLocalStorage,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            totalBytes.ToString(CultureInfo.InvariantCulture),
            totalElements.ToString(CultureInfo.InvariantCulture),
            exceeded));
    }

    private void CollectFunctionFacts(
        IOperation root,
        FunctionSharedContext shared,
        out List<ThreadVaryingCandidate>? candidates,
        out long totalBytes,
        out long totalElements)
    {
        candidates = null;
        totalBytes = 0;
        totalElements = 0;
        var collectThreadVarying = shared.Function.Kind == CudaFunctionKind.Global;
        HashSet<SyntaxNode>? seenStackAllocs = null;
        HashSet<ILocalSymbol>? seenLocals = null;
        var syntax = shared.Function.Syntax;
        var model = shared.Function.Model;
        if (!collectThreadVarying || !syntax.GetFeatures(model).HasClosureOrDelegate)
        {
            foreach (var node in syntax.GetBodyOperations(model))
            {
                if (collectThreadVarying)
                    RecordThreadVaryingCandidate(node, ref candidates);
                if (node.Kind is OperationKind.LocalFunction or OperationKind.AnonymousFunction)
                    continue;
                CollectOuterFunctionFact(node, shared, ref seenStackAllocs, ref seenLocals, ref totalBytes, ref totalElements);
            }
            return;
        }

        var stack = new Stack<(IOperation Node, bool InsideNested)>(InitialWalkStackCapacity);
        stack.Push((root, false));
        while (stack.Count > 0)
        {
            var (node, insideNested) = stack.Pop();
            RecordThreadVaryingCandidate(node, ref candidates);
            var nextNested = insideNested || node.Kind is OperationKind.LocalFunction or OperationKind.AnonymousFunction;
            if (!nextNested)
                CollectOuterFunctionFact(node, shared, ref seenStackAllocs, ref seenLocals, ref totalBytes, ref totalElements);
            foreach (var child in node.ChildOperations)
                stack.Push((child, nextNested));
        }
    }

    private void CollectOuterFunctionFact(
        IOperation node,
        FunctionSharedContext shared,
        ref HashSet<SyntaxNode>? seenStackAllocs,
        ref HashSet<ILocalSymbol>? seenLocals,
        ref long totalBytes,
        ref long totalElements)
    {
        switch (node.Kind)
        {
            case OperationKind.VariableDeclarationGroup:
                if (node is IVariableDeclarationGroupOperation { Syntax: LocalDeclarationStatementSyntax decl } group &&
                    plan.TryGetStorageDeclaration(decl, out var storage))
                {
                    RegisterStoragePlanGroup(group, storage, shared);
                }
                break;
            case OperationKind.VariableDeclarator:
            case OperationKind.None:
            case OperationKind.Conversion:
            case OperationKind.Parenthesized:
                AccumulateLocalStorage(node, shared, ref seenStackAllocs, ref seenLocals, ref totalBytes, ref totalElements);
                break;
        }
    }

    private static void RegisterStoragePlanGroup(
        IVariableDeclarationGroupOperation group,
        CudaStoragePlan storage,
        FunctionSharedContext shared)
    {
        foreach (var declaration in group.Declarations)
        {
            foreach (var declarator in declaration.Declarators)
                shared.RegisterLocalStoragePlan(declarator.Symbol, storage);
        }
    }

    private void AccumulateLocalStorage(
        IOperation node,
        FunctionSharedContext shared,
        ref HashSet<SyntaxNode>? seenStackAllocs,
        ref HashSet<ILocalSymbol>? seenLocals,
        ref long totalBytes,
        ref long totalElements)
    {
        if (node is IVariableDeclaratorOperation declarator)
        {
            if (declarator.Symbol.RefKind == RefKind.None &&
                shared.TryGetLocalStoragePlan(declarator.Symbol) is null &&
                declarator.Symbol.Type.IsValueType &&
                !IsStackAllocInitializer(declarator) &&
                TryGetTypeLayout(declarator.Symbol.Type, out var size, out _) &&
                size > ScalarRegisterSizeLimit)
            {
                seenLocals ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                if (seenLocals.Add(declarator.Symbol))
                {
                    totalBytes += size;
                    totalElements += 1;
                }
            }
            return;
        }
        if (TryGetStackAllocLength(node, shared.Function, out var length, out _) &&
            node.Type is { } allocType &&
            TryGetElementType(allocType, out var elemType) &&
            TryGetTypeLayout(elemType, out var elemSize, out _))
        {
            seenStackAllocs ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
            if (seenStackAllocs.Add(node.Syntax))
            {
                totalElements += length;
                totalBytes += (long)length * elemSize;
            }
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

    private bool TryGetStackAllocLength(
        IOperation operation,
        CudaFunctionPlan function,
        out int length,
        out bool hasInitializers)
    {
        var unwrapped = UnwrapExpression(operation);
        var syntax = unwrapped.Syntax;
        if (syntax is StackAllocArrayCreationExpressionSyntax explicitAlloc)
        {
            hasInitializers = explicitAlloc.Initializer is { Expressions.Count: > 0 };
            if (explicitAlloc.Type is ArrayTypeSyntax { RankSpecifiers.Count: 1 } arrayType &&
                arrayType.RankSpecifiers[0].Sizes.Count == 1 &&
                arrayType.RankSpecifiers[0].Sizes[0] is var sizeSyntax &&
                sizeSyntax is not OmittedArraySizeExpressionSyntax &&
                TryConvertConstantLength(GetStackAllocSizeConstantValue(unwrapped, sizeSyntax, function), out length))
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

    private Optional<object?> GetStackAllocSizeConstantValue(
        IOperation stackAlloc,
        ExpressionSyntax sizeSyntax,
        CudaFunctionPlan function)
    {
        if (TryFindStackAllocSizeOperation(stackAlloc, sizeSyntax) is { } sizeOp)
            return GetConstantValueUnwrappingParentheses(sizeOp);
        if (function.Syntax.TryGetSyntaxOperation(sizeSyntax, out var prebound) && prebound is not null)
            return GetConstantValueUnwrappingParentheses(prebound);
        return GetSemanticModel(sizeSyntax, function).GetConstantValue(sizeSyntax);
    }

    private static IOperation? TryFindStackAllocSizeOperation(IOperation stackAlloc, ExpressionSyntax sizeSyntax)
    {
        foreach (var child in stackAlloc.ChildOperations)
        {
            if (ReferenceEquals(child.Syntax, sizeSyntax))
                return child;
            if (child is IConversionOperation conversion && ReferenceEquals(conversion.Operand.Syntax, sizeSyntax))
                return conversion.Operand;
        }
        return null;
    }

    private static Optional<object?> GetConstantValueUnwrappingParentheses(IOperation operation)
    {
        while (operation is IParenthesizedOperation parenthesized)
            operation = parenthesized.Operand;
        return operation.ConstantValue;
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
            TryGetTypeLayout(elementType, out var elemSize, out _))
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
                return state.TryGetKnownLength(localRef.Local, out var localBound) ? localBound : null;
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
        if (!TryGetTypeLayout(targetPointee, out var targetSize, out _) || targetSize <= 0)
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
                state.TryGetAlias(localRef.Local, out var alias) ? alias : localRef.Local,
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
                   TryGetPointerElementBase(unwrapped, state, out var baseOp) =>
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
            state.AddInitializedKey(key);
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

    private static HashSet<ILocalSymbol>? CollectLocalTargets(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped is ILocalReferenceOperation localRef)
            return state.TryGetPointsTo(localRef.Local, out var existing) ? existing : null;

        HashSet<ILocalSymbol>? result = null;
        CollectLocalTargetsInto(unwrapped, state, ref result);
        return result;
    }

    private static void CollectLocalTargetsInto(
        IOperation operation,
        FunctionState state,
        ref HashSet<ILocalSymbol>? result)
    {
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped)
        {
            case IAddressOfOperation address:
                if (GetRootLocalOfAddress(address.Reference) is { } target)
                {
                    result ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                    result.Add(target);
                }
                break;
            case ILocalReferenceOperation localRef when state.TryGetPointsTo(localRef.Local, out var existing):
                result ??= new HashSet<ILocalSymbol>(existing.Count, SymbolEqualityComparer.Default);
                result.UnionWith(existing);
                break;
            case IConditionalOperation conditional:
                CollectLocalTargetsInto(conditional.WhenTrue, state, ref result);
                if (conditional.WhenFalse is not null)
                    CollectLocalTargetsInto(conditional.WhenFalse, state, ref result);
                break;
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                CollectLocalTargetsInto(binary.LeftOperand, state, ref result);
                CollectLocalTargetsInto(binary.RightOperand, state, ref result);
                break;
        }
    }

    private static void ReportLocalTargetsAsDangling(IOperation operation, Location location, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped)
        {
            case IAddressOfOperation address:
                if (GetRootLocalOfAddress(address.Reference) is { } target)
                    ReportDangling(target, location, state);
                break;
            case ILocalReferenceOperation localRef when state.TryGetPointsTo(localRef.Local, out var existing):
                foreach (var pointedTarget in existing)
                    ReportDangling(pointedTarget, location, state);
                break;
            case IConditionalOperation conditional:
                ReportLocalTargetsAsDangling(conditional.WhenTrue, location, state);
                if (conditional.WhenFalse is not null)
                    ReportLocalTargetsAsDangling(conditional.WhenFalse, location, state);
                break;
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                ReportLocalTargetsAsDangling(binary.LeftOperand, location, state);
                ReportLocalTargetsAsDangling(binary.RightOperand, location, state);
                break;
        }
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
            TryGetPointerElementBase(unwrapped, state, out var baseOp) &&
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
        HashSet<ILocalSymbol>? Targets,
        ILocalSymbol? DanglingTarget);

    private sealed class ScopeFrame(ScopeFrame? parent, ILocalSymbol local, int depth)
    {
        public ScopeFrame? Parent { get; } = parent;
        public ILocalSymbol Local { get; } = local;
        public int Depth { get; } = depth;
        public int Length { get; } = parent is null ? 1 : parent.Length + 1;
    }

    private sealed class FunctionSharedContext(CudaFunctionPlan function)
    {
        private HashSet<ILocalSymbol>? threadVaryingLocals;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedOob;
        private HashSet<object>? reportedUninitialized;
        private HashSet<(ILocalSymbol, Microsoft.CodeAnalysis.Text.TextSpan)>? reportedDangling;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedRaces;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedMisaligned;
        private Dictionary<SyntaxNode, IOperation?>? operationCache;
        private Dictionary<ILocalSymbol, bool>? intraBlockVaryingCache;
        private Dictionary<ILocalSymbol, bool>? canonicalSingleThreadIndexCache;
        private HashSet<ILocalSymbol>? mutatedLocals;
        private Dictionary<ILocalSymbol, CudaStoragePlan>? localStoragePlans;
        private bool? usesFunctionsSyntax;
        private bool? functionSkipLocalsInit;

        public CudaFunctionPlan Function { get; } = function;
        public List<Diagnostic>? Diagnostics { get; private set; }

        public void AddDiagnostic(Diagnostic diagnostic)
        {
            Diagnostics ??= [];
            Diagnostics.Add(diagnostic);
        }

        public bool IsThreadVaryingLocal(ILocalSymbol local) =>
            threadVaryingLocals is not null && threadVaryingLocals.Contains(local);

        public void SetThreadVaryingLocals(HashSet<ILocalSymbol> locals) =>
            threadVaryingLocals = locals;

        public bool TryAddReportedOob(Microsoft.CodeAnalysis.Text.TextSpan span)
        {
            reportedOob ??= [];
            return reportedOob.Add(span);
        }

        public bool TryAddReportedUninitialized(object key)
        {
            reportedUninitialized ??= [];
            return reportedUninitialized.Add(key);
        }

        public bool TryAddReportedDangling(ILocalSymbol target, Microsoft.CodeAnalysis.Text.TextSpan span)
        {
            reportedDangling ??= [];
            return reportedDangling.Add((target, span));
        }

        public bool TryAddReportedRace(Microsoft.CodeAnalysis.Text.TextSpan span)
        {
            reportedRaces ??= [];
            return reportedRaces.Add(span);
        }

        public bool TryAddReportedMisaligned(Microsoft.CodeAnalysis.Text.TextSpan span)
        {
            reportedMisaligned ??= [];
            return reportedMisaligned.Add(span);
        }

        public Dictionary<SyntaxNode, IOperation?> GetOperationCache() =>
            operationCache ??= new Dictionary<SyntaxNode, IOperation?>(SyntaxNodeReferenceComparer.Instance);

        public Dictionary<ILocalSymbol, bool> GetIntraBlockVaryingCache() =>
            intraBlockVaryingCache ??= new Dictionary<ILocalSymbol, bool>(SymbolEqualityComparer.Default);

        public Dictionary<ILocalSymbol, bool> GetCanonicalSingleThreadIndexCache() =>
            canonicalSingleThreadIndexCache ??= new Dictionary<ILocalSymbol, bool>(SymbolEqualityComparer.Default);

        public HashSet<ILocalSymbol>? MutatedLocals
        {
            get => mutatedLocals;
            set => mutatedLocals = value;
        }

        public void RegisterLocalStoragePlan(ILocalSymbol local, CudaStoragePlan storage)
        {
            localStoragePlans ??= new Dictionary<ILocalSymbol, CudaStoragePlan>(SymbolEqualityComparer.Default);
            localStoragePlans[local] = storage;
        }

        public CudaStoragePlan? TryGetLocalStoragePlan(ILocalSymbol local) =>
            localStoragePlans is not null && localStoragePlans.TryGetValue(local, out var storage)
                ? storage
                : null;

        public bool GetUsesFunctionsSyntax(SyntaxNode node)
        {
            if (usesFunctionsSyntax is { } cached)
                return cached;
            var found = false;
            var root = node.SyntaxTree.GetRoot();
            foreach (var token in root.DescendantTokens())
            {
                if (string.Equals(token.ValueText, "CudaCalls", StringComparison.Ordinal))
                {
                    found = true;
                    break;
                }
            }
            usesFunctionsSyntax = found;
            return found;
        }

        public bool GetFunctionSkipLocalsInit(ILocalSymbol local)
        {
            if (functionSkipLocalsInit is { } cached)
                return cached;
            var result = CudaEmissionPlan.IsSkipLocalsInit(local);
            functionSkipLocalsInit = result;
            return result;
        }
    }

    private sealed partial class FunctionState(FunctionSharedContext shared)
    {
        private const int SharedKnownLengths = 1 << 0;
        private const int SharedAlignments = 1 << 1;
        private const int SharedAliases = 1 << 2;
        private const int SharedUninitializedKeys = 1 << 3;
        private const int SharedInitializedKeys = 1 << 4;
        private const int SharedPendingBarrierInitKeys = 1 << 5;
        private const int SharedPointsTo = 1 << 6;
        private const int SharedDeadLocals = 1 << 7;
        private const int SharedDanglingLocals = 1 << 8;
        private const int SharedSharedLocals = 1 << 9;
        private const int SharedSharedScalarLocals = 1 << 10;
        private const int SharedSharedViewLocals = 1 << 11;
        private const int SharedGlobalLocals = 1 << 12;
        private const int SharedAll = (1 << 13) - 1;

        private ScopeFrame? currentScope;
        private int sharedMask;
        private Dictionary<ILocalSymbol, BoundedStorage>? knownLengths;
        private Dictionary<ILocalSymbol, AlignmentInfo>? alignments;
        private Dictionary<ILocalSymbol, object>? aliases;
        private Dictionary<object, UninitializedInfo>? uninitializedKeys;
        private HashSet<object>? initializedKeys;
        private HashSet<object>? pendingBarrierInitKeys;
        private Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>? pointsTo;
        private HashSet<ILocalSymbol>? deadLocals;
        private Dictionary<ILocalSymbol, ILocalSymbol>? danglingLocals;
        private HashSet<ILocalSymbol>? sharedLocals;
        private HashSet<ILocalSymbol>? sharedScalarLocals;
        private HashSet<ILocalSymbol>? sharedViewLocals;
        private HashSet<ILocalSymbol>? globalLocals;

        public FunctionSharedContext Shared { get; } = shared;
        public CudaFunctionPlan Function => Shared.Function;
        public bool IsThreadGuarded { get; set; }
        public int ScopeDepth { get; private set; }
        public bool HasUninitializedKeys => uninitializedKeys is { Count: > 0 };
        public bool HasDanglingLocals => danglingLocals is { Count: > 0 };

        public void PushScope() => ScopeDepth++;

        public void DeclareLocal(ILocalSymbol local) =>
            currentScope = new ScopeFrame(currentScope, local, ScopeDepth);

        public void PopScope()
        {
            var deadDepth = ScopeDepth;
            ScopeDepth--;
            var firstDead = currentScope;
            if (firstDead is null || firstDead.Depth < deadDepth)
                return;
            var count = 0;
            var cursor = firstDead;
            while (cursor is not null && cursor.Depth == deadDepth)
            {
                count++;
                cursor = cursor.Parent;
            }
            currentScope = cursor;
            if (pointsTo is null || pointsTo.Count == 0)
                return;
            if (count == 1)
            {
                var soleDead = firstDead.Local;
                AddTo(ref deadLocals, SharedDeadLocals, soleDead, SymbolEqualityComparer.Default);
                MarkDanglingForSoleDead(soleDead);
                return;
            }
            MarkDanglingForDeadRange(firstDead, deadDepth, count);
        }

        private void MarkDanglingForDeadRange(ScopeFrame firstDead, int deadDepth, int count)
        {
            var dead = new HashSet<ILocalSymbol>(count, SymbolEqualityComparer.Default);
            var deadSet = EnsureWritable(ref deadLocals, SharedDeadLocals, SymbolEqualityComparer.Default);
            for (ScopeFrame? cursor = firstDead; cursor is not null && cursor.Depth == deadDepth; cursor = cursor.Parent)
            {
                dead.Add(cursor.Local);
                deadSet.Add(cursor.Local);
            }
            if (pointsTo is null)
                return;
            foreach (var (pointer, targets) in pointsTo)
            {
                if (dead.Contains(pointer))
                    continue;
                if (FindFirstDeadLocal(targets, dead) is { } deadTarget)
                    SetDanglingLocal(pointer, deadTarget);
            }
        }

        private void MarkDanglingForSoleDead(ILocalSymbol soleDead)
        {
            if (pointsTo is null)
                return;
            foreach (var (pointer, targets) in pointsTo)
            {
                if (SymbolEqualityComparer.Default.Equals(pointer, soleDead))
                    continue;
                if (targets.Contains(soleDead))
                    SetDanglingLocal(pointer, soleDead);
            }
        }

        public bool TryGetKnownLength(ILocalSymbol local, out BoundedStorage bounded)
        {
            if (knownLengths is not null && knownLengths.TryGetValue(local, out var value))
            {
                bounded = value;
                return true;
            }
            bounded = null!;
            return false;
        }

        public void SetKnownLength(ILocalSymbol local, BoundedStorage value) =>
            SetIn(ref knownLengths, SharedKnownLengths, local, value, SymbolEqualityComparer.Default);

        public void RemoveKnownLength(ILocalSymbol local) =>
            RemoveFrom(ref knownLengths, SharedKnownLengths, local, SymbolEqualityComparer.Default);

        public bool TryGetAlignment(ILocalSymbol local, out AlignmentInfo alignment)
        {
            if (alignments is not null && alignments.TryGetValue(local, out var value))
            {
                alignment = value;
                return true;
            }
            alignment = null!;
            return false;
        }

        public void SetAlignment(ILocalSymbol local, AlignmentInfo value) =>
            SetIn(ref alignments, SharedAlignments, local, value, SymbolEqualityComparer.Default);

        public void RemoveAlignment(ILocalSymbol local) =>
            RemoveFrom(ref alignments, SharedAlignments, local, SymbolEqualityComparer.Default);

        public bool TryGetAlias(ILocalSymbol local, out object alias)
        {
            if (aliases is not null && aliases.TryGetValue(local, out var value))
            {
                alias = value;
                return true;
            }
            alias = null!;
            return false;
        }

        public void BindAlias(ILocalSymbol local, object key) =>
            SetIn(ref aliases, SharedAliases, local, key, SymbolEqualityComparer.Default);

        public bool IsKeyInitialized(object key) =>
            initializedKeys is not null && initializedKeys.Contains(key);

        public void AddInitializedKey(object key) =>
            AddTo(ref initializedKeys, SharedInitializedKeys, key, null);

        public bool TryGetUninitializedKey(object key, out UninitializedInfo info)
        {
            if (uninitializedKeys is not null && uninitializedKeys.TryGetValue(key, out var value))
            {
                info = value;
                return true;
            }
            info = null!;
            return false;
        }

        public void MarkUninitialized(ILocalSymbol local, string name, bool isShared) =>
            MarkUninitializedKey(TryGetAlias(local, out var alias) ? alias : local, name, isShared);

        public void MarkUninitializedKey(object key, string name, bool isShared)
        {
            if (!IsKeyInitialized(key))
                SetIn(ref uninitializedKeys, SharedUninitializedKeys, key, new UninitializedInfo(name, isShared), null);
        }

        public void MarkInitialized(ILocalSymbol local)
        {
            AddInitializedKey(local);
            if (TryGetAlias(local, out var alias))
                AddInitializedKey(alias);
        }

        public void PromotePendingBarrierInits()
        {
            if (pendingBarrierInitKeys is null || pendingBarrierInitKeys.Count == 0)
                return;
            if (initializedKeys is null || initializedKeys.Count == 0)
            {
                initializedKeys = pendingBarrierInitKeys;
                if ((sharedMask & SharedPendingBarrierInitKeys) != 0)
                    sharedMask |= SharedInitializedKeys;
                else
                    sharedMask &= ~SharedInitializedKeys;
            }
            else
            {
                EnsureWritable(ref initializedKeys, SharedInitializedKeys, null).UnionWith(pendingBarrierInitKeys);
            }
            pendingBarrierInitKeys = null;
            sharedMask &= ~SharedPendingBarrierInitKeys;
        }

        public static void RecordPendingBarrierSharedWrites(
            FunctionState entry,
            FunctionState singleThreadBranch,
            FunctionState joined)
        {
            if (singleThreadBranch.initializedKeys is null ||
                singleThreadBranch.initializedKeys.Count == 0 ||
                entry.uninitializedKeys is null ||
                entry.uninitializedKeys.Count == 0 ||
                ReferenceEquals(entry.initializedKeys, singleThreadBranch.initializedKeys))
            {
                return;
            }
            foreach (var key in singleThreadBranch.initializedKeys)
            {
                if (!entry.IsKeyInitialized(key) &&
                    entry.uninitializedKeys.TryGetValue(key, out var info) &&
                    info.IsShared)
                {
                    joined.AddTo(ref joined.pendingBarrierInitKeys, SharedPendingBarrierInitKeys, key, null);
                }
            }
        }

        public bool TryGetUninitialized(ILocalSymbol local, out string name, out bool isShared)
        {
            if (uninitializedKeys is null || uninitializedKeys.Count == 0)
            {
                name = string.Empty;
                isShared = false;
                return false;
            }
            var key = TryGetAlias(local, out var alias) ? alias : local;
            if (!IsKeyInitialized(key) && uninitializedKeys.TryGetValue(key, out var info))
            {
                name = info.Name;
                isShared = info.IsShared;
                return true;
            }
            name = string.Empty;
            isShared = false;
            return false;
        }

        public bool TryGetPointsTo(ILocalSymbol local, out HashSet<ILocalSymbol> targets)
        {
            if (pointsTo is not null && pointsTo.TryGetValue(local, out var value))
            {
                targets = value;
                return true;
            }
            targets = null!;
            return false;
        }

        public void SetPointsTo(ILocalSymbol local, HashSet<ILocalSymbol> targets) =>
            SetIn(ref pointsTo, SharedPointsTo, local, targets, SymbolEqualityComparer.Default);

        public ILocalSymbol? FindFirstDeadTarget(HashSet<ILocalSymbol> targets) =>
            deadLocals is null || deadLocals.Count == 0 ? null : FindFirstDeadLocal(targets, deadLocals);

        public bool TryGetDanglingLocal(ILocalSymbol local, out ILocalSymbol deadTarget)
        {
            if (danglingLocals is not null && danglingLocals.TryGetValue(local, out var value))
            {
                deadTarget = value;
                return true;
            }
            deadTarget = null!;
            return false;
        }

        public void SetDanglingLocal(ILocalSymbol local, ILocalSymbol deadTarget) =>
            SetIn(ref danglingLocals, SharedDanglingLocals, local, deadTarget, SymbolEqualityComparer.Default);

        public bool IsSharedLocal(ILocalSymbol local) =>
            sharedLocals is not null && sharedLocals.Contains(local);

        public void AddSharedLocal(ILocalSymbol local) =>
            AddTo(ref sharedLocals, SharedSharedLocals, local, SymbolEqualityComparer.Default);

        public bool IsSharedScalarLocal(ILocalSymbol local) =>
            sharedScalarLocals is not null && sharedScalarLocals.Contains(local);

        public void AddSharedScalarLocal(ILocalSymbol local) =>
            AddTo(ref sharedScalarLocals, SharedSharedScalarLocals, local, SymbolEqualityComparer.Default);

        public bool IsSharedViewLocal(ILocalSymbol local) =>
            sharedViewLocals is not null && sharedViewLocals.Contains(local);

        public void AddSharedViewLocal(ILocalSymbol local) =>
            AddTo(ref sharedViewLocals, SharedSharedViewLocals, local, SymbolEqualityComparer.Default);

        public bool IsGlobalLocal(ILocalSymbol local) =>
            globalLocals is not null && globalLocals.Contains(local);

        public void AddGlobalLocal(ILocalSymbol local) =>
            AddTo(ref globalLocals, SharedGlobalLocals, local, SymbolEqualityComparer.Default);

        public void ClearPointerFacts(ILocalSymbol local)
        {
            RemoveFrom(ref knownLengths, SharedKnownLengths, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref alignments, SharedAlignments, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref aliases, SharedAliases, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref pointsTo, SharedPointsTo, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref danglingLocals, SharedDanglingLocals, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref sharedLocals, SharedSharedLocals, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref sharedScalarLocals, SharedSharedScalarLocals, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref sharedViewLocals, SharedSharedViewLocals, local, SymbolEqualityComparer.Default);
            RemoveFrom(ref globalLocals, SharedGlobalLocals, local, SymbolEqualityComparer.Default);
        }

        private Dictionary<TKey, TValue> EnsureWritable<TKey, TValue>(
            ref Dictionary<TKey, TValue>? field,
            int slot,
            IEqualityComparer<TKey>? comparer) where TKey : notnull
        {
            if (field is null)
            {
                field = new Dictionary<TKey, TValue>(comparer);
                sharedMask &= ~slot;
            }
            else if ((sharedMask & slot) != 0)
            {
                field = new Dictionary<TKey, TValue>(field, comparer);
                sharedMask &= ~slot;
            }
            return field;
        }

        private HashSet<T> EnsureWritable<T>(
            ref HashSet<T>? field,
            int slot,
            IEqualityComparer<T>? comparer)
        {
            if (field is null)
            {
                field = new HashSet<T>(comparer);
                sharedMask &= ~slot;
            }
            else if ((sharedMask & slot) != 0)
            {
                field = new HashSet<T>(field, comparer);
                sharedMask &= ~slot;
            }
            return field;
        }

        private void SetIn<TKey, TValue>(
            ref Dictionary<TKey, TValue>? field,
            int slot,
            TKey key,
            TValue value,
            IEqualityComparer<TKey>? comparer) where TKey : notnull
        {
            if (field is not null &&
                field.TryGetValue(key, out var existing) &&
                EqualityComparer<TValue>.Default.Equals(existing, value))
            {
                return;
            }
            EnsureWritable(ref field, slot, comparer)[key] = value;
        }

        private void AddTo<T>(
            ref HashSet<T>? field,
            int slot,
            T item,
            IEqualityComparer<T>? comparer)
        {
            if (field is not null && field.Contains(item))
                return;
            EnsureWritable(ref field, slot, comparer).Add(item);
        }

        private void RemoveFrom<TKey, TValue>(
            ref Dictionary<TKey, TValue>? field,
            int slot,
            TKey key,
            IEqualityComparer<TKey>? comparer) where TKey : notnull
        {
            if (field is null || !field.ContainsKey(key))
                return;
            var writable = EnsureWritable(ref field, slot, comparer);
            writable.Remove(key);
            if (writable.Count == 0)
                field = null;
        }

        private void RemoveFrom<T>(
            ref HashSet<T>? field,
            int slot,
            T item,
            IEqualityComparer<T>? comparer)
        {
            if (field is null || !field.Contains(item))
                return;
            var writable = EnsureWritable(ref field, slot, comparer);
            writable.Remove(item);
            if (writable.Count == 0)
                field = null;
        }
    }
}
