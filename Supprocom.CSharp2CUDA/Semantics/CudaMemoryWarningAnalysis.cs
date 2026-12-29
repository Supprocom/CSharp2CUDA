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
    private const int ParallelFunctionThreshold = 32;
    private const int InitialWalkStackCapacity = 32;
    private const int PureExpressionNodeBudget = 16;

    [Flags]
    private enum FunctionCapabilities
    {
        None = 0,
        BoundedStorage = 1 << 0,
        Uninitialized = 1 << 1,
        AddressOf = 1 << 2,
        KernelRace = 1 << 3,
        PointerCast = 1 << 4
    }

    private static readonly HashSet<ILocalSymbol> EmptyLocalSet = new(SymbolEqualityComparer.Default);

    private bool isParallel;
    private Dictionary<ITypeSymbol, (bool Found, int Size, int Alignment)>? sequentialTypeLayoutCache;
    private Dictionary<IParameterSymbol, bool>? sequentialReadOnlyParameterCache;
    private ConcurrentDictionary<ITypeSymbol, (bool Found, int Size, int Alignment)>? parallelTypeLayoutCache;
    private ConcurrentDictionary<IParameterSymbol, bool>? parallelReadOnlyParameterCache;

    public void Analyze()
    {
        var functions = plan.Functions;
        if (!ShouldRunParallel(functions))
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

        isParallel = true;
        parallelTypeLayoutCache = new ConcurrentDictionary<ITypeSymbol, (bool Found, int Size, int Alignment)>(
            SymbolEqualityComparer.Default);
        parallelReadOnlyParameterCache = new ConcurrentDictionary<IParameterSymbol, bool>(
            SymbolEqualityComparer.Default);

        var slots = new List<Diagnostic>?[functions.Length];
        var options = new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(1, Environment.ProcessorCount / 2)
        };
        Parallel.For(0, functions.Length, options, index =>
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

    private static bool ShouldRunParallel(ImmutableArray<CudaFunctionPlan> functions)
    {
        if (functions.Length < ParallelFunctionThreshold)
            return false;
        var analyzable = 0;
        foreach (var function in functions)
        {
            if (function.IsExternal || function.HasAsmAttribute)
                continue;
            analyzable++;
            if (analyzable >= ParallelFunctionThreshold)
                return true;
        }
        return false;
    }

    private List<Diagnostic>? AnalyzeFunction(CudaFunctionPlan function)
    {
        var root = function.Syntax.GetBodyRoot(function.Model);
        if (root is null)
            return null;

        var facts = CollectFunctionFacts(function, root, out var candidates);

        List<Diagnostic>? functionDiagnostics = null;
        if (facts.TotalBytes > SafeLocalStorageBytes || facts.TotalElements > SafeLocalStorageElements)
            functionDiagnostics = [CreateExcessiveLocalStorageDiagnostic(function, facts.TotalBytes, facts.TotalElements)];

        if (facts.Capabilities == FunctionCapabilities.None)
            return functionDiagnostics;

        var shared = new FunctionSharedContext(
            function,
            facts.Capabilities,
            facts.HasPointerLocalReassignment,
            facts.LocalStoragePlans,
            facts.FunctionSkipLocalsInit,
            functionDiagnostics);
        if (candidates is { Count: > 0 })
            ResolveThreadVaryingLocals(candidates, shared);
        var state = new FunctionState(shared);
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
        if (isParallel)
        {
            var concurrent = parallelReadOnlyParameterCache!;
            if (concurrent.TryGetValue(parameter, out var cached))
                return cached;
            var result = plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
            concurrent.TryAdd(parameter, result);
            return result;
        }
        sequentialReadOnlyParameterCache ??= new Dictionary<IParameterSymbol, bool>(SymbolEqualityComparer.Default);
        if (sequentialReadOnlyParameterCache.TryGetValue(parameter, out var sequentialCached))
            return sequentialCached;
        var sequentialResult = plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
        sequentialReadOnlyParameterCache[parameter] = sequentialResult;
        return sequentialResult;
    }

    private bool TryGetTypeLayout(ITypeSymbol type, out int size, out int alignment)
    {
        if (TryGetFastTypeLayout(type, out size, out alignment))
            return true;
        if (isParallel)
        {
            var concurrent = parallelTypeLayoutCache!;
            if (concurrent.TryGetValue(type, out var cached))
            {
                size = cached.Size;
                alignment = cached.Alignment;
                return cached.Found;
            }
            var found = plan.TryGetTypeLayout(type, out size, out alignment);
            concurrent.TryAdd(type, (found, size, alignment));
            return found;
        }
        sequentialTypeLayoutCache ??=
            new Dictionary<ITypeSymbol, (bool Found, int Size, int Alignment)>(SymbolEqualityComparer.Default);
        if (sequentialTypeLayoutCache.TryGetValue(type, out var sequentialCached))
        {
            size = sequentialCached.Size;
            alignment = sequentialCached.Alignment;
            return sequentialCached.Found;
        }
        var sequentialFound = plan.TryGetTypeLayout(type, out size, out alignment);
        sequentialTypeLayoutCache[type] = (sequentialFound, size, alignment);
        return sequentialFound;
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
        if (state.CanSkipGuardedSubtree)
            return;
        switch (operation.Kind)
        {
            case OperationKind.Block:
                WalkBlock((IBlockOperation)operation, state);
                return;
            case OperationKind.ExpressionStatement:
                WalkOperation(((IExpressionStatementOperation)operation).Operation, state);
                return;
            case OperationKind.SimpleAssignment:
                WalkAssignment((ISimpleAssignmentOperation)operation, state);
                return;
            case OperationKind.Invocation:
                WalkInvocation((IInvocationOperation)operation, state);
                return;
            case OperationKind.LocalReference:
                if (state.HasDanglingLocals)
                    CheckDanglingUse(operation, state);
                if (state.HasUninitializedKeys)
                    CheckUninitializedRead(operation, state);
                return;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                WalkOperation(binary.LeftOperand, state);
                WalkOperation(binary.RightOperand, state);
                return;
            case OperationKind.Unary:
                WalkOperation(((IUnaryOperation)operation).Operand, state);
                return;
            case OperationKind.Conversion:
                WalkConversion((IConversionOperation)operation, state);
                return;
            case OperationKind.FieldReference:
                if (((IFieldReferenceOperation)operation).Instance is { } fieldInstance)
                    WalkOperation(fieldInstance, state);
                return;
            case OperationKind.LocalFunction:
            case OperationKind.AnonymousFunction:
            case OperationKind.Literal:
            case OperationKind.ParameterReference:
            case OperationKind.InstanceReference:
            case OperationKind.DefaultValue:
            case OperationKind.SizeOf:
            case OperationKind.TypeOf:
            case OperationKind.NameOf:
            case OperationKind.Branch:
            case OperationKind.Empty:
            case OperationKind.Discard:
                return;
            default:
                WalkSecondaryOperation(operation, state);
                return;
        }
    }

    private void WalkSecondaryOperation(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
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
            case OperationKind.Loop:
                if (WalkLoop(operation, state))
                    return;
                break;
            case OperationKind.Return:
                WalkReturn((IReturnOperation)operation, state);
                return;
            case OperationKind.CompoundAssignment:
                WalkCompoundAssignment((ICompoundAssignmentOperation)operation, state);
                return;
            case OperationKind.Increment:
            case OperationKind.Decrement:
                WalkIncrement((IIncrementOrDecrementOperation)operation, state);
                return;
            case OperationKind.Parenthesized:
                if (state.HasDanglingLocals)
                    CheckDanglingUse(operation, state);
                if (state.HasUninitializedKeys)
                    CheckUninitializedRead(operation, state);
                WalkOperation(((IParenthesizedOperation)operation).Operand, state);
                return;
            default:
                WalkFallbackOperation(operation, state);
                return;
        }

        CheckExpressionWarnings(operation, state, isWrite: false);
        foreach (var child in operation.ChildOperations)
            WalkOperation(child, state);
    }

    private bool WalkLoop(IOperation operation, FunctionState state)
    {
        if (operation is IForLoopOperation forLoop)
        {
            WalkForLoop(forLoop, state);
            return true;
        }
        if (operation is IWhileLoopOperation whileLoop)
        {
            WalkWhileLoop(whileLoop, state);
            return true;
        }
        return false;
    }

    private void WalkFallbackOperation(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.ArrayElementReference:
                WalkArrayElementReference((IArrayElementReferenceOperation)operation, state);
                return;
            case OperationKind.ImplicitIndexerReference:
                WalkImplicitIndexerReference((IImplicitIndexerReferenceOperation)operation, state);
                return;
            case OperationKind.PropertyReference:
                WalkPropertyReference((IPropertyReferenceOperation)operation, state);
                return;
            case OperationKind.Argument:
                WalkOperation(((IArgumentOperation)operation).Value, state);
                return;
            case OperationKind.Labeled:
                if (((ILabeledOperation)operation).Operation is { } labeledBody)
                    WalkOperation(labeledBody, state);
                return;
            case OperationKind.MethodReference:
                if (((IMethodReferenceOperation)operation).Instance is { } methodInstance)
                    WalkOperation(methodInstance, state);
                return;
        }

        CheckExpressionWarnings(operation, state, isWrite: false);
        foreach (var child in operation.ChildOperations)
            WalkOperation(child, state);
    }

    private void WalkConversion(IConversionOperation conversion, FunctionState state)
    {
        if (state.HasDanglingLocals)
            CheckDanglingUse(conversion, state);
        if ((state.Shared.Capabilities & FunctionCapabilities.PointerCast) != FunctionCapabilities.None &&
            !conversion.IsImplicit &&
            conversion.Type is IPointerTypeSymbol)
        {
            CheckMisalignedCast(conversion, state);
        }
        if (state.HasUninitializedKeys)
            CheckUninitializedRead(conversion, state);
        WalkOperation(conversion.Operand, state);
    }

    private void WalkArrayElementReference(IArrayElementReferenceOperation arrayElement, FunctionState state)
    {
        if ((state.Shared.Capabilities & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None)
            CheckOutOfBounds(arrayElement, state, isWrite: false);
        if (state.HasUninitializedKeys)
            CheckUninitializedRead(arrayElement, state);
        WalkOperation(arrayElement.ArrayReference, state);
        foreach (var index in arrayElement.Indices)
            WalkOperation(index, state);
    }

    private void WalkImplicitIndexerReference(IImplicitIndexerReferenceOperation indexer, FunctionState state)
    {
        if ((state.Shared.Capabilities & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None)
            CheckOutOfBounds(indexer, state, isWrite: false);
        if (state.HasUninitializedKeys)
            CheckUninitializedRead(indexer, state);
        if (indexer.Instance is { } instance)
            WalkOperation(instance, state);
        WalkOperation(indexer.Argument, state);
    }

    private void WalkPropertyReference(IPropertyReferenceOperation property, FunctionState state)
    {
        if (property.Property.IsIndexer)
        {
            if ((state.Shared.Capabilities & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None)
                CheckOutOfBounds(property, state, isWrite: false);
            if (state.HasUninitializedKeys)
                CheckUninitializedRead(property, state);
        }
        if (property.Instance is { } instance)
            WalkOperation(instance, state);
        foreach (var argument in property.Arguments)
            WalkOperation(argument.Value, state);
    }

    private void WalkChildren(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.LocalReference:
            case OperationKind.ParameterReference:
            case OperationKind.Literal:
            case OperationKind.InstanceReference:
            case OperationKind.DefaultValue:
            case OperationKind.SizeOf:
            case OperationKind.TypeOf:
            case OperationKind.NameOf:
            case OperationKind.Discard:
                return;
            case OperationKind.FieldReference:
                if (((IFieldReferenceOperation)operation).Instance is { } fieldInstance)
                    WalkOperation(fieldInstance, state);
                return;
            case OperationKind.Conversion:
                WalkOperation(((IConversionOperation)operation).Operand, state);
                return;
            case OperationKind.Parenthesized:
                WalkOperation(((IParenthesizedOperation)operation).Operand, state);
                return;
            case OperationKind.Unary:
                WalkOperation(((IUnaryOperation)operation).Operand, state);
                return;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                WalkOperation(binary.LeftOperand, state);
                WalkOperation(binary.RightOperand, state);
                return;
            case OperationKind.AddressOf:
                WalkOperation(((IAddressOfOperation)operation).Reference, state);
                return;
            default:
                foreach (var child in operation.ChildOperations)
                    WalkOperation(child, state);
                return;
        }
    }

    private void WalkBlock(IBlockOperation block, FunctionState state)
    {
        var caps = state.Shared.Capabilities;
        var trackScopes = (caps & FunctionCapabilities.AddressOf) != FunctionCapabilities.None;
        if (trackScopes)
            state.PushScope();
        var savedGuarded = state.IsThreadGuarded;
        var checkThreadGuard = (caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None;
        foreach (var statement in block.Operations)
        {
            if (state.CanSkipGuardedSubtree)
                break;
            WalkOperation(statement, state);
            if (checkThreadGuard &&
                !state.IsThreadGuarded &&
                statement.Kind == OperationKind.Conditional)
            {
                var conditional = (IConditionalOperation)statement;
                if (conditional.WhenFalse is null &&
                    AlwaysExits(conditional.WhenTrue) &&
                    IsSingleThreadDisqualifyingGuard(conditional.Condition, state))
                {
                    state.IsThreadGuarded = true;
                }
            }
        }
        state.IsThreadGuarded = savedGuarded;
        if (trackScopes)
            state.PopScope();
    }

    private void WalkConditional(IConditionalOperation conditional, FunctionState state)
    {
        WalkOperation(conditional.Condition, state);
        if (conditional.Type is not null &&
            conditional.WhenFalse is { } pureWhenFalse &&
            IsPureTernaryBranchPair(conditional.WhenTrue, pureWhenFalse))
        {
            WalkOperation(conditional.WhenTrue, state);
            WalkOperation(pureWhenFalse, state);
            return;
        }

        var caps = state.Shared.Capabilities;
        var isGlobal = (caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None;
        var needSingleThreadGuard =
            (isGlobal && !state.IsThreadGuarded) ||
            (conditional.WhenFalse is null && state.HasUninitializedKeys);
        var singleThreadGuard = needSingleThreadGuard && IsSingleThreadGuard(conditional.Condition, state);

        if (singleThreadGuard &&
            caps == FunctionCapabilities.KernelRace &&
            !state.Shared.HasPointerLocalReassignment)
        {
            if (conditional.WhenFalse is { } guardedWhenFalse)
                WalkConditionalElseWithUnmodifiedThen(conditional.Condition, conditional.WhenTrue, guardedWhenFalse, state);
            return;
        }

        var thenState = state.Clone();
        if (singleThreadGuard)
            thenState.IsThreadGuarded = true;
        WalkOperation(conditional.WhenTrue, thenState);
        thenState.IsThreadGuarded = state.IsThreadGuarded;
        var thenExits = AlwaysExits(conditional.WhenTrue);

        if (conditional.WhenFalse is not { } whenFalse)
        {
            if (thenExits)
                return;
            if (singleThreadGuard && state.HasUninitializedKeys)
            {
                var joined = FunctionState.Join(state, thenState);
                FunctionState.RecordPendingBarrierSharedWrites(state, thenState, joined);
                state.Adopt(joined);
            }
            else
            {
                state.JoinWith(thenState);
            }
            return;
        }

        WalkConditionalElse(conditional.Condition, whenFalse, state, thenState, thenExits, isGlobal);
    }

    private void WalkConditionalElseWithUnmodifiedThen(
        IOperation condition,
        IOperation whenTrue,
        IOperation whenFalse,
        FunctionState state)
    {
        var thenExits = AlwaysExits(whenTrue);
        var elseState = state.Clone();
        if (!state.IsThreadGuarded && IsSingleThreadDisqualifyingGuard(condition, state))
            elseState.IsThreadGuarded = true;
        WalkOperation(whenFalse, elseState);
        elseState.IsThreadGuarded = state.IsThreadGuarded;
        var elseExits = AlwaysExits(whenFalse);

        if (thenExits && !elseExits)
            state.Adopt(elseState);
        else if (!thenExits && !elseExits)
            state.JoinWith(elseState);
    }

    private void WalkConditionalElse(
        IOperation condition,
        IOperation whenFalse,
        FunctionState state,
        FunctionState thenState,
        bool thenExits,
        bool isGlobal)
    {
        var elseState = state.Clone();
        if (isGlobal && !state.IsThreadGuarded && IsSingleThreadDisqualifyingGuard(condition, state))
            elseState.IsThreadGuarded = true;
        WalkOperation(whenFalse, elseState);
        elseState.IsThreadGuarded = state.IsThreadGuarded;
        var elseExits = AlwaysExits(whenFalse);

        if (thenExits && !elseExits)
        {
            state.Adopt(elseState);
        }
        else if (elseExits && !thenExits)
        {
            state.Adopt(thenState);
        }
        else if (!thenExits && !elseExits)
        {
            thenState.JoinWith(elseState);
            state.Adopt(thenState);
        }
    }

    private static bool IsPureTernaryBranchPair(IOperation whenTrue, IOperation whenFalse)
    {
        var budget = PureExpressionNodeBudget;
        return IsStatePureExpression(whenTrue, ref budget) &&
            IsStatePureExpression(whenFalse, ref budget);
    }

    private static bool IsStatePureExpression(IOperation operation, ref int budget)
    {
        if (--budget < 0)
            return false;
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.ParameterReference:
            case OperationKind.LocalReference:
            case OperationKind.InstanceReference:
            case OperationKind.DefaultValue:
            case OperationKind.SizeOf:
            case OperationKind.TypeOf:
            case OperationKind.NameOf:
            case OperationKind.Discard:
                return true;
            case OperationKind.Conversion:
                return IsStatePureExpression(((IConversionOperation)operation).Operand, ref budget);
            case OperationKind.Parenthesized:
                return IsStatePureExpression(((IParenthesizedOperation)operation).Operand, ref budget);
            case OperationKind.Unary:
                return IsStatePureExpression(((IUnaryOperation)operation).Operand, ref budget);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                return IsStatePureExpression(binary.LeftOperand, ref budget) &&
                    IsStatePureExpression(binary.RightOperand, ref budget);
            case OperationKind.FieldReference:
                return ((IFieldReferenceOperation)operation).Instance is not { } fieldInstance ||
                    IsStatePureExpression(fieldInstance, ref budget);
            default:
                return IsStatePureComplexExpression(operation, ref budget);
        }
    }

    private static bool IsStatePureComplexExpression(IOperation operation, ref int budget)
    {
        switch (operation.Kind)
        {
            case OperationKind.ArrayElementReference:
                return IsPureArrayElement((IArrayElementReferenceOperation)operation, ref budget);
            case OperationKind.ImplicitIndexerReference:
                var indexer = (IImplicitIndexerReferenceOperation)operation;
                return (indexer.Instance is null || IsStatePureExpression(indexer.Instance, ref budget)) &&
                    IsStatePureExpression(indexer.Argument, ref budget);
            case OperationKind.PropertyReference:
                return IsPurePropertyReference((IPropertyReferenceOperation)operation, ref budget);
            case OperationKind.Conditional:
                var nested = (IConditionalOperation)operation;
                return nested.Type is not null &&
                    nested.WhenFalse is not null &&
                    IsStatePureExpression(nested.Condition, ref budget) &&
                    IsStatePureExpression(nested.WhenTrue, ref budget) &&
                    IsStatePureExpression(nested.WhenFalse, ref budget);
            case OperationKind.None:
                foreach (var child in operation.ChildOperations)
                {
                    if (!IsStatePureExpression(child, ref budget))
                        return false;
                }
                return true;
            default:
                return false;
        }
    }

    private static bool IsPureArrayElement(IArrayElementReferenceOperation arrayElement, ref int budget)
    {
        if (!IsStatePureExpression(arrayElement.ArrayReference, ref budget))
            return false;
        foreach (var index in arrayElement.Indices)
        {
            if (!IsStatePureExpression(index, ref budget))
                return false;
        }
        return true;
    }

    private static bool IsPurePropertyReference(IPropertyReferenceOperation property, ref int budget)
    {
        if (property.Instance is not null && !IsStatePureExpression(property.Instance, ref budget))
            return false;
        foreach (var argument in property.Arguments)
        {
            if (!IsStatePureExpression(argument.Value, ref budget))
                return false;
        }
        return true;
    }

    private void WalkSwitch(ISwitchOperation switchOperation, FunctionState state)
    {
        WalkOperation(switchOperation.Value, state);
        var caps = state.Shared.Capabilities;
        var trackScopes = (caps & FunctionCapabilities.AddressOf) != FunctionCapabilities.None;
        var switchOnThreadCoord =
            (caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None &&
            !state.IsThreadGuarded &&
            IsIntraBlockThreadVarying(switchOperation.Value, state);
        var hasDefault = HasDefaultClause(switchOperation);
        FunctionState? merged = hasDefault ? null : state.Clone();

        foreach (var section in switchOperation.Cases)
        {
            var sectionState = state.Clone();
            if (trackScopes)
                sectionState.PushScope();
            sectionState.IsThreadGuarded = state.IsThreadGuarded ||
                (switchOnThreadCoord && HasOnlySingleValueClauses(section));
            foreach (var statement in section.Body)
                WalkOperation(statement, sectionState);
            sectionState.IsThreadGuarded = state.IsThreadGuarded;
            if (trackScopes)
                sectionState.PopScope();

            if (section.Body.Length > 0 && AlwaysExits(section.Body[^1]))
                continue;
            if (merged is null)
                merged = sectionState;
            else
                merged.JoinWith(sectionState);
        }

        if (merged is not null)
            state.Adopt(merged);
    }

    private void WalkForLoop(IForLoopOperation loop, FunctionState state)
    {
        var trackScopes = (state.Shared.Capabilities & FunctionCapabilities.AddressOf) != FunctionCapabilities.None;
        if (trackScopes)
            state.PushScope();
        foreach (var before in loop.Before)
            WalkOperation(before, state);
        if (loop.Condition is not null)
            WalkOperation(loop.Condition, state);
        var beforeBody = state.Clone();
        WalkOperation(loop.Body, state);
        foreach (var after in loop.AtLoopBottom)
            WalkOperation(after, state);
        beforeBody.JoinWith(state);
        state.Adopt(beforeBody);
        if (trackScopes)
            state.PopScope();
    }

    private void WalkWhileLoop(IWhileLoopOperation loop, FunctionState state)
    {
        var trackScopes = (state.Shared.Capabilities & FunctionCapabilities.AddressOf) != FunctionCapabilities.None;
        if (trackScopes)
            state.PushScope();
        if (loop.Condition is not null && loop.ConditionIsTop)
        {
            WalkOperation(loop.Condition, state);
            var beforeBody = state.Clone();
            WalkOperation(loop.Body, state);
            beforeBody.JoinWith(state);
            state.Adopt(beforeBody);
        }
        else
        {
            WalkOperation(loop.Body, state);
            if (loop.Condition is not null)
                WalkOperation(loop.Condition, state);
        }
        if (trackScopes)
            state.PopScope();
    }

    private void WalkVariableDeclaration(IVariableDeclarationOperation declaration, FunctionState state)
    {
        var caps = state.Shared.Capabilities;
        var trackScopes = (caps & FunctionCapabilities.AddressOf) != FunctionCapabilities.None;
        var trackUninit = (caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None;
        foreach (var declarator in declaration.Declarators)
        {
            var local = declarator.Symbol;
            if (trackScopes)
                state.DeclareLocal(local);
            var initializer = declarator.Initializer?.Value;
            if (initializer is not null)
            {
                if (local.RefKind == RefKind.None)
                    WalkOperation(initializer, state);
                RegisterLocalBinding(local, initializer, state);
            }
            else if (trackUninit && local.RefKind == RefKind.None && IsSkipLocalsInit(local, state))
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
        var caps = state.Shared.Capabilities;
        var isPointer = local.Type is IPointerTypeSymbol;
        var trackUninit = (caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None;
        if (!isPointer && !trackUninit)
            return;

        var unwrapped = UnwrapExpression(initializer);
        if (state.Shared.TryGetLocalStoragePlan(local) is { } storage)
        {
            RegisterCudaStorage(local, storage, state);
            return;
        }
        if (trackUninit && TryGetFunctionsSharedInfo(unwrapped, out var sharedName, out var sharedLength))
        {
            RegisterFunctionsSharedLocal(local, sharedName, sharedLength, state);
            return;
        }
        if (trackUninit &&
            unwrapped.Kind == OperationKind.Invocation &&
            TryBindDynamicSharedView(local, (IInvocationOperation)unwrapped, state))
        {
            return;
        }
        if ((caps & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None &&
            TryGetStackAllocLength(unwrapped, state.Function, out var stackLength, out var hasInitializers))
        {
            if (isPointer)
                state.SetKnownLength(local, new BoundedStorage(local.Name, stackLength, 0, GetPointeeOrElementSize(local.Type)));
            if (trackUninit && !hasInitializers && IsSkipLocalsInit(local, state))
                state.MarkUninitialized(local, local.Name, isShared: false);
            return;
        }
        if (isPointer)
        {
            var facts = CapturePointerFacts(initializer, state);
            ApplyPointerFacts(local, facts, state);
        }
        else if (unwrapped.Kind == OperationKind.LocalReference)
        {
            RegisterNonPointerAliasBinding(local, ((ILocalReferenceOperation)unwrapped).Local, state);
        }
    }

    private bool TryBindDynamicSharedView(
        ILocalSymbol local,
        IInvocationOperation dynamicView,
        FunctionState state)
    {
        if (!plan.IsCudaDynamicSharedViewMethod(dynamicView.TargetMethod) ||
            dynamicView.Arguments.Length < 1 ||
            ResolveAliasKey(dynamicView.Arguments[0].Value, state) is not { } rawKey)
        {
            return false;
        }
        state.BindAlias(local, rawKey);
        state.AddSharedLocal(local);
        return true;
    }

    private static void RegisterNonPointerAliasBinding(
        ILocalSymbol local,
        ILocalSymbol sourceLocal,
        FunctionState state)
    {
        if (local.RefKind != RefKind.None)
        {
            state.BindAlias(local, state.TryGetAlias(sourceLocal, out var refAlias) ? refAlias : sourceLocal);
            if (state.IsSharedScalarLocal(sourceLocal))
                state.AddSharedScalarLocal(local);
        }
        else if (state.TryGetAlias(sourceLocal, out var sourceAlias))
        {
            state.BindAlias(local, sourceAlias);
            if (state.IsSharedLocal(sourceLocal))
                state.AddSharedLocal(local);
            if (state.IsSharedViewLocal(sourceLocal))
                state.AddSharedViewLocal(local);
            if (state.IsSharedScalarLocal(sourceLocal))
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
        var caps = state.Shared.Capabilities;
        var unwrapped = UnwrapExpression(source);
        var bounded = (caps & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None
            ? ResolveBoundedStorage(source, state)
            : null;
        object? alias = null;
        var isShared = false;
        if ((caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
        {
            alias = ResolveAliasKey(unwrapped, state);
            isShared = alias is not null && IsSharedSource(unwrapped, state);
        }
        var isGlobal = (caps & (FunctionCapabilities.KernelRace | FunctionCapabilities.AddressOf)) != FunctionCapabilities.None &&
            IsGlobalPointerSource(unwrapped, state);
        var alignment = (caps & FunctionCapabilities.PointerCast) != FunctionCapabilities.None
            ? ResolvePointerAlignment(source, state)
            : null;
        HashSet<ILocalSymbol>? targets = null;
        ILocalSymbol? dangling = null;
        if ((caps & FunctionCapabilities.AddressOf) != FunctionCapabilities.None)
        {
            targets = CollectLocalTargets(unwrapped, state);
            dangling = targets is not null ? state.FindFirstDeadTarget(targets) : null;
        }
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
        if ((state.Shared.Capabilities & FunctionCapabilities.AddressOf) != FunctionCapabilities.None &&
            state.Function.Symbol.ReturnType is IPointerTypeSymbol)
        {
            ReportLocalTargetsAsDangling(value, value.Syntax.GetLocation(), state);
        }
    }

    private void WalkAssignment(ISimpleAssignmentOperation assignment, FunctionState state)
    {
        WalkOperation(assignment.Value, state);
        var target = assignment.Target;
        var caps = state.Shared.Capabilities;
        CheckTargetBeforeWrite(target, state);
        if ((caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None)
            CheckRaceOnWrite(target, state);

        var unwrappedTarget = UnwrapExpression(target);
        if (unwrappedTarget.Kind == OperationKind.LocalReference)
        {
            var local = ((ILocalReferenceOperation)unwrappedTarget).Local;
            if (local.Type is IPointerTypeSymbol)
            {
                var facts = CapturePointerFacts(assignment.Value, state);
                state.ClearPointerFacts(local);
                ApplyPointerFacts(local, facts, state);
                return;
            }
            if ((caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
                state.MarkInitialized(local);
            return;
        }

        if ((caps & FunctionCapabilities.AddressOf) != FunctionCapabilities.None && IsCallerMemoryWrite(target, state))
            ReportLocalTargetsAsDangling(assignment.Value, assignment.Syntax.GetLocation(), state);

        if ((caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
            MarkTargetWritten(target, state);
    }

    private void WalkCompoundAssignment(ICompoundAssignmentOperation compound, FunctionState state)
    {
        WalkOperation(compound.Value, state);
        var unwrappedTarget = UnwrapExpression(compound.Target);
        if (unwrappedTarget.Kind == OperationKind.LocalReference &&
            ((ILocalReferenceOperation)unwrappedTarget).Local is { Type: IPointerTypeSymbol ptr } ptrLocal)
        {
            AdvancePointerHandle(ptrLocal, ptr, compound.OperatorKind == BinaryOperatorKind.Subtract, compound.Value, state);
            return;
        }
        var caps = state.Shared.Capabilities;
        CheckExpressionWarnings(compound.Target, state, isWrite: true);
        if (state.HasUninitializedKeys)
            CheckUninitializedRead(compound.Target, state);
        if ((caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None)
            CheckRaceOnWrite(compound.Target, state);
        if ((caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
            MarkTargetWritten(compound.Target, state);
    }

    private void WalkIncrement(IIncrementOrDecrementOperation increment, FunctionState state)
    {
        var unwrappedTarget = UnwrapExpression(increment.Target);
        if (unwrappedTarget.Kind == OperationKind.LocalReference &&
            ((ILocalReferenceOperation)unwrappedTarget).Local is { Type: IPointerTypeSymbol ptr } ptrLocal)
        {
            var delta = increment.Kind == OperationKind.Increment ? 1L : -1L;
            ApplyPointerStep(ptrLocal, ptr, delta, state);
            return;
        }
        var caps = state.Shared.Capabilities;
        CheckExpressionWarnings(increment.Target, state, isWrite: true);
        if (state.HasUninitializedKeys)
            CheckUninitializedRead(increment.Target, state);
        if ((caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None)
            CheckRaceOnWrite(increment.Target, state);
        if ((caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
            MarkTargetWritten(increment.Target, state);
    }

    private void AdvancePointerHandle(
        ILocalSymbol local,
        IPointerTypeSymbol pointerType,
        bool subtract,
        IOperation amount,
        FunctionState state)
    {
        if ((state.Shared.Capabilities & (FunctionCapabilities.BoundedStorage | FunctionCapabilities.PointerCast)) == FunctionCapabilities.None)
            return;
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
        if ((state.Shared.Capabilities & (FunctionCapabilities.BoundedStorage | FunctionCapabilities.PointerCast)) == FunctionCapabilities.None)
            return;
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
        CudaCallPlan? functionCall = CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var resolvedCall)
            ? resolvedCall
            : null;
        if (functionCall is not null)
        {
            if (string.Equals(functionCall.Name, "__syncthreads", StringComparison.Ordinal))
            {
                state.PromotePendingBarrierInits();
                return;
            }
            if ((state.Shared.Capabilities & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None &&
                TryGetFunctionsSharedInfoFromPlan(invocation, functionCall, out var sharedName, out var sharedLength))
            {
                var key = SharedKey(sharedName);
                if (sharedLength == 0 && !state.IsKeyInitialized(key))
                    state.MarkUninitializedKey(key, sharedName, isShared: true);
                return;
            }
        }
        if (IsSpanClearingOrFillingCall(invocation, out var destination))
        {
            WalkSpanTransferCall(invocation, destination, state);
            return;
        }
        if (invocation.Instance is not null)
            WalkOperation(invocation.Instance, state);

        WalkInvocationArguments(invocation, functionCall, state);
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
        if ((state.Shared.Capabilities & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None)
            MarkTargetWritten(destination, state);
    }

    private void WalkInvocationArguments(
        IInvocationOperation invocation,
        CudaCallPlan? functionCall,
        FunctionState state)
    {
        var method = invocation.TargetMethod;
        var caps = state.Shared.Capabilities;
        var isAtomic = CudaFunctionsMetadata.IsAtomicRefType(method.ContainingType) ||
            (functionCall is not null &&
             (functionCall.Kind == CudaCallKind.FunctionsAtomicRefMethod ||
              CudaFunctionsMetadata.IsAtomicTargetCall(functionCall.Name)));
        var isDynamicSharedView = plan.IsCudaDynamicSharedViewMethod(method);
        var isVolatileStore = (functionCall is not null && functionCall.Kind == CudaCallKind.FunctionsVolatileStore) ||
            plan.IsCudaVolatileStoreMethod(method);

        if (isVolatileStore &&
            (caps & FunctionCapabilities.KernelRace) != FunctionCapabilities.None &&
            invocation.Arguments.Length >= 1)
        {
            var storeTarget = invocation.Arguments[0].Value;
            if (storeTarget.Type is IPointerTypeSymbol)
                CheckRaceOnRawPointerWrite(storeTarget, state);
            else
                CheckRaceOnWrite(storeTarget, state);
        }

        var trackUninit = (caps & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None;
        if (isAtomic && trackUninit && invocation.Instance is not null)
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
                if (trackUninit)
                    MarkTargetWritten(value, state);
                WalkChildren(value, state);
            }
            else
            {
                WalkOperation(value, state);
            }
        }
    }

    private void CheckTargetBeforeWrite(IOperation target, FunctionState state)
    {
        if (target.Kind == OperationKind.LocalReference &&
            ((ILocalReferenceOperation)target).Local.Type is not IPointerTypeSymbol)
        {
            return;
        }
        var unwrapped = UnwrapExpression(target);
        if (unwrapped.Kind == OperationKind.LocalReference &&
            ((ILocalReferenceOperation)unwrapped).Local.Type is not IPointerTypeSymbol)
        {
            return;
        }

        var caps = state.Shared.Capabilities;
        if ((caps & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None)
            CheckOutOfBounds(target, state, isWrite: true);
        var hasDangling = state.HasDanglingLocals;
        if (hasDangling)
            CheckDanglingUse(target, state);

        switch (target.Kind)
        {
            case OperationKind.ArrayElementReference:
                var arrayElement = (IArrayElementReferenceOperation)target;
                if (hasDangling)
                    CheckDanglingUse(arrayElement.ArrayReference, state);
                foreach (var index in arrayElement.Indices)
                    WalkOperation(index, state);
                return;
            case OperationKind.ImplicitIndexerReference:
                var indexer = (IImplicitIndexerReferenceOperation)target;
                if (hasDangling && indexer.Instance is not null)
                    CheckDanglingUse(indexer.Instance, state);
                WalkOperation(indexer.Argument, state);
                return;
            case OperationKind.PropertyReference:
                CheckPropertyTargetBeforeWrite((IPropertyReferenceOperation)target, state, hasDangling);
                return;
            case OperationKind.FieldReference:
                if (((IFieldReferenceOperation)target).Instance is { } instance)
                    WalkOperation(instance, state);
                return;
            default:
                CheckPointerTargetBeforeWrite(target, state, hasDangling);
                return;
        }
    }

    private void CheckPropertyTargetBeforeWrite(
        IPropertyReferenceOperation property,
        FunctionState state,
        bool hasDangling)
    {
        if (property.Property.IsIndexer)
        {
            if (hasDangling && property.Instance is not null)
                CheckDanglingUse(property.Instance, state);
        }
        else if (property.Instance is not null)
        {
            WalkOperation(property.Instance, state);
        }
        foreach (var argument in property.Arguments)
            WalkOperation(argument.Value, state);
    }

    private void CheckPointerTargetBeforeWrite(IOperation target, FunctionState state, bool hasDangling)
    {
        if (CudaStorageAnalysis.IsPointerElement(target))
        {
            if (hasDangling && TryGetPointerElementBase(target, state, out var elementBase))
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
        else if (hasDangling && CudaStorageAnalysis.IsPointerIndirection(target))
        {
            foreach (var child in target.ChildOperations)
                CheckDanglingUse(child, state);
        }
    }

    private void CheckExpressionWarnings(IOperation operation, FunctionState state, bool isWrite)
    {
        var caps = state.Shared.Capabilities;
        if ((caps & FunctionCapabilities.BoundedStorage) != FunctionCapabilities.None)
            CheckOutOfBounds(operation, state, isWrite);
        if (state.HasDanglingLocals)
            CheckDanglingUse(operation, state);
        if ((caps & FunctionCapabilities.PointerCast) != FunctionCapabilities.None && operation.Kind == OperationKind.Conversion)
            CheckMisalignedCast(operation, state);
        if (!isWrite && state.HasUninitializedKeys)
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

        switch (operation.Kind)
        {
            case OperationKind.None:
                return TryExtractNonePointerIndexAccess(operation, state, out bounded, out index);
            case OperationKind.ArrayElementReference:
                if (operation is IArrayElementReferenceOperation { Indices.Length: 1 } arrayElement &&
                    TryGetConstantInt(arrayElement.Indices[0], out index) &&
                    ResolveBoundedStorage(arrayElement.ArrayReference, state) is { } arrBound)
                {
                    bounded = arrBound;
                    return true;
                }
                return false;
            case OperationKind.ImplicitIndexerReference:
                var indexer = (IImplicitIndexerReferenceOperation)operation;
                if (indexer.Instance is not null &&
                    TryGetConstantInt(indexer.Argument, out index) &&
                    ResolveBoundedStorage(indexer.Instance, state) is { } idxBound)
                {
                    bounded = idxBound;
                    return true;
                }
                return false;
            case OperationKind.PropertyReference:
                if (operation is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase, Arguments.Length: 1 } propIndexer &&
                    TryGetConstantInt(propIndexer.Arguments[0].Value, out index) &&
                    ResolveBoundedStorage(propBase, state) is { } spanBound)
                {
                    bounded = spanBound;
                    return true;
                }
                return false;
            default:
                if (CudaStorageAnalysis.IsPointerIndirection(operation) &&
                    GetFirstChild(operation) is { } fallbackAddr &&
                    ResolveBoundedStorage(fallbackAddr, state) is { } fallbackBound)
                {
                    bounded = fallbackBound;
                    index = 0;
                    return true;
                }
                return false;
        }
    }

    private bool TryExtractNonePointerIndexAccess(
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
        switch (unwrapped.Kind)
        {
            case OperationKind.LocalReference:
                CheckUninitializedLocalRead(operation, (ILocalReferenceOperation)unwrapped, state);
                return;
            case OperationKind.ArrayElementReference:
            case OperationKind.ImplicitIndexerReference:
                CheckUninitializedIndexedRead(operation, unwrapped, state);
                return;
            case OperationKind.PropertyReference:
                if (((IPropertyReferenceOperation)unwrapped).Property.IsIndexer)
                    CheckUninitializedIndexedRead(operation, unwrapped, state);
                return;
            case OperationKind.Invocation:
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
                return;
            default:
                if (CudaStorageAnalysis.IsPointerElement(unwrapped) ||
                    CudaStorageAnalysis.IsPointerIndirection(unwrapped))
                {
                    CheckUninitializedIndexedRead(operation, unwrapped, state);
                }
                return;
        }
    }

    private void CheckUninitializedLocalRead(
        IOperation operation,
        ILocalReferenceOperation localRef,
        FunctionState state)
    {
        if (localRef.Local.Type is IPointerTypeSymbol &&
            (IsPointerBaseOfIndexOrIndirection(localRef) || localRef.Parent is IVariableInitializerOperation))
        {
            return;
        }
        if (IsViewOrSpanType(localRef.Local.Type) &&
            localRef.Parent is IPropertyReferenceOperation { Property.IsIndexer: true } or IImplicitIndexerReferenceOperation or IVariableInitializerOperation)
        {
            return;
        }
        if (state.TryGetUninitialized(localRef.Local, out var name, out var isShared) &&
            state.Shared.TryAddReportedUninitialized(ResolveAliasKey(localRef, state) ?? localRef.Local))
        {
            ReportUninitialized(operation.Syntax.GetLocation(), name, isShared, state);
        }
    }

    private void CheckUninitializedIndexedRead(IOperation operation, IOperation unwrapped, FunctionState state)
    {
        var baseKey = ResolveAliasKey(unwrapped, state);
        if (baseKey is not null &&
            !state.IsKeyInitialized(baseKey) &&
            state.TryGetUninitializedKey(baseKey, out var baseInfo) &&
            state.Shared.TryAddReportedUninitialized(baseKey))
        {
            ReportUninitialized(operation.Syntax.GetLocation(), baseInfo.Name, baseInfo.IsShared, state);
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

    private static Diagnostic CreateExcessiveLocalStorageDiagnostic(
        CudaFunctionPlan function,
        long totalBytes,
        long totalElements)
    {
        var exceeded = (totalBytes > SafeLocalStorageBytes, totalElements > SafeLocalStorageElements) switch
        {
            (true, true) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte and {SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limits",
            (true, false) => $"{SafeLocalStorageBytes.ToString(CultureInfo.InvariantCulture)}-byte safe limit",
            _ => $"{SafeLocalStorageElements.ToString(CultureInfo.InvariantCulture)}-element safe limit"
        };
        return Diagnostic.Create(
            CudaDiagnostics.ExcessiveLocalStorage,
            function.Syntax.Identifier.GetLocation(),
            function.Symbol.Name,
            totalBytes.ToString(CultureInfo.InvariantCulture),
            totalElements.ToString(CultureInfo.InvariantCulture),
            exceeded);
    }

    private struct FactCollectionState
    {
        public CudaFunctionPlan Function;
        public FunctionCapabilities Capabilities;
        public Dictionary<ILocalSymbol, CudaStoragePlan>? LocalStoragePlans;
        public HashSet<SyntaxNode>? SeenStackAllocs;
        public HashSet<ILocalSymbol>? SeenLocals;
        public bool? FunctionSkipLocalsInit;
        public long TotalBytes;
        public long TotalElements;
        public bool HasCandidatePointerCast;
        public bool HasPointerOffset;
        public bool HasPointerLocalReassignment;
    }

    private FactCollectionState CollectFunctionFacts(
        CudaFunctionPlan function,
        IOperation root,
        out List<ThreadVaryingCandidate>? candidates)
    {
        candidates = null;
        var collectThreadVarying = function.Kind == CudaFunctionKind.Global;
        var facts = new FactCollectionState
        {
            Function = function,
            Capabilities = collectThreadVarying ? FunctionCapabilities.KernelRace : FunctionCapabilities.None
        };
        var syntax = function.Syntax;
        var model = function.Model;
        if (!collectThreadVarying)
        {
            foreach (var node in syntax.GetBodyOperations(model))
                CollectOuterFunctionFact(node, ref facts);
        }
        else if (!syntax.GetFeatures(model).HasClosureOrDelegate)
        {
            foreach (var node in syntax.GetBodyOperations(model))
                CollectGlobalFunctionFact(node, ref facts, ref candidates);
        }
        else
        {
            CollectFunctionFactsWithClosures(root, ref facts, ref candidates);
        }

        if (facts.HasCandidatePointerCast && facts.HasPointerOffset)
            facts.Capabilities |= FunctionCapabilities.PointerCast;
        return facts;
    }

    private void CollectFunctionFactsWithClosures(
        IOperation root,
        ref FactCollectionState facts,
        ref List<ThreadVaryingCandidate>? candidates)
    {
        var stack = new Stack<(IOperation Node, bool InsideNested)>(InitialWalkStackCapacity);
        stack.Push((root, false));
        while (stack.Count > 0)
        {
            var (node, insideNested) = stack.Pop();
            if (IsLeafOperationKind(node.Kind))
                continue;
            var nextNested = insideNested || node.Kind is OperationKind.LocalFunction or OperationKind.AnonymousFunction;
            if (!nextNested)
                CollectGlobalFunctionFact(node, ref facts, ref candidates);
            else
                RecordThreadVaryingCandidate(node, ref candidates);
            foreach (var child in node.ChildOperations)
                stack.Push((child, nextNested));
        }
    }

    private void CollectGlobalFunctionFact(
        IOperation node,
        ref FactCollectionState facts,
        ref List<ThreadVaryingCandidate>? candidates)
    {
        switch (node.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.LocalReference:
            case OperationKind.ParameterReference:
            case OperationKind.FieldReference:
            case OperationKind.ExpressionStatement:
            case OperationKind.Block:
            case OperationKind.Argument:
            case OperationKind.Conditional:
            case OperationKind.Loop:
            case OperationKind.Return:
            case OperationKind.Unary:
            case OperationKind.Branch:
                return;
            case OperationKind.VariableDeclarator:
                var declarator = (IVariableDeclaratorOperation)node;
                RecordDeclaratorThreadVaryingCandidate(declarator, ref candidates);
                AccumulateDeclaratorFacts(declarator, ref facts);
                return;
            case OperationKind.SimpleAssignment:
                RecordSimpleAssignmentFacts((ISimpleAssignmentOperation)node, ref facts, ref candidates);
                return;
            case OperationKind.CompoundAssignment:
                var compound = (ICompoundAssignmentOperation)node;
                RecordAssignmentThreadVaryingCandidate(compound, ref candidates);
                if (!facts.HasPointerOffset && compound.Type is IPointerTypeSymbol)
                    facts.HasPointerOffset = true;
                return;
            case OperationKind.CoalesceAssignment:
            case OperationKind.DeconstructionAssignment:
                RecordAssignmentThreadVaryingCandidate((IAssignmentOperation)node, ref candidates);
                return;
            default:
                CollectOuterFunctionFact(node, ref facts);
                return;
        }
    }

    private static void RecordSimpleAssignmentFacts(
        ISimpleAssignmentOperation assignment,
        ref FactCollectionState facts,
        ref List<ThreadVaryingCandidate>? candidates)
    {
        if (UnwrapExpression(assignment.Target) is not ILocalReferenceOperation target)
            return;
        if (!facts.HasPointerLocalReassignment && target.Local.Type is IPointerTypeSymbol)
            facts.HasPointerLocalReassignment = true;
        if (!IsTrivialNonVaryingValue(assignment.Value))
        {
            candidates ??= new List<ThreadVaryingCandidate>(16);
            candidates.Add(new ThreadVaryingCandidate(target.Local, assignment.Value));
        }
    }

    private void CollectOuterFunctionFact(IOperation node, ref FactCollectionState facts)
    {
        switch (node.Kind)
        {
            case OperationKind.VariableDeclarationGroup:
                if (node.Syntax is LocalDeclarationStatementSyntax decl &&
                    plan.TryGetStorageDeclaration(decl, out var storage))
                {
                    RegisterStoragePlanGroup((IVariableDeclarationGroupOperation)node, storage, ref facts);
                }
                break;
            case OperationKind.VariableDeclarator:
                AccumulateDeclaratorFacts((IVariableDeclaratorOperation)node, ref facts);
                break;
            case OperationKind.None:
                if (node.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax)
                {
                    facts.Capabilities |= FunctionCapabilities.BoundedStorage;
                    AccumulateStackAllocStorage(node, ref facts);
                }
                break;
            case OperationKind.Conversion:
                CollectConversionFacts((IConversionOperation)node, ref facts);
                break;
            case OperationKind.Parenthesized:
                if (node.Type is IPointerTypeSymbol || IsViewOrSpanType(node.Type))
                    AccumulateStackAllocStorage(node, ref facts);
                break;
            case OperationKind.AddressOf:
                CollectAddressOfFacts((IAddressOfOperation)node, ref facts);
                break;
            case OperationKind.Invocation:
                CollectInvocationFacts((IInvocationOperation)node, ref facts.Capabilities);
                break;
            case OperationKind.Binary:
                if (!facts.HasPointerOffset)
                    CollectBinaryPointerOffsetFact((IBinaryOperation)node, ref facts);
                break;
            case OperationKind.CompoundAssignment:
            case OperationKind.Increment:
            case OperationKind.Decrement:
                if (!facts.HasPointerOffset && node.Type is IPointerTypeSymbol)
                    facts.HasPointerOffset = true;
                break;
        }
    }

    private static void CollectAddressOfFacts(IAddressOfOperation address, ref FactCollectionState facts)
    {
        if (!facts.HasPointerOffset && CudaStorageAnalysis.IsPointerElement(address.Reference))
            facts.HasPointerOffset = true;
        if ((facts.Capabilities & FunctionCapabilities.AddressOf) == FunctionCapabilities.None &&
            CanAddressOfEscapeOrBind(address))
        {
            facts.Capabilities |= FunctionCapabilities.AddressOf;
        }
    }

    private static void CollectBinaryPointerOffsetFact(IBinaryOperation binary, ref FactCollectionState facts)
    {
        if (binary.OperatorKind is not (BinaryOperatorKind.Add or BinaryOperatorKind.Subtract))
            return;
        if (binary.Type is IPointerTypeSymbol)
        {
            if ((TryGetConstantInt(binary.RightOperand, out var rightOffset) && rightOffset != 0) ||
                (binary.OperatorKind == BinaryOperatorKind.Add &&
                 TryGetConstantInt(binary.LeftOperand, out var leftOffset) &&
                 leftOffset != 0))
            {
                facts.HasPointerOffset = true;
            }
            return;
        }
        if (binary.Type?.SpecialType is not (
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or
            SpecialType.System_IntPtr or SpecialType.System_UIntPtr))
        {
            return;
        }
        if ((TryGetConstantInt(binary.RightOperand, out var intRightOffset) &&
             intRightOffset != 0 &&
             CanHavePointerAlignment(binary.LeftOperand)) ||
            (binary.OperatorKind == BinaryOperatorKind.Add &&
             TryGetConstantInt(binary.LeftOperand, out var intLeftOffset) &&
             intLeftOffset != 0 &&
             CanHavePointerAlignment(binary.RightOperand)))
        {
            facts.HasPointerOffset = true;
        }
    }

    private void CollectConversionFacts(IConversionOperation conversion, ref FactCollectionState facts)
    {
        if (conversion.Type is IPointerTypeSymbol targetPtr)
        {
            if (!facts.HasCandidatePointerCast &&
                !conversion.IsImplicit &&
                CanHaveNonZeroPointerAlignmentOffset(conversion.Operand) &&
                TryGetTypeLayout(targetPtr.PointedAtType, out _, out var targetAlign) &&
                targetAlign > 1)
            {
                facts.HasCandidatePointerCast = true;
            }
            AccumulateStackAllocStorage(conversion, ref facts);
        }
        else if (IsViewOrSpanType(conversion.Type))
        {
            AccumulateStackAllocStorage(conversion, ref facts);
        }
    }

    private static bool CanHaveNonZeroPointerAlignmentOffset(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.Parenthesized:
                return CanHaveNonZeroPointerAlignmentOffset(((IParenthesizedOperation)operation).Operand);
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                return (conversion.Type is IPointerTypeSymbol || conversion.Operand.Type is IPointerTypeSymbol) &&
                    CanHaveNonZeroPointerAlignmentOffset(conversion.Operand);
            case OperationKind.LocalReference:
                return ((ILocalReferenceOperation)operation).Local.Type is IPointerTypeSymbol;
            case OperationKind.AddressOf:
                return CudaStorageAnalysis.IsPointerElement(((IAddressOfOperation)operation).Reference);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                if (binary.OperatorKind is not (BinaryOperatorKind.Add or BinaryOperatorKind.Subtract))
                    return false;
                return (CanHavePointerAlignment(binary.LeftOperand) && TryGetConstantInt(binary.RightOperand, out _)) ||
                    (binary.OperatorKind == BinaryOperatorKind.Add &&
                     CanHavePointerAlignment(binary.RightOperand) &&
                     TryGetConstantInt(binary.LeftOperand, out _));
            default:
                return false;
        }
    }

    private static bool CanHavePointerAlignment(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.Parenthesized:
                return CanHavePointerAlignment(((IParenthesizedOperation)operation).Operand);
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                return (conversion.Type is IPointerTypeSymbol || conversion.Operand.Type is IPointerTypeSymbol) &&
                    CanHavePointerAlignment(conversion.Operand);
            case OperationKind.LocalReference:
                return ((ILocalReferenceOperation)operation).Local.Type is IPointerTypeSymbol;
            case OperationKind.ParameterReference:
                return ((IParameterReferenceOperation)operation).Parameter.Type is IPointerTypeSymbol;
            case OperationKind.AddressOf:
                return CudaStorageAnalysis.IsPointerElement(((IAddressOfOperation)operation).Reference);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                if (binary.OperatorKind is not (BinaryOperatorKind.Add or BinaryOperatorKind.Subtract))
                    return false;
                return (CanHavePointerAlignment(binary.LeftOperand) && TryGetConstantInt(binary.RightOperand, out _)) ||
                    (binary.OperatorKind == BinaryOperatorKind.Add &&
                     CanHavePointerAlignment(binary.RightOperand) &&
                     TryGetConstantInt(binary.LeftOperand, out _));
            default:
                return false;
        }
    }

    private static void CollectInvocationFacts(IInvocationOperation invocation, ref FunctionCapabilities capabilities)
    {
        if ((capabilities & (FunctionCapabilities.Uninitialized | FunctionCapabilities.BoundedStorage)) ==
            (FunctionCapabilities.Uninitialized | FunctionCapabilities.BoundedStorage))
        {
            return;
        }
        if (!CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall))
            return;
        if (functionCall.Kind is CudaCallKind.FunctionsShared or CudaCallKind.FunctionsSharedDynamic)
            capabilities |= FunctionCapabilities.Uninitialized;
        else if (functionCall.Kind == CudaCallKind.FunctionsSharedArray)
            capabilities |= FunctionCapabilities.Uninitialized | FunctionCapabilities.BoundedStorage;
    }

    private static void RegisterStoragePlanGroup(
        IVariableDeclarationGroupOperation group,
        CudaStoragePlan storage,
        ref FactCollectionState facts)
    {
        facts.LocalStoragePlans ??= new Dictionary<ILocalSymbol, CudaStoragePlan>(SymbolEqualityComparer.Default);
        facts.Capabilities |= FunctionCapabilities.Uninitialized;
        if (storage.Kind == CudaStorageKind.SharedArray && storage.Length > 0)
            facts.Capabilities |= FunctionCapabilities.BoundedStorage;
        foreach (var declaration in group.Declarations)
        {
            foreach (var declarator in declaration.Declarators)
                facts.LocalStoragePlans[declarator.Symbol] = storage;
        }
    }

    private void AccumulateDeclaratorFacts(IVariableDeclaratorOperation declarator, ref FactCollectionState facts)
    {
        var local = declarator.Symbol;
        if (local.RefKind != RefKind.None)
            return;

        var localType = local.Type;
        var hasInit = declarator.Initializer?.Value is not null;
        if ((facts.Capabilities & FunctionCapabilities.Uninitialized) == FunctionCapabilities.None &&
            (!hasInit ||
             ((localType is IPointerTypeSymbol || IsViewOrSpanType(localType)) &&
              IsStackAllocInitializer(declarator))))
        {
            if (IsSkipLocalsInitForFunction(local, facts.Function, ref facts.FunctionSkipLocalsInit))
                facts.Capabilities |= FunctionCapabilities.Uninitialized;
        }

        if (!localType.IsValueType || IsSmallScalarSpecialType(localType.SpecialType))
            return;
        if (facts.LocalStoragePlans is not null && facts.LocalStoragePlans.ContainsKey(local))
            return;
        if (IsStackAllocInitializer(declarator))
            return;
        if (TryGetTypeLayout(localType, out var size, out _) && size > ScalarRegisterSizeLimit)
        {
            facts.SeenLocals ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
            if (facts.SeenLocals.Add(local))
            {
                facts.TotalBytes += size;
                facts.TotalElements += 1;
            }
        }
    }

    private static bool IsSkipLocalsInitForFunction(
        ILocalSymbol local,
        CudaFunctionPlan function,
        ref bool? functionSkipLocalsInit)
    {
        if (!SymbolEqualityComparer.Default.Equals(local.ContainingSymbol, function.Symbol))
            return CudaEmissionPlan.IsSkipLocalsInit(local);
        if (functionSkipLocalsInit is { } cached)
            return cached;
        var result = CudaEmissionPlan.IsSkipLocalsInit(local);
        functionSkipLocalsInit = result;
        return result;
    }

    private void AccumulateStackAllocStorage(IOperation node, ref FactCollectionState facts)
    {
        if (!TryGetStackAllocLength(node, facts.Function, out var length, out _))
            return;
        facts.Capabilities |= FunctionCapabilities.BoundedStorage;
        if (node.Type is { } allocType &&
            TryGetElementType(allocType, out var elemType) &&
            TryGetTypeLayout(elemType, out var elemSize, out _))
        {
            facts.SeenStackAllocs ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
            if (facts.SeenStackAllocs.Add(node.Syntax))
            {
                facts.TotalElements += length;
                facts.TotalBytes += (long)length * elemSize;
            }
        }
    }

    private static bool CanAddressOfEscapeOrBind(IAddressOfOperation address)
    {
        if (GetRootLocalOfAddress(address.Reference) is null)
            return false;
        for (var parent = address.Parent; parent is not null; parent = parent.Parent)
        {
            switch (parent.Kind)
            {
                case OperationKind.Parenthesized:
                case OperationKind.Conversion:
                case OperationKind.Conditional:
                    continue;
                case OperationKind.Binary:
                    if (((IBinaryOperation)parent).OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
                        continue;
                    return false;
                case OperationKind.VariableInitializer:
                case OperationKind.SimpleAssignment:
                case OperationKind.Return:
                    return true;
                default:
                    return false;
            }
        }
        return true;
    }

    private static bool IsSmallScalarSpecialType(SpecialType specialType) => specialType switch
    {
        SpecialType.System_Boolean or
        SpecialType.System_SByte or
        SpecialType.System_Byte or
        SpecialType.System_Int16 or
        SpecialType.System_UInt16 or
        SpecialType.System_Char or
        SpecialType.System_Int32 or
        SpecialType.System_UInt32 or
        SpecialType.System_Single or
        SpecialType.System_Int64 or
        SpecialType.System_UInt64 or
        SpecialType.System_Double => true,
        _ => false
    };

    private static bool IsLeafOperationKind(OperationKind kind) => kind switch
    {
        OperationKind.Literal or
        OperationKind.LocalReference or
        OperationKind.ParameterReference or
        OperationKind.InstanceReference or
        OperationKind.DefaultValue or
        OperationKind.SizeOf or
        OperationKind.TypeOf or
        OperationKind.NameOf or
        OperationKind.Discard or
        OperationKind.Empty or
        OperationKind.Branch => true,
        _ => false
    };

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
        if (unwrapped.Kind == OperationKind.Invocation)
        {
            var invocation = (IInvocationOperation)unwrapped;
            if (CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall))
                return TryGetFunctionsSharedInfoFromPlan(invocation, functionCall, out name, out length);
        }
        name = string.Empty;
        length = 0;
        return false;
    }

    private static bool TryGetFunctionsSharedInfoFromPlan(
        IInvocationOperation invocation,
        CudaCallPlan functionCall,
        out string name,
        out int length)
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
        switch (operation.Kind)
        {
            case OperationKind.Parenthesized:
                return ResolveBoundedStorage(((IParenthesizedOperation)operation).Operand, state);
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                return conversion.Type is IPointerTypeSymbol targetPtr
                    ? RescaleBoundedStorage(ResolveBoundedStorage(conversion.Operand, state), targetPtr.PointedAtType)
                    : null;
            case OperationKind.LocalReference:
                return state.TryGetKnownLength(((ILocalReferenceOperation)operation).Local, out var localBound)
                    ? localBound
                    : null;
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)operation;
                return TryGetFunctionsSharedInfo(invocation, out var name, out var length) && length > 0
                    ? new BoundedStorage(name, length, 0, GetPointeeOrElementSize(invocation.Type!))
                    : null;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                if (binary.OperatorKind is not (BinaryOperatorKind.Add or BinaryOperatorKind.Subtract))
                    return null;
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
        switch (unwrapped.Kind)
        {
            case OperationKind.LocalReference:
                var local = ((ILocalReferenceOperation)unwrapped).Local;
                return state.TryGetAlias(local, out var alias) ? alias : local;
            case OperationKind.Invocation:
                return TryGetFunctionsSharedInfo(unwrapped, out var name, out _) ? SharedKey(name) : null;
            case OperationKind.AddressOf:
                return ResolveAliasKey(((IAddressOfOperation)unwrapped).Reference, state);
            case OperationKind.FieldReference:
                return ((IFieldReferenceOperation)unwrapped).Instance is { } fieldInstance
                    ? ResolveAliasKey(fieldInstance, state)
                    : null;
            case OperationKind.ArrayElementReference:
                return ResolveAliasKey(((IArrayElementReferenceOperation)unwrapped).ArrayReference, state);
            case OperationKind.ImplicitIndexerReference:
                return ((IImplicitIndexerReferenceOperation)unwrapped).Instance is { } indexerInstance
                    ? ResolveAliasKey(indexerInstance, state)
                    : null;
            case OperationKind.PropertyReference:
                return unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase }
                    ? ResolveAliasKey(propBase, state)
                    : null;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)unwrapped;
                return binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract
                    ? ResolveAliasKey(binary.LeftOperand, state) ?? ResolveAliasKey(binary.RightOperand, state)
                    : null;
            default:
                if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
                    TryGetPointerElementBase(unwrapped, state, out var baseOp))
                {
                    return ResolveAliasKey(baseOp, state);
                }
                if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } operandOp)
                {
                    return ResolveAliasKey(operandOp, state);
                }
                return null;
        }
    }

    private void MarkTargetWritten(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped.Kind == OperationKind.LocalReference)
            state.MarkInitialized(((ILocalReferenceOperation)unwrapped).Local);
        if (ResolveAliasKey(unwrapped, state) is { } key)
            state.AddInitializedKey(key);
    }

    private static bool IsSpanClearingOrFillingCall(IInvocationOperation invocation, out IOperation destination)
    {
        destination = null!;
        if (invocation.Instance is null)
            return false;
        var method = invocation.TargetMethod;
        var methodName = method.Name;
        var isClearOrFill = methodName is "Clear" or "Fill";
        var isCopyTo = !isClearOrFill &&
            string.Equals(methodName, "CopyTo", StringComparison.Ordinal) &&
            invocation.Arguments.Length >= 1;
        if (!isClearOrFill && !isCopyTo)
            return false;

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

        destination = isClearOrFill ? invocation.Instance : invocation.Arguments[0].Value;
        return true;
    }

    private static bool IsPointerBaseOfIndexOrIndirection(IOperation operation)
    {
        for (var parent = operation.Parent; parent is not null; parent = parent.Parent)
        {
            if (parent.Kind is OperationKind.Parenthesized or OperationKind.Conversion)
                continue;
            if (CudaStorageAnalysis.IsPointerElement(parent) ||
                CudaStorageAnalysis.IsPointerIndirection(parent) ||
                parent.Kind is OperationKind.ArrayElementReference or OperationKind.ImplicitIndexerReference ||
                (parent.Kind == OperationKind.Binary &&
                 ((IBinaryOperation)parent).OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or
                     BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals or
                     BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
                     BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual))
            {
                return true;
            }
            break;
        }
        return operation.Syntax.Parent is ElementAccessExpressionSyntax element &&
            ReferenceEquals(element.Expression, operation.Syntax);
    }

    private static HashSet<ILocalSymbol>? CollectLocalTargets(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        if (unwrapped.Kind == OperationKind.LocalReference)
            return state.TryGetPointsTo(((ILocalReferenceOperation)unwrapped).Local, out var existing) ? existing : null;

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
        switch (unwrapped.Kind)
        {
            case OperationKind.AddressOf:
                if (GetRootLocalOfAddress(((IAddressOfOperation)unwrapped).Reference) is { } target)
                {
                    result ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                    result.Add(target);
                }
                break;
            case OperationKind.LocalReference:
                if (state.TryGetPointsTo(((ILocalReferenceOperation)unwrapped).Local, out var existing))
                {
                    result ??= new HashSet<ILocalSymbol>(existing.Count, SymbolEqualityComparer.Default);
                    result.UnionWith(existing);
                }
                break;
            case OperationKind.Conditional:
                var conditional = (IConditionalOperation)unwrapped;
                CollectLocalTargetsInto(conditional.WhenTrue, state, ref result);
                if (conditional.WhenFalse is not null)
                    CollectLocalTargetsInto(conditional.WhenFalse, state, ref result);
                break;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)unwrapped;
                if (binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
                {
                    CollectLocalTargetsInto(binary.LeftOperand, state, ref result);
                    CollectLocalTargetsInto(binary.RightOperand, state, ref result);
                }
                break;
        }
    }

    private static void ReportLocalTargetsAsDangling(IOperation operation, Location location, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped.Kind)
        {
            case OperationKind.AddressOf:
                if (GetRootLocalOfAddress(((IAddressOfOperation)unwrapped).Reference) is { } target)
                    ReportDangling(target, location, state);
                break;
            case OperationKind.LocalReference:
                if (state.TryGetPointsTo(((ILocalReferenceOperation)unwrapped).Local, out var existing))
                {
                    foreach (var pointedTarget in existing)
                        ReportDangling(pointedTarget, location, state);
                }
                break;
            case OperationKind.Conditional:
                var conditional = (IConditionalOperation)unwrapped;
                ReportLocalTargetsAsDangling(conditional.WhenTrue, location, state);
                if (conditional.WhenFalse is not null)
                    ReportLocalTargetsAsDangling(conditional.WhenFalse, location, state);
                break;
            case OperationKind.Binary:
                var binary = (IBinaryOperation)unwrapped;
                if (binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
                {
                    ReportLocalTargetsAsDangling(binary.LeftOperand, location, state);
                    ReportLocalTargetsAsDangling(binary.RightOperand, location, state);
                }
                break;
        }
    }

    private static ILocalSymbol? GetRootLocalOfAddress(IOperation target)
    {
        var current = UnwrapExpression(target);
        while (true)
        {
            switch (current.Kind)
            {
                case OperationKind.LocalReference:
                    return ((ILocalReferenceOperation)current).Local;
                case OperationKind.FieldReference:
                    var field = (IFieldReferenceOperation)current;
                    if (field.Instance is { } instance && !CudaStorageAnalysis.IsPointerMember(field))
                    {
                        current = UnwrapExpression(instance);
                        continue;
                    }
                    return null;
                default:
                    return null;
            }
        }
    }

    private bool IsCallerMemoryWrite(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        switch (unwrapped.Kind)
        {
            case OperationKind.ParameterReference:
                return ((IParameterReferenceOperation)unwrapped).Parameter.RefKind is RefKind.Ref or RefKind.Out;
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)unwrapped;
                return field.Instance is { } instance &&
                    CudaStorageAnalysis.IsPointerMember(field) &&
                    IsGlobalPointerSource(instance, state);
            case OperationKind.None:
                if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
                    TryGetPointerElementBase(unwrapped, state, out var baseOp) &&
                    IsGlobalPointerSource(baseOp, state))
                {
                    return true;
                }
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } operand &&
                    IsGlobalPointerSource(operand, state);
            default:
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } fallbackOperand &&
                    IsGlobalPointerSource(fallbackOperand, state);
        }
    }

    private static IOperation UnwrapExpression(IOperation operation)
    {
        while (true)
        {
            switch (operation.Kind)
            {
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    break;
                case OperationKind.Conversion:
                    operation = ((IConversionOperation)operation).Operand;
                    break;
                default:
                    return operation;
            }
        }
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

    private static bool AlwaysExits(IOperation? operation)
    {
        if (operation is null)
            return false;
        switch (operation.Kind)
        {
            case OperationKind.Return:
            case OperationKind.Throw:
                return true;
            case OperationKind.Block:
                var block = (IBlockOperation)operation;
                return block.Operations.Length > 0 && AlwaysExits(block.Operations[^1]);
            default:
                return false;
        }
    }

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

    private sealed class FunctionSharedContext(
        CudaFunctionPlan function,
        FunctionCapabilities capabilities,
        bool hasPointerLocalReassignment,
        Dictionary<ILocalSymbol, CudaStoragePlan>? localStoragePlans,
        bool? functionSkipLocalsInit,
        List<Diagnostic>? initialDiagnostics)
    {
        private readonly Dictionary<ILocalSymbol, CudaStoragePlan>? localStoragePlans = localStoragePlans;
        private HashSet<ILocalSymbol>? threadVaryingLocals;
        private ILocalSymbol? soleThreadVaryingLocal;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedOob;
        private HashSet<object>? reportedUninitialized;
        private HashSet<(ILocalSymbol, Microsoft.CodeAnalysis.Text.TextSpan)>? reportedDangling;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedRaces;
        private HashSet<Microsoft.CodeAnalysis.Text.TextSpan>? reportedMisaligned;
        private Dictionary<SyntaxNode, IOperation?>? operationCache;
        private Dictionary<ILocalSymbol, bool>? intraBlockVaryingCache;
        private Dictionary<ILocalSymbol, bool>? canonicalSingleThreadIndexCache;
        private HashSet<ILocalSymbol>? mutatedLocals;
        private bool? usesFunctionsSyntax;
        private bool? functionSkipLocalsInit = functionSkipLocalsInit;
        private int nextStateVersion;

        public CudaFunctionPlan Function { get; } = function;
        public FunctionCapabilities Capabilities { get; } = capabilities;
        public bool HasPointerLocalReassignment { get; } = hasPointerLocalReassignment;
        public List<Diagnostic>? Diagnostics { get; private set; } = initialDiagnostics;
        public HashSet<ILocalSymbol>? ThreadVaryingLocals => threadVaryingLocals;
        public ILocalSymbol? SoleThreadVaryingLocal => soleThreadVaryingLocal;

        public int NextStateVersion() => ++nextStateVersion;

        public void AddDiagnostic(Diagnostic diagnostic)
        {
            Diagnostics ??= [];
            Diagnostics.Add(diagnostic);
        }

        public bool IsThreadVaryingLocal(ILocalSymbol local)
        {
            if (soleThreadVaryingLocal is { } sole)
            {
                return ReferenceEquals(local, sole) ||
                    (string.Equals(local.Name, sole.Name, StringComparison.Ordinal) &&
                     SymbolEqualityComparer.Default.Equals(local, sole));
            }
            return threadVaryingLocals is not null && threadVaryingLocals.Contains(local);
        }

        public void SetThreadVaryingLocals(HashSet<ILocalSymbol> locals)
        {
            threadVaryingLocals = locals;
            soleThreadVaryingLocal = null;
            if (locals.Count == 1)
            {
                foreach (var local in locals)
                    soleThreadVaryingLocal = local;
            }
        }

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
        private const int PointerFactMask =
            SharedKnownLengths |
            SharedAlignments |
            SharedAliases |
            SharedPointsTo |
            SharedDanglingLocals |
            SharedSharedLocals |
            SharedSharedScalarLocals |
            SharedSharedViewLocals |
            SharedGlobalLocals;

        private ScopeFrame? currentScope;
        private int sharedMask;
        private int populatedMask;
        private int version;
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
        public bool CanSkipGuardedSubtree =>
            IsThreadGuarded &&
            Shared.Capabilities == FunctionCapabilities.KernelRace &&
            !Shared.HasPointerLocalReassignment;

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
                populatedMask |= SharedInitializedKeys;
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
            populatedMask &= ~SharedPendingBarrierInitKeys;
            version = Shared.NextStateVersion();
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
            if ((populatedMask & PointerFactMask) == 0)
                return;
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
                populatedMask |= slot;
            }
            else if ((sharedMask & slot) != 0)
            {
                field = new Dictionary<TKey, TValue>(field, comparer);
                sharedMask &= ~slot;
            }
            version = Shared.NextStateVersion();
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
                populatedMask |= slot;
            }
            else if ((sharedMask & slot) != 0)
            {
                field = new HashSet<T>(field, comparer);
                sharedMask &= ~slot;
            }
            version = Shared.NextStateVersion();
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
            {
                field = null;
                populatedMask &= ~slot;
            }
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
            {
                field = null;
                populatedMask &= ~slot;
            }
        }
    }
}
