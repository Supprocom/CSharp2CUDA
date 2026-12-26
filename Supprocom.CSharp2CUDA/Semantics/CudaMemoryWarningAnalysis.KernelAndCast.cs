using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaMemoryWarningAnalysis
{
    private readonly record struct ThreadVaryingCandidate(ILocalSymbol Target, IOperation Value);

    private static void RecordThreadVaryingCandidate(IOperation node, List<ThreadVaryingCandidate> candidates)
    {
        switch (node)
        {
            case IVariableDeclaratorOperation declarator when declarator.Initializer is { Value: { } init }:
                candidates.Add(new ThreadVaryingCandidate(declarator.Symbol, init));
                break;
            case IAssignmentOperation assignment when UnwrapExpression(assignment.Target) is ILocalReferenceOperation target:
                candidates.Add(new ThreadVaryingCandidate(target.Local, assignment.Value));
                break;
        }
    }

    private void ResolveThreadVaryingLocals(List<ThreadVaryingCandidate> candidates, FunctionState state)
    {
        var span = CollectionsMarshal.AsSpan(candidates);
        bool changed;
        do
        {
            changed = false;
            for (var i = 0; i < span.Length; i++)
            {
                var candidate = span[i];
                if (!state.ThreadVaryingLocals.Contains(candidate.Target) &&
                    IsThreadVarying(candidate.Value, state))
                {
                    state.ThreadVaryingLocals.Add(candidate.Target);
                    changed = true;
                }
            }
        }
        while (changed);
    }

    private static bool HasDefaultClause(ISwitchOperation switchOperation)
    {
        var cases = switchOperation.Cases;
        for (var i = 0; i < cases.Length; i++)
        {
            var clauses = cases[i].Clauses;
            for (var j = 0; j < clauses.Length; j++)
            {
                if (clauses[j] is IDefaultCaseClauseOperation)
                    return true;
            }
        }
        return false;
    }

    private static ILocalSymbol? FindFirstDeadLocal(HashSet<ILocalSymbol> targets, HashSet<ILocalSymbol> deadLocals)
    {
        foreach (var target in targets)
        {
            if (deadLocals.Contains(target))
                return target;
        }
        return null;
    }

    private static IOperation? GetFirstChild(IOperation operation)
    {
        foreach (var child in operation.ChildOperations)
            return child;
        return null;
    }

    private static IArgumentOperation? FindArgumentByOrdinal(ImmutableArray<IArgumentOperation> arguments, int ordinal)
    {
        for (var i = 0; i < arguments.Length; i++)
        {
            if (arguments[i].Parameter?.Ordinal == ordinal)
                return arguments[i];
        }
        return null;
    }

    private void CheckRaceOnRawPointerWrite(IOperation pointerArg, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        if (!IsGlobalPointerSource(pointerArg, state) && !IsSharedSource(pointerArg, state))
            return;
        if (IsThreadVarying(pointerArg, state))
            return;
        if (!state.ReportedRaces.Add(pointerArg.Syntax.Span))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            pointerArg.Syntax.GetLocation(),
            pointerArg.Syntax.ToString().Trim(),
            BuildRaceSuggestion(pointerArg, state)));
    }

    private void CheckRaceOnWrite(IOperation target, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        if (!IsGlobalOrSharedWriteTarget(target, state))
            return;
        if (IsAddressThreadVarying(target, state))
            return;
        if (!state.ReportedRaces.Add(target.Syntax.Span))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            target.Syntax.GetLocation(),
            target.Syntax.ToString().Trim(),
            BuildRaceSuggestion(target, state)));
    }

    private bool IsGlobalOrSharedWriteTarget(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef)
            return state.SharedScalarLocals.Contains(localRef.Local);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            GetCachedOperation(element.Expression, state) is { } baseOp)
        {
            return IsGlobalPointerSource(baseOp, state) || IsSharedSource(baseOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsGlobalPointerSource(arrayElement.ArrayReference, state) || IsSharedSource(arrayElement.ArrayReference, state);
        if (unwrapped is IImplicitIndexerReferenceOperation { Instance: { } indexerInstance })
            return IsGlobalPointerSource(indexerInstance, state) || IsSharedSource(indexerInstance, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase })
            return IsGlobalPointerSource(propBase, state) || IsSharedSource(propBase, state);
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            GetFirstChild(unwrapped) is { } operand)
        {
            return IsGlobalPointerSource(operand, state) || IsSharedSource(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field)
        {
            return CudaStorageAnalysis.IsPointerMember(field)
                ? IsGlobalPointerSource(instance, state) || IsSharedSource(instance, state)
                : IsGlobalOrSharedWriteTarget(instance, state);
        }
        return TryGetFunctionsSharedInfo(unwrapped, out _, out _);
    }

    private static bool IsGlobalPointerSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            IParameterReferenceOperation parameter =>
                parameter.Parameter.Type is IPointerTypeSymbol ||
                IsViewOrSpanType(parameter.Parameter.Type),
            ILocalReferenceOperation localRef => state.GlobalLocals.Contains(localRef.Local),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsGlobalPointerSource(binary.LeftOperand, state) || IsGlobalPointerSource(binary.RightOperand, state),
            IFieldReferenceOperation { Instance: { } instance } field when !CudaStorageAnalysis.IsPointerMember(field) =>
                IsGlobalPointerSource(instance, state),
            IObjectCreationOperation creation when creation.Arguments.Length >= 1 && IsViewOrSpanType(creation.Type) =>
                IsGlobalPointerSource(creation.Arguments[0].Value, state),
            _ => false
        };
    }

    private static bool IsSharedSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            ILocalReferenceOperation localRef =>
                state.SharedLocals.Contains(localRef.Local) || state.SharedViewLocals.Contains(localRef.Local),
            IInvocationOperation invocation => TryGetFunctionsSharedInfo(invocation, out _, out _),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsSharedSource(binary.LeftOperand, state) || IsSharedSource(binary.RightOperand, state),
            _ => false
        };
    }

    private bool IsAddressThreadVarying(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            unwrapped.Syntax is ElementAccessExpressionSyntax element &&
            GetCachedOperation(element.Expression, state) is { } baseOp &&
            element.ArgumentList.Arguments.Count == 1 &&
            GetCachedOperation(element.ArgumentList.Arguments[0].Expression, state) is { } idxOp)
        {
            return IsThreadVarying(baseOp, state) || IsThreadVarying(idxOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsThreadVarying(arrayElement.ArrayReference, state) ||
                HasThreadVaryingOperation(arrayElement.Indices, state);
        if (unwrapped is IImplicitIndexerReferenceOperation indexer)
            return (indexer.Instance is not null && IsThreadVarying(indexer.Instance, state)) ||
                IsThreadVarying(indexer.Argument, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true } propIndexer)
            return (propIndexer.Instance is not null && IsThreadVarying(propIndexer.Instance, state)) ||
                HasThreadVaryingArgument(propIndexer.Arguments, state);
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            GetFirstChild(unwrapped) is { } operand)
        {
            return IsThreadVarying(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field)
        {
            return CudaStorageAnalysis.IsPointerMember(field)
                ? IsThreadVarying(instance, state)
                : IsAddressThreadVarying(instance, state);
        }
        return false;
    }

    private bool HasThreadVaryingOperation(ImmutableArray<IOperation> operations, FunctionState state)
    {
        for (var i = 0; i < operations.Length; i++)
        {
            if (IsThreadVarying(operations[i], state))
                return true;
        }
        return false;
    }

    private bool HasThreadVaryingArgument(ImmutableArray<IArgumentOperation> arguments, FunctionState state)
    {
        for (var i = 0; i < arguments.Length; i++)
        {
            if (IsThreadVarying(arguments[i].Value, state))
                return true;
        }
        return false;
    }

    private bool IsThreadVarying(IOperation operation, FunctionState state)
    {
        foreach (var node in operation.DescendantsAndSelf())
        {
            switch (node)
            {
                case IPropertyReferenceOperation property
                    when plan.IsThreadCoordinateMember(property.Property, property.Instance):
                    return true;
                case IFieldReferenceOperation field
                    when field.Instance is IPropertyReferenceOperation parent &&
                         plan.IsThreadCoordinateProperty(parent.Property):
                    return true;
                case ILocalReferenceOperation localRef
                    when state.ThreadVaryingLocals.Contains(localRef.Local):
                    return true;
                case IInvocationOperation invocation
                    when CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                         functionCall.Name is "__lane_id" or "__warp_id":
                    return true;
            }
        }
        return false;
    }

    private bool IsIntraBlockThreadVarying(IOperation operation, FunctionState state)
    {
        foreach (var node in operation.DescendantsAndSelf())
        {
            switch (node)
            {
                case IPropertyReferenceOperation property
                    when plan.IsIntraBlockThreadMember(property.Property, property.Instance):
                    return true;
                case IFieldReferenceOperation field
                    when field.Instance is IPropertyReferenceOperation parent &&
                         plan.IsIntraBlockThreadProperty(parent.Property):
                    return true;
                case ILocalReferenceOperation localRef
                    when IsLocalIntraBlockVarying(localRef.Local, state):
                    return true;
                case IInvocationOperation invocation
                    when CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                         string.Equals(functionCall.Name, "__lane_id", StringComparison.Ordinal):
                    return true;
            }
        }
        return false;
    }

    private bool IsLocalIntraBlockVarying(ILocalSymbol local, FunctionState state)
    {
        var references = local.DeclaringSyntaxReferences;
        for (var i = 0; i < references.Length; i++)
        {
            if (references[i].GetSyntax() is VariableDeclaratorSyntax { Initializer.Value: { } init } &&
                GetCachedOperation(init, state) is { } op &&
                IsIntraBlockThreadVarying(op, state))
            {
                return true;
            }
        }
        return false;
    }

    private bool IsSingleThreadGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalAnd } andOp)
            return IsSingleThreadGuard(andOp.LeftOperand, state) || IsSingleThreadGuard(andOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.Equals } eq)
        {
            return (IsIntraBlockThreadVarying(eq.LeftOperand, state) && TryGetConstantInt(eq.RightOperand, out _)) ||
                (IsIntraBlockThreadVarying(eq.RightOperand, state) && TryGetConstantInt(eq.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThan } lt)
            return IsIntraBlockThreadVarying(lt.LeftOperand, state) && TryGetConstantInt(lt.RightOperand, out var bound) && bound == 1;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThanOrEqual } le)
            return IsIntraBlockThreadVarying(le.LeftOperand, state) && TryGetConstantInt(le.RightOperand, out var bound) && bound == 0;
        return false;
    }

    private bool IsSingleThreadDisqualifyingGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalOr } orOp)
            return IsSingleThreadDisqualifyingGuard(orOp.LeftOperand, state) || IsSingleThreadDisqualifyingGuard(orOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.NotEquals } ne)
        {
            return (IsIntraBlockThreadVarying(ne.LeftOperand, state) && TryGetConstantInt(ne.RightOperand, out _)) ||
                (IsIntraBlockThreadVarying(ne.RightOperand, state) && TryGetConstantInt(ne.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThan } gt)
            return IsIntraBlockThreadVarying(gt.LeftOperand, state) && TryGetConstantInt(gt.RightOperand, out var bound) && bound == 0;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThanOrEqual } ge)
            return IsIntraBlockThreadVarying(ge.LeftOperand, state) && TryGetConstantInt(ge.RightOperand, out var bound) && bound == 1;
        return unwrapped is IUnaryOperation { OperatorKind: UnaryOperatorKind.Not } notOp &&
            IsSingleThreadGuard(notOp.Operand, state);
    }

    private static bool HasOnlySingleValueClauses(ISwitchCaseOperation section)
    {
        var clauses = section.Clauses;
        if (clauses.Length == 0)
            return false;
        for (var i = 0; i < clauses.Length; i++)
        {
            if (clauses[i] is not ISingleValueCaseClauseOperation)
                return false;
        }
        return true;
    }

    private string BuildRaceSuggestion(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef && state.SharedScalarLocals.Contains(localRef.Local))
            return "Let one thread write, or use a function such as Cuda.AtomicAdd";
        var indexExpression = UsesFunctionsSyntax(state.Function.Syntax.Node)
            ? "CudaCalls.threadIdx.x"
            : "Cuda.ThreadIdx.X";
        if (target.Syntax is ElementAccessExpressionSyntax element)
            return $"Write to '{element.Expression}[{indexExpression}]', let one thread write, or use a function such as Cuda.AtomicAdd";
        if (target.Syntax is PrefixUnaryExpressionSyntax prefix && prefix.IsKind(SyntaxKind.PointerIndirectionExpression))
            return $"Write to '{prefix.Operand}[{indexExpression}]', let one thread write, or use a function such as Cuda.AtomicAdd";
        return $"Write to a per-thread element using {indexExpression}, let one thread write, or use a function such as Cuda.AtomicAdd";
    }

    private bool UsesFunctionsSyntax(SyntaxNode node)
    {
        if (currentUsesFunctionsSyntax is { } cached)
            return cached;
        var found = false;
        foreach (var token in node.DescendantTokens())
        {
            if (string.Equals(token.ValueText, "CudaCalls", StringComparison.Ordinal))
            {
                found = true;
                break;
            }
        }
        currentUsesFunctionsSyntax = found;
        return found;
    }

    private void CheckMisalignedCast(IOperation operation, FunctionState state)
    {
        if (operation is not IConversionOperation { Type: IPointerTypeSymbol targetPointer } conversion ||
            conversion.IsImplicit)
        {
            return;
        }
        if (!plan.TryGetTypeLayout(targetPointer.PointedAtType, out _, out var targetAlign) || targetAlign <= 1)
            return;
        if (ResolvePointerAlignment(conversion.Operand, state) is not { } info)
            return;
        var remainder = ((info.Offset % targetAlign) + targetAlign) % targetAlign;
        if (remainder == 0 || !state.ReportedMisaligned.Add(conversion.Syntax.Span))
            return;

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.MisalignedPointerCast,
            conversion.Syntax.GetLocation(),
            conversion.Operand.Syntax.ToString().Trim(),
            targetPointer.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat),
            targetAlign,
            info.Offset,
            info.BaseAlignment));
    }

    private AlignmentInfo? ResolvePointerAlignment(IOperation operation, FunctionState state) => operation switch
    {
        IParenthesizedOperation parenthesized => ResolvePointerAlignment(parenthesized.Operand, state),
        IConversionOperation { Type: IPointerTypeSymbol } cast => ResolvePointerAlignment(cast.Operand, state),
        IConversionOperation { Operand.Type: IPointerTypeSymbol } toInt => ResolvePointerAlignment(toInt.Operand, state),
        ILocalReferenceOperation localRef => ResolveLocalAlignment(localRef.Local, state),
        IParameterReferenceOperation paramRef
            when paramRef.Parameter.Type is IPointerTypeSymbol paramPtr &&
                 plan.TryGetTypeLayout(paramPtr.PointedAtType, out _, out var paramAlign) =>
            new AlignmentInfo(paramAlign, 0),
        IAddressOfOperation address => ResolveAddressAlignment(address.Reference, state),
        IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
            ResolveBinaryAlignment(binary, state),
        _ => null
    };

    private AlignmentInfo? ResolveLocalAlignment(ILocalSymbol local, FunctionState state)
    {
        if (state.Alignments.TryGetValue(local, out var existing))
            return existing;
        if (local.Type is IPointerTypeSymbol localPtr &&
            plan.TryGetTypeLayout(localPtr.PointedAtType, out _, out var localAlign))
        {
            return new AlignmentInfo(localAlign, 0);
        }
        return null;
    }

    private AlignmentInfo? ResolveAddressAlignment(IOperation reference, FunctionState state)
    {
        if (CudaStorageAnalysis.IsPointerElement(reference) &&
            reference.Syntax is ElementAccessExpressionSyntax { ArgumentList.Arguments.Count: 1 } element &&
            GetCachedOperation(element.Expression, state) is { } baseOp &&
            GetCachedOperation(element.ArgumentList.Arguments[0].Expression, state) is { } idxOp &&
            baseOp.Type is IPointerTypeSymbol basePtr &&
            plan.TryGetTypeLayout(basePtr.PointedAtType, out var elemSize, out _) &&
            TryGetConstantInt(idxOp, out var index) &&
            ResolvePointerAlignment(baseOp, state) is { } baseInfo)
        {
            return baseInfo with { Offset = baseInfo.Offset + (index * elemSize) };
        }
        return null;
    }

    private AlignmentInfo? ResolveBinaryAlignment(IBinaryOperation binary, FunctionState state)
    {
        if (ResolvePointerAlignment(binary.LeftOperand, state) is { } leftInfo &&
            TryGetConstantInt(binary.RightOperand, out var rightOffset))
        {
            var scale = GetPointerStride(binary.LeftOperand);
            var delta = (binary.OperatorKind == BinaryOperatorKind.Subtract ? -rightOffset : rightOffset) * scale;
            return leftInfo with { Offset = leftInfo.Offset + delta };
        }
        if (binary.OperatorKind == BinaryOperatorKind.Add &&
            ResolvePointerAlignment(binary.RightOperand, state) is { } rightInfo &&
            TryGetConstantInt(binary.LeftOperand, out var leftOffset))
        {
            var scale = GetPointerStride(binary.RightOperand);
            return rightInfo with { Offset = rightInfo.Offset + (leftOffset * scale) };
        }
        return null;
    }

    private int GetPointerStride(IOperation operand)
    {
        while (operand is IParenthesizedOperation parenthesized)
            operand = parenthesized.Operand;
        if (operand.Type is IPointerTypeSymbol pointer &&
            plan.TryGetTypeLayout(pointer.PointedAtType, out var size, out _))
        {
            return size;
        }
        return 1;
    }

    private static bool IsViewOrSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named && named.Name is "Span" or "ReadOnlySpan";

    private sealed partial class FunctionState
    {
        public FunctionState Clone() => new(Function)
        {
            IsThreadGuarded = IsThreadGuarded,
            ScopeDepth = ScopeDepth,
            LocalDepths = new(LocalDepths, SymbolEqualityComparer.Default),
            KnownLengths = new(KnownLengths, SymbolEqualityComparer.Default),
            Alignments = new(Alignments, SymbolEqualityComparer.Default),
            Aliases = new(Aliases, SymbolEqualityComparer.Default),
            UninitializedKeys = new(UninitializedKeys),
            InitializedKeys = [.. InitializedKeys],
            PendingBarrierInitKeys = [.. PendingBarrierInitKeys],
            PointsTo = CloneTargetSets(PointsTo),
            DeadLocals = new(DeadLocals, SymbolEqualityComparer.Default),
            DanglingLocals = new(DanglingLocals, SymbolEqualityComparer.Default),
            SharedLocals = new(SharedLocals, SymbolEqualityComparer.Default),
            SharedScalarLocals = new(SharedScalarLocals, SymbolEqualityComparer.Default),
            SharedViewLocals = new(SharedViewLocals, SymbolEqualityComparer.Default),
            GlobalLocals = new(GlobalLocals, SymbolEqualityComparer.Default),
            ThreadVaryingLocals = ThreadVaryingLocals,
            ReportedOob = ReportedOob,
            ReportedUninitialized = ReportedUninitialized,
            ReportedDangling = ReportedDangling,
            ReportedRaces = ReportedRaces,
            ReportedMisaligned = ReportedMisaligned,
            OperationCache = OperationCache
        };

        public void Adopt(FunctionState other)
        {
            IsThreadGuarded = other.IsThreadGuarded;
            ScopeDepth = other.ScopeDepth;
            LocalDepths = other.LocalDepths;
            KnownLengths = other.KnownLengths;
            Alignments = other.Alignments;
            Aliases = other.Aliases;
            UninitializedKeys = other.UninitializedKeys;
            InitializedKeys = other.InitializedKeys;
            PendingBarrierInitKeys = other.PendingBarrierInitKeys;
            PointsTo = other.PointsTo;
            DeadLocals = other.DeadLocals;
            DanglingLocals = other.DanglingLocals;
            SharedLocals = other.SharedLocals;
            SharedScalarLocals = other.SharedScalarLocals;
            SharedViewLocals = other.SharedViewLocals;
            GlobalLocals = other.GlobalLocals;
        }

        public static FunctionState Join(FunctionState left, FunctionState right)
        {
            var joined = new FunctionState(left.Function)
            {
                IsThreadGuarded = left.IsThreadGuarded && right.IsThreadGuarded,
                ScopeDepth = Math.Min(left.ScopeDepth, right.ScopeDepth),
                LocalDepths = IntersectEqual(left.LocalDepths, right.LocalDepths, SymbolEqualityComparer.Default),
                KnownLengths = IntersectEqual(left.KnownLengths, right.KnownLengths, SymbolEqualityComparer.Default),
                Alignments = IntersectEqual(left.Alignments, right.Alignments, SymbolEqualityComparer.Default),
                Aliases = IntersectEqual(left.Aliases, right.Aliases, SymbolEqualityComparer.Default),
                UninitializedKeys = UnionDictionary(left.UninitializedKeys, right.UninitializedKeys),
                InitializedKeys = IntersectSet(left.InitializedKeys, right.InitializedKeys),
                PendingBarrierInitKeys = IntersectSet(left.PendingBarrierInitKeys, right.PendingBarrierInitKeys),
                PointsTo = UnionTargetSets(left.PointsTo, right.PointsTo),
                DeadLocals = UnionSet(left.DeadLocals, right.DeadLocals),
                DanglingLocals = UnionDictionary(left.DanglingLocals, right.DanglingLocals, SymbolEqualityComparer.Default),
                SharedLocals = UnionSet(left.SharedLocals, right.SharedLocals),
                SharedScalarLocals = UnionSet(left.SharedScalarLocals, right.SharedScalarLocals),
                SharedViewLocals = UnionSet(left.SharedViewLocals, right.SharedViewLocals),
                GlobalLocals = UnionSet(left.GlobalLocals, right.GlobalLocals),
                ThreadVaryingLocals = left.ThreadVaryingLocals,
                ReportedOob = left.ReportedOob,
                ReportedUninitialized = left.ReportedUninitialized,
                ReportedDangling = left.ReportedDangling,
                ReportedRaces = left.ReportedRaces,
                ReportedMisaligned = left.ReportedMisaligned,
                OperationCache = left.OperationCache
            };
            return joined;
        }

        private static HashSet<object> IntersectSet(HashSet<object> left, HashSet<object> right)
        {
            if (left.Count == 0 || right.Count == 0)
                return [];
            var (smaller, larger) = left.Count <= right.Count ? (left, right) : (right, left);
            var result = new HashSet<object>(smaller.Count);
            foreach (var item in smaller)
            {
                if (larger.Contains(item))
                    result.Add(item);
            }
            return result;
        }

        private static Dictionary<TKey, TValue> IntersectEqual<TKey, TValue>(
            Dictionary<TKey, TValue> left,
            Dictionary<TKey, TValue> right,
            IEqualityComparer<TKey> comparer) where TKey : notnull
        {
            var result = new Dictionary<TKey, TValue>(comparer);
            foreach (var (key, value) in left)
            {
                if (right.TryGetValue(key, out var otherValue) &&
                    EqualityComparer<TValue>.Default.Equals(value, otherValue))
                {
                    result[key] = value;
                }
            }
            return result;
        }

        private static Dictionary<TKey, TValue> UnionDictionary<TKey, TValue>(
            Dictionary<TKey, TValue> left,
            Dictionary<TKey, TValue> right,
            IEqualityComparer<TKey>? comparer = null) where TKey : notnull
        {
            var result = comparer is null ? new Dictionary<TKey, TValue>(left) : new Dictionary<TKey, TValue>(left, comparer);
            foreach (var (key, value) in right)
                result.TryAdd(key, value);
            return result;
        }

        private static HashSet<ILocalSymbol> UnionSet(HashSet<ILocalSymbol> left, HashSet<ILocalSymbol> right)
        {
            var result = new HashSet<ILocalSymbol>(left, SymbolEqualityComparer.Default);
            result.UnionWith(right);
            return result;
        }

        private static Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> CloneTargetSets(
            Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> source)
        {
            var result = new Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>(SymbolEqualityComparer.Default);
            foreach (var (key, targets) in source)
                result[key] = new HashSet<ILocalSymbol>(targets, SymbolEqualityComparer.Default);
            return result;
        }

        private static Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> UnionTargetSets(
            Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> left,
            Dictionary<ILocalSymbol, HashSet<ILocalSymbol>> right)
        {
            var result = new Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>(SymbolEqualityComparer.Default);
            foreach (var (key, targets) in left)
                result[key] = new HashSet<ILocalSymbol>(targets, SymbolEqualityComparer.Default);
            foreach (var (key, targets) in right)
            {
                if (result.TryGetValue(key, out var existing))
                    existing.UnionWith(targets);
                else
                    result[key] = new HashSet<ILocalSymbol>(targets, SymbolEqualityComparer.Default);
            }
            return result;
        }
    }
}
