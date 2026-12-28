using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Semantics;
using RoslynCompilation = Microsoft.CodeAnalysis.Compilation;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Fail-closed inspector for same-compilation helper method bodies (bounded depth, cycle-safe).
/// Tracks parameter aliases, span views, ref locals, field/property/pointer writes, and throwing operations.
/// </summary>
internal static class CudaLoopHelperInspector
{
    private const int MaxDepth = 4;

    public static CudaCallAccess InspectCall(
        IInvocationOperation invocation,
        RoslynCompilation compilation,
        IMethodSymbol caller) =>
        InspectCall(invocation, compilation, caller, cache: null);

    internal static CudaCallAccess InspectCall(
        IInvocationOperation invocation,
        RoslynCompilation compilation,
        IMethodSymbol caller,
        HelperCache? cache)
    {
        var method = invocation.TargetMethod;
        var line = CudaLoopBodyCollector.GetLine(invocation);
        var argBuilder = ImmutableArray.CreateBuilder<ISymbol>(invocation.Arguments.Length);
        foreach (var argument in invocation.Arguments)
        {
            if (CudaLoopIndexAnalysis.TryGetRootSymbol(argument.Value) is { } root)
                argBuilder.Add(root);
        }
        var argSymbols = argBuilder.ToImmutable();

        if (method.IsVirtual || method.IsAbstract ||
            method.MethodKind == MethodKind.DelegateInvoke ||
            method.DeclaringSyntaxReferences.Length == 0)
        {
            return Unanalyzed(method, line, argSymbols);
        }

        bool succeeded;
        HelperOutcome outcome;
        if (cache is not null && cache.TryGetOutcome(method, caller, out var cached))
        {
            succeeded = cached.Succeeded;
            outcome = cached.Outcome;
        }
        else
        {
            var visited = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default) { caller };
            succeeded = TryAnalyzeHelper(method, compilation, visited, 0, cache, out outcome);
            cache?.SetOutcome(method, caller, new CachedOutcome(succeeded, outcome));
        }

        if (!succeeded)
            return Unanalyzed(method, line, argSymbols);

        var writtenSymbols = MapWrittenSymbols(invocation, outcome.WrittenParamIndices, out var writesScalarOrGlobal);
        writesScalarOrGlobal |= outcome.WritesGlobalState;
        var mayWriteCallerState = writesScalarOrGlobal || outcome.WrittenParamIndices.Count > 0;
        return new CudaCallAccess(
            method, FormatMethodName(method), line,
            IsAnalyzedPure: !mayWriteCallerState,
            MayThrow: outcome.MayThrow,
            MayWriteCallerVisibleState: mayWriteCallerState,
            writtenSymbols, argSymbols,
            WritesScalarOrGlobal: writesScalarOrGlobal,
            WritesNonInjectiveParam: outcome.WritesNonInjectiveParam);
    }

    private static CudaCallAccess Unanalyzed(IMethodSymbol method, int line, ImmutableArray<ISymbol> args) =>
        new(method, FormatMethodName(method), line,
            IsAnalyzedPure: false, MayThrow: true, MayWriteCallerVisibleState: true,
            args, args, WritesScalarOrGlobal: false, WritesNonInjectiveParam: false);

    private static ImmutableArray<ISymbol> MapWrittenSymbols(
        IInvocationOperation invocation,
        HashSet<int> writtenParamIndices,
        out bool writesScalar)
    {
        writesScalar = false;
        var builder = ImmutableArray.CreateBuilder<ISymbol>();
        foreach (var index in writtenParamIndices)
        {
            if (index < 0 || index >= invocation.Arguments.Length)
                continue;
            var arg = invocation.Arguments[index];
            if (arg.Parameter?.RefKind is RefKind.Ref or RefKind.Out)
                writesScalar = true;
            if (CudaLoopIndexAnalysis.TryGetRootSymbol(arg.Value) is { } sym)
                builder.Add(sym);
        }

        return builder.ToImmutable();
    }

    private static bool TryAnalyzeHelper(
        IMethodSymbol method,
        RoslynCompilation compilation,
        HashSet<IMethodSymbol> visited,
        int depth,
        HelperCache? cache,
        out HelperOutcome outcome)
    {
        outcome = new HelperOutcome();
        if (depth >= MaxDepth || !visited.Add(method))
            return false;

        var syntax = method.DeclaringSyntaxReferences[0].GetSyntax();
        var inCompilation = cache is not null
            ? cache.ContainsTree(syntax.SyntaxTree)
            : compilation.SyntaxTrees.Contains(syntax.SyntaxTree);
        if (!inCompilation)
            return false;

        var operation = cache is not null
            ? cache.GetOperation(syntax, compilation)
            : compilation.GetSemanticModel(syntax.SyntaxTree).GetOperation(syntax);
        var body = ResolveBody(operation);
        if (body is null)
            return false;

        var aliases = BuildParamAliases(method, body, out var hasUnresolvedAlias);
        if (hasUnresolvedAlias)
            outcome.WritesGlobalState = true;

        foreach (var node in body.DescendantsAndSelf())
        {
            if (!VisitHelperNode(node, method, aliases, compilation, visited, depth, cache, outcome))
                return false;
        }

        return true;
    }

    private static IOperation? ResolveBody(IOperation? op) => op switch
    {
        IMethodBodyOperation methodBody => (IOperation?)methodBody.BlockBody ?? methodBody.ExpressionBody,
        ILocalFunctionOperation localFn => localFn.Body,
        _ => op
    };

    private static bool VisitHelperNode(
        IOperation node,
        IMethodSymbol method,
        Dictionary<ISymbol, HashSet<int>> aliases,
        RoslynCompilation compilation,
        HashSet<IMethodSymbol> visited,
        int depth,
        HelperCache? cache,
        HelperOutcome outcome)
    {
        if (MayNodeThrow(node))
            outcome.MayThrow = true;

        if (CudaStorageAnalysis.IsPointerIndirection(node) || CudaStorageAnalysis.IsPointerElement(node))
            return false;

        switch (node)
        {
            case IPropertyReferenceOperation prop when !prop.Property.IsIndexer && !IsPureLengthProperty(prop.Property):
                return false;
            case IObjectCreationOperation:
                return false;
            case ISimpleAssignmentOperation assign:
                CheckTarget(assign.Target, aliases, outcome);
                return true;
            case IDeconstructionAssignmentOperation deconstruct:
                CheckTarget(deconstruct.Target, aliases, outcome);
                return true;
            case ICompoundAssignmentOperation compound:
                CheckTarget(compound.Target, aliases, outcome);
                return true;
            case IIncrementOrDecrementOperation incDec:
                CheckTarget(incDec.Target, aliases, outcome);
                return true;
            case IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out } arg:
                CheckTarget(arg.Value, aliases, outcome);
                return true;
            case IInvocationOperation nested:
                return VisitNestedCall(nested, aliases, compilation, visited, depth, cache, outcome);
            default:
                return true;
        }
    }

    private static bool VisitNestedCall(
        IInvocationOperation nested,
        Dictionary<ISymbol, HashSet<int>> aliases,
        RoslynCompilation compilation,
        HashSet<IMethodSymbol> visited,
        int depth,
        HelperCache? cache,
        HelperOutcome outcome)
    {
        var target = nested.TargetMethod;
        if (IsPureViewCall(target) || CudaLoopBodyCollector.IsKnownPureMethod(target))
        {
            if (IsThrowingMathCall(target) || IsThrowingViewCall(target, nested))
                outcome.MayThrow = true;
            return true;
        }

        if (!TryAnalyzeHelper(target, compilation, visited, depth + 1, cache, out var nestedOutcome))
            return false;

        outcome.MayThrow |= nestedOutcome.MayThrow;
        outcome.WritesGlobalState |= nestedOutcome.WritesGlobalState;
        outcome.WritesNonInjectiveParam |= nestedOutcome.WritesNonInjectiveParam;

        foreach (var idx in nestedOutcome.WrittenParamIndices)
        {
            if (idx < 0 || idx >= nested.Arguments.Length ||
                !TryAddAliasTargets(nested.Arguments[idx].Value, aliases, outcome.WrittenParamIndices))
            {
                outcome.WritesGlobalState = true;
            }
        }

        return true;
    }

    private static void CheckTarget(
        IOperation target,
        Dictionary<ISymbol, HashSet<int>> aliases,
        HelperOutcome outcome)
    {
        if (CudaStorageAnalysis.IsPointerIndirection(target) || CudaStorageAnalysis.IsPointerElement(target))
        {
            outcome.WritesGlobalState = true;
            return;
        }

        switch (target)
        {
            case ITupleOperation tuple:
                foreach (var elem in tuple.Elements)
                    CheckTarget(elem, aliases, outcome);
                break;
            case IFieldReferenceOperation:
                outcome.WritesGlobalState = true;
                break;
            case IPropertyReferenceOperation prop when !prop.Property.IsIndexer:
                outcome.WritesGlobalState = true;
                break;
            case IPropertyReferenceOperation prop:
                CheckIndexedWrite(prop.Instance, prop.Arguments.Select(static a => a.Value), aliases, outcome);
                break;
            case IArrayElementReferenceOperation arr:
                CheckIndexedWrite(arr.ArrayReference, arr.Indices, aliases, outcome);
                break;
            case IParameterReferenceOperation param when param.Parameter.RefKind is RefKind.Ref or RefKind.Out:
                if (!TryAddAliasTargets(param, aliases, outcome.WrittenParamIndices))
                    outcome.WritesGlobalState = true;
                break;
            case ILocalReferenceOperation local when local.Local.IsRef:
                if (!TryAddAliasTargets(local, aliases, outcome.WrittenParamIndices))
                    outcome.WritesGlobalState = true;
                outcome.WritesNonInjectiveParam = true;
                break;
            case ILocalReferenceOperation:
                break;
            default:
                outcome.WritesGlobalState = true;
                break;
        }
    }

    private static void CheckIndexedWrite(
        IOperation? container,
        IEnumerable<IOperation> indices,
        Dictionary<ISymbol, HashSet<int>> aliases,
        HelperOutcome outcome)
    {
        if (!TryAddAliasTargets(container, aliases, outcome.WrittenParamIndices))
        {
            outcome.WritesGlobalState = true;
            return;
        }

        if (indices.Any(static idx => CudaLoopIndexAnalysis.TryGetConstantInt64(idx, out _)))
            outcome.WritesNonInjectiveParam = true;
    }

    private static Dictionary<ISymbol, HashSet<int>> BuildParamAliases(
        IMethodSymbol method,
        IOperation body,
        out bool hasUnresolvedAlias)
    {
        hasUnresolvedAlias = false;
        var aliases = new Dictionary<ISymbol, HashSet<int>>(SymbolEqualityComparer.Default);
        for (var i = 0; i < method.Parameters.Length; i++)
            aliases[method.Parameters[i]] = [i];

        foreach (var node in body.DescendantsAndSelf())
        {
            if (node is IVariableDeclaratorOperation { Initializer.Value: { } init } decl)
                PropagateAlias(decl.Symbol, init, aliases, ref hasUnresolvedAlias);
            else if (node is ISimpleAssignmentOperation assign &&
                     CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target) is ILocalSymbol local)
                PropagateAlias(local, assign.Value, aliases, ref hasUnresolvedAlias);
        }

        return aliases;
    }

    private static void PropagateAlias(
        ISymbol target,
        IOperation rawValue,
        Dictionary<ISymbol, HashSet<int>> aliases,
        ref bool hasUnresolvedAlias)
    {
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (target is ILocalSymbol { IsRef: true })
        {
            var src = value switch
            {
                IArrayElementReferenceOperation arr => arr.ArrayReference,
                IPropertyReferenceOperation prop when prop.Property.IsIndexer => prop.Instance,
                _ => value
            };
            if (!CopyAliasSet(target, src, aliases))
                hasUnresolvedAlias = true;
            return;
        }

        if (value is IInvocationOperation inv && IsPureViewCall(inv.TargetMethod))
        {
            var src = inv.Instance ?? (inv.Arguments.Length > 0 ? inv.Arguments[0].Value : null);
            CopyAliasSet(target, src, aliases);
            return;
        }

        CopyAliasSet(target, value, aliases);
    }

    private static bool CopyAliasSet(ISymbol target, IOperation? source, Dictionary<ISymbol, HashSet<int>> aliases)
    {
        var srcSym = CudaLoopIndexAnalysis.TryGetRootSymbol(source);
        if (srcSym is null || !aliases.TryGetValue(srcSym, out var srcSet))
            return false;

        if (!aliases.TryGetValue(target, out var dstSet))
        {
            dstSet = [];
            aliases[target] = dstSet;
        }

        dstSet.UnionWith(srcSet);
        return true;
    }

    private static bool TryAddAliasTargets(
        IOperation? op,
        Dictionary<ISymbol, HashSet<int>> aliases,
        HashSet<int> writtenIndices)
    {
        var sym = CudaLoopIndexAnalysis.TryGetRootSymbol(op);
        if (sym is null || !aliases.TryGetValue(sym, out var set) || set.Count == 0)
            return false;

        writtenIndices.UnionWith(set);
        return true;
    }

    private static bool MayNodeThrow(IOperation node) => node switch
    {
        IThrowOperation => true,
        IArrayElementReferenceOperation => true,
        IPropertyReferenceOperation { Property.IsIndexer: true } => true,
        IBinaryOperation { OperatorKind: BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder } => true,
        IBinaryOperation { IsChecked: true } => true,
        ICompoundAssignmentOperation { OperatorKind: BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder } => true,
        ICompoundAssignmentOperation { IsChecked: true } => true,
        IIncrementOrDecrementOperation { IsChecked: true } => true,
        IConversionOperation { IsChecked: true } => true,
        IUnaryOperation { IsChecked: true } => true,
        IObjectCreationOperation => true,
        _ => false
    };

    private static bool IsThrowingMathCall(IMethodSymbol method) =>
        string.Equals(method.ContainingType?.Name, "Math", StringComparison.Ordinal) &&
        method.Name is "Abs" or "DivRem";

    private static bool IsPureViewCall(IMethodSymbol method) =>
        method.Name is "AsSpan" or "Slice" &&
        (method.ContainingType?.SpecialType == SpecialType.System_Array ||
         string.Equals(method.ContainingType?.ToDisplayString(), "System.MemoryExtensions", StringComparison.Ordinal) ||
         CudaOriginTracker.IsSpanType(method.ContainingType));

    private static bool IsThrowingViewCall(IMethodSymbol method, IInvocationOperation inv) =>
        string.Equals(method.Name, "Slice", StringComparison.Ordinal) ||
        (string.Equals(method.Name, "AsSpan", StringComparison.Ordinal) &&
         (inv.Instance is not null ? inv.Arguments.Length > 0 : inv.Arguments.Length > 1));

    private static bool IsPureLengthProperty(IPropertySymbol prop) =>
        prop.Name is "Length" or "LongLength" or "Count" or "Rank";

    private static string FormatMethodName(IMethodSymbol method) =>
        method.ContainingType is null ? method.Name : $"{method.ContainingType.Name}.{method.Name}";

    internal sealed class HelperCache(RoslynCompilation compilation)
    {
        private readonly HashSet<SyntaxTree> _compilationTrees = [.. compilation.SyntaxTrees];
        private readonly Dictionary<SyntaxTree, SemanticModel> _models = [];
        private readonly Dictionary<SyntaxNode, IOperation?> _operations = [];
        private readonly Dictionary<(IMethodSymbol Method, IMethodSymbol Caller), CachedOutcome> _outcomes =
            new(MethodCallerPairComparer.Instance);

        public bool ContainsTree(SyntaxTree tree) => _compilationTrees.Contains(tree);

        public IOperation? GetOperation(SyntaxNode syntax, RoslynCompilation roslynCompilation)
        {
            if (_operations.TryGetValue(syntax, out var cached))
                return cached;
            if (!_models.TryGetValue(syntax.SyntaxTree, out var model))
            {
                model = roslynCompilation.GetSemanticModel(syntax.SyntaxTree);
                _models[syntax.SyntaxTree] = model;
            }
            var operation = model.GetOperation(syntax);
            _operations[syntax] = operation;
            return operation;
        }

        public bool TryGetOutcome(IMethodSymbol method, IMethodSymbol caller, out CachedOutcome outcome) =>
            _outcomes.TryGetValue((method, caller), out outcome);

        public void SetOutcome(IMethodSymbol method, IMethodSymbol caller, CachedOutcome outcome) =>
            _outcomes[(method, caller)] = outcome;
    }

    internal readonly record struct CachedOutcome(bool Succeeded, HelperOutcome Outcome);

    private sealed class MethodCallerPairComparer : IEqualityComparer<(IMethodSymbol Method, IMethodSymbol Caller)>
    {
        public static readonly MethodCallerPairComparer Instance = new();

        public bool Equals((IMethodSymbol Method, IMethodSymbol Caller) x, (IMethodSymbol Method, IMethodSymbol Caller) y) =>
            SymbolEqualityComparer.Default.Equals(x.Method, y.Method) &&
            SymbolEqualityComparer.Default.Equals(x.Caller, y.Caller);

        public int GetHashCode((IMethodSymbol Method, IMethodSymbol Caller) obj) =>
            HashCode.Combine(
                SymbolEqualityComparer.Default.GetHashCode(obj.Method),
                SymbolEqualityComparer.Default.GetHashCode(obj.Caller));
    }

    internal sealed class HelperOutcome
    {
        public bool MayThrow { get; set; }

        public bool WritesGlobalState { get; set; }

        public bool WritesNonInjectiveParam { get; set; }

        public HashSet<int> WrittenParamIndices { get; } = [];
    }
}
