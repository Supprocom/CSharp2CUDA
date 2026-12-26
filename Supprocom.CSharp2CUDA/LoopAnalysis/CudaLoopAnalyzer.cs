using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using RoslynCompilation = Microsoft.CodeAnalysis.Compilation;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Standalone Roslyn <see cref="IOperation"/> analyzer for <c>for</c> and <c>foreach</c> loops.
/// Produces structured verdicts, diagnostics metadata (CS2CUDA052/053/054/062), exception-round
/// classifications, known patterns, rewrites, and nesting/wait information ready for <c>MarkedMethods/</c>.
/// </summary>
internal static class CudaLoopAnalyzer
{
    public static CudaLoopAnalysisResult AnalyzeMethod(
        IMethodSymbol method,
        SemanticModel semanticModel,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(method);
        ArgumentNullException.ThrowIfNull(semanticModel);

        if (method.DeclaringSyntaxReferences.Length == 0)
            return EmptyResult(method);

        var syntax = method.DeclaringSyntaxReferences[0].GetSyntax(cancellationToken);
        var model = ReferenceEquals(semanticModel.SyntaxTree, syntax.SyntaxTree)
            ? semanticModel
            : semanticModel.Compilation.GetSemanticModel(syntax.SyntaxTree);
        var operation = model.GetOperation(syntax, cancellationToken);
        var body = operation switch
        {
            IMethodBodyOperation methodBody => (IOperation?)methodBody.BlockBody ?? methodBody.ExpressionBody,
            IConstructorBodyOperation ctorBody => ctorBody.BlockBody,
            ILocalFunctionOperation localFn => localFn.Body,
            _ => operation
        };
        if (body is null)
            return EmptyResult(method);

        return AnalyzeBody(method, body, model.Compilation, orderRequests);
    }

    public static CudaLoopAnalysisResult AnalyzeMethod(
        IMethodSymbol method,
        IBlockOperation body,
        SemanticModel semanticModel,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests = null)
    {
        ArgumentNullException.ThrowIfNull(method);
        ArgumentNullException.ThrowIfNull(body);
        ArgumentNullException.ThrowIfNull(semanticModel);

        return AnalyzeBody(method, body, semanticModel.Compilation, orderRequests);
    }

    public static CudaLoopInfo? AnalyzeLoop(
        ILoopOperation loop,
        IMethodSymbol containingMethod,
        SemanticModel semanticModel,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests = null)
    {
        ArgumentNullException.ThrowIfNull(loop);
        ArgumentNullException.ThrowIfNull(containingMethod);
        ArgumentNullException.ThrowIfNull(semanticModel);

        var methodBody = FindEnclosingBody(loop) ?? loop;
        var result = AnalyzeBody(containingMethod, methodBody, semanticModel.Compilation, orderRequests);
        return result.AllLoops.FirstOrDefault(info => info.SourceLine == CudaLoopBodyCollector.GetLine(loop));
    }

    public static bool IsSymbolReadOutsideLoop(ISymbol symbol, ILoopOperation loop, IOperation methodBody)
    {
        var loopSpan = loop.Syntax.Span;
        var enclosingLoop = FindEnclosingLoop(loop);
        foreach (var node in methodBody.DescendantsAndSelf())
        {
            if (loopSpan.Contains(node.Syntax.Span))
                continue;

            var isAfterLoop = node.Syntax.SpanStart >= loopSpan.End ||
                (enclosingLoop is not null && enclosingLoop.Syntax.Span.Contains(node.Syntax.Span));
            if (!isAfterLoop)
                continue;

            if (node is ILocalReferenceOperation localRef && SymbolEqualityComparer.Default.Equals(localRef.Local, symbol))
            {
                if (!IsPureWriteTarget(node))
                    return true;
            }
            else if (node is IParameterReferenceOperation paramRef && SymbolEqualityComparer.Default.Equals(paramRef.Parameter, symbol))
            {
                if (!IsPureWriteTarget(node))
                    return true;
            }
        }

        return false;
    }

    private static CudaLoopAnalysisResult AnalyzeBody(
        IMethodSymbol method,
        IOperation methodBody,
        RoslynCompilation compilation,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests)
    {
        var requests = orderRequests ?? [];
        var originTracker = CudaOriginTracker.Build(method, methodBody);
        var allLoopOps = methodBody.DescendantsAndSelf().OfType<ILoopOperation>().ToList();
        var loopVarCounts = CountLoopVariableNames(allLoopOps, method);
        var duplicateConflicts = FindDuplicateConflicts(requests, loopVarCounts);
        var rangesByVar = BuildRangesByVar(allLoopOps, method);
        var loopData = new Dictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)>();
        var summariesByOp = new Dictionary<ILoopOperation, CudaLoopBodySummary>();
        var topLevelOps = CollectTopLevelLoops(methodBody);

        var topLevelInfos = ImmutableArray.CreateBuilder<CudaLoopInfo>(topLevelOps.Count);
        foreach (ref var topLoop in CollectionsMarshal.AsSpan(topLevelOps))
        {
            var rawInfo = AnalyzeLoopRecursive(
                topLoop,
                method,
                methodBody,
                compilation,
                originTracker,
                [],
                rangesByVar,
                requests,
                loopVarCounts,
                loopData,
                summariesByOp);
            var summary = summariesByOp[topLoop];
            topLevelInfos.Add(CudaLoopNestingAnalyzer.FinalizeTree(
                rawInfo,
                topLoop,
                summary,
                depth: 0,
                parentVariableName: null,
                isInsideParallelOuterLoop: false,
                summariesByOp));
        }

        var topLevel = topLevelInfos.ToImmutable();
        var allInfos = FlattenLoops(topLevel);
        var crossLoopRewrites = CudaLoopPatternAnalyzer.DetectCrossLoopFusion(methodBody, loopData);
        var parallelIntents = CudaLoopPatternAnalyzer.DetectMethodParallelIntents(methodBody);
        var needsCooperativeKernel = allInfos.Any(static l => l.Nesting.RequiresCooperativeWait);

        return new CudaLoopAnalysisResult(
            method,
            topLevel,
            allInfos,
            duplicateConflicts,
            crossLoopRewrites,
            parallelIntents,
            needsCooperativeKernel);
    }

    private static CudaLoopInfo AnalyzeLoopRecursive(
        ILoopOperation loop,
        IMethodSymbol method,
        IOperation methodBody,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        ImmutableArray<ISymbol> outerInductionVars,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> rangesByVar,
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IReadOnlyDictionary<string, int> loopVarCounts,
        IDictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)> loopData,
        IDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var headerInduction = TryGetHeaderInduction(loop, method);
        var innerVars = CollectDescendantInductionVars(loop, method);
        var scopeVars = outerInductionVars.AddRange(innerVars);

        var summary = CudaLoopBodyCollector.Collect(loop, method, compilation, originTracker, headerInduction.VariableSymbol, scopeVars, innerVars);
        MarkLiveOutScalars(summary, loop, methodBody);

        var induction = CudaLoopInductionAnalyzer.Analyze(loop, method, summary.MutatedSymbols, summary.ListMutatedTargets, summary.FirstMutationLine);
        loopData[loop] = (induction, summary);
        summariesByOp[loop] = summary;

        var varName = induction.VariableName;
        var hasDuplicate = varName is not null && loopVarCounts.GetValueOrDefault(varName) > 1;
        var matchingRequest = FindRequest(requests, varName);
        var hasDuplicateConflict = hasDuplicate && matchingRequest is not null;
        var requestedOrder = matchingRequest?.Order ?? CudaLoopOrderKind.Default;
        var nextOuter = induction.VariableSymbol is not null ? outerInductionVars.Add(induction.VariableSymbol) : outerInductionVars;

        var childInfos = AnalyzeChildLoops(
            summary.DirectChildLoops, method, methodBody, compilation, originTracker,
            nextOuter, rangesByVar, requests, loopVarCounts, loopData, summariesByOp);

        return EvaluateLoopInfo(
            loop, methodBody, originTracker, outerInductionVars, scopeVars, rangesByVar,
            induction, summary, requestedOrder, hasDuplicate, hasDuplicateConflict, childInfos);
    }

    private static CudaLoopInfo EvaluateLoopInfo(
        ILoopOperation loop,
        IOperation methodBody,
        CudaOriginTracker originTracker,
        ImmutableArray<ISymbol> outerInductionVars,
        ImmutableArray<ISymbol> scopeVars,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> rangesByVar,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        CudaLoopOrderKind requestedOrder,
        bool hasDuplicate,
        bool hasDuplicateConflict,
        ImmutableArray<CudaLoopInfo> childInfos)
    {
        var patterns = CudaLoopPatternAnalyzer.DetectPatterns(loop, induction, summary, isInsideParallelOuterLoop: false);
        var rewrites = CudaLoopPatternAnalyzer.DetectLoopLocalRewrites(
            loop, methodBody, induction, summary, originTracker, rangesByVar);
        var dependence = CudaLoopDependenceAnalyzer.Analyze(
            induction,
            summary,
            outerInductionVars,
            rangesByVar,
            patterns,
            requestedOrder,
            hasDuplicateConflict,
            isInsideParallelOuterLoop: false);
        var exceptionRound = CudaLoopExceptionAnalyzer.Classify(
            loop, methodBody, summary, dependence.Verdict, originTracker, dependence.Reasons);

        return new CudaLoopInfo(
            CudaLoopBodyCollector.GetLine(loop),
            induction,
            summary.HasBreak,
            summary.HasContinue,
            summary.HasReturn,
            summary.HasGoto,
            summary.HasGotoOutOfLoop,
            summary.HasThrow,
            dependence.Verdict,
            dependence.AppliedOrder,
            dependence.ExecutionMode,
            dependence.DiagnosticKind,
            dependence.DiagnosticMessage,
            hasDuplicate,
            hasDuplicateConflict,
            dependence.AllowsFreeOrderFloatingPointSum,
            exceptionRound,
            summary.ExceptionSources.ToImmutableArray(),
            dependence.Reasons,
            patterns,
            rewrites,
            new CudaLoopNestingInfo(0, null, [], false, false, null),
            childInfos);
    }

    private static ImmutableArray<CudaLoopInfo> AnalyzeChildLoops(
        List<ILoopOperation> directChildLoops,
        IMethodSymbol method,
        IOperation methodBody,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        ImmutableArray<ISymbol> nextOuter,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> rangesByVar,
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IReadOnlyDictionary<string, int> loopVarCounts,
        IDictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)> loopData,
        IDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var childInfos = ImmutableArray.CreateBuilder<CudaLoopInfo>(directChildLoops.Count);
        foreach (ref var childLoop in CollectionsMarshal.AsSpan(directChildLoops))
        {
            childInfos.Add(AnalyzeLoopRecursive(
                childLoop,
                method,
                methodBody,
                compilation,
                originTracker,
                nextOuter,
                rangesByVar,
                requests,
                loopVarCounts,
                loopData,
                summariesByOp));
        }

        return childInfos.ToImmutable();
    }

    private static void MarkLiveOutScalars(CudaLoopBodySummary summary, ILoopOperation loop, IOperation methodBody)
    {
        foreach (var scalar in summary.Scalars.Values)
        {
            if (scalar.HasWrite && scalar.IsLocalDeclaredOutside)
                scalar.IsLiveOutAfterLoop = IsSymbolReadOutsideLoop(scalar.Symbol, loop, methodBody);
        }
    }

    private static bool IsPureWriteTarget(IOperation reference) =>
        reference.Parent is ISimpleAssignmentOperation assign && ReferenceEquals(assign.Target, reference);

    private static CudaLoopInductionInfo TryGetHeaderInduction(ILoopOperation loop, IMethodSymbol method) =>
        CudaLoopInductionAnalyzer.Analyze(
            loop,
            method,
            new HashSet<ISymbol>(SymbolEqualityComparer.Default),
            [],
            new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default));

    private static ImmutableArray<ISymbol> CollectDescendantInductionVars(ILoopOperation loop, IMethodSymbol method)
    {
        var result = ImmutableArray.CreateBuilder<ISymbol>();
        foreach (var child in loop.Body.DescendantsAndSelf().OfType<ILoopOperation>())
        {
            var ind = TryGetHeaderInduction(child, method);
            if (ind.VariableSymbol is not null)
                result.Add(ind.VariableSymbol);
        }

        return result.ToImmutable();
    }

    private static Dictionary<ISymbol, CudaLoopRangeInfo> BuildRangesByVar(List<ILoopOperation> loops, IMethodSymbol method)
    {
        var map = new Dictionary<ISymbol, CudaLoopRangeInfo>(SymbolEqualityComparer.Default);
        foreach (ref var loop in CollectionsMarshal.AsSpan(loops))
        {
            var ind = TryGetHeaderInduction(loop, method);
            if (ind.VariableSymbol is not null && !map.ContainsKey(ind.VariableSymbol))
                map[ind.VariableSymbol] = new CudaLoopRangeInfo(ind.StartConstant, ind.BoundKind, ind.StepConstant, ind.BoundSymbol);
        }

        return map;
    }

    private static Dictionary<string, int> CountLoopVariableNames(List<ILoopOperation> loops, IMethodSymbol method)
    {
        var counts = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (ref var loop in CollectionsMarshal.AsSpan(loops))
        {
            var name = TryGetHeaderInduction(loop, method).VariableName;
            if (name is not null)
                counts[name] = counts.GetValueOrDefault(name) + 1;
        }

        return counts;
    }

    private static ImmutableArray<CudaLoopOrderRequest> FindDuplicateConflicts(
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IReadOnlyDictionary<string, int> loopVarCounts)
    {
        var conflicts = ImmutableArray.CreateBuilder<CudaLoopOrderRequest>();
        foreach (var request in requests)
        {
            if (loopVarCounts.GetValueOrDefault(request.VariableName) > 1)
                conflicts.Add(request);
        }

        return conflicts.ToImmutable();
    }

    private static CudaLoopOrderRequest? FindRequest(IReadOnlyList<CudaLoopOrderRequest> requests, string? varName)
    {
        if (varName is null)
            return null;
        foreach (var request in requests)
        {
            if (string.Equals(request.VariableName, varName, StringComparison.Ordinal))
                return request;
        }

        return null;
    }

    private static List<ILoopOperation> CollectTopLevelLoops(IOperation root)
    {
        var result = new List<ILoopOperation>();
        CollectTopLevelLoopsRecursive(root, result);
        return result;
    }

    private static void CollectTopLevelLoopsRecursive(IOperation op, List<ILoopOperation> result)
    {
        if (op is ILoopOperation loop)
        {
            result.Add(loop);
            return;
        }

        if (op is IAnonymousFunctionOperation or ILocalFunctionOperation)
            return;

        foreach (var child in op.ChildOperations)
            CollectTopLevelLoopsRecursive(child, result);
    }

    private static ImmutableArray<CudaLoopInfo> FlattenLoops(ImmutableArray<CudaLoopInfo> topLevel)
    {
        var list = ImmutableArray.CreateBuilder<CudaLoopInfo>();
        foreach (var loop in topLevel)
            AddRecursive(loop, list);
        return list.ToImmutable();
    }

    private static void AddRecursive(CudaLoopInfo loop, ImmutableArray<CudaLoopInfo>.Builder list)
    {
        list.Add(loop);
        foreach (var child in loop.ChildLoops)
            AddRecursive(child, list);
    }

    private static IOperation? FindEnclosingBody(IOperation op)
    {
        for (var current = op.Parent; current is not null; current = current.Parent)
        {
            if (current is IBlockOperation { Parent: IMethodBodyOperation or IConstructorBodyOperation or ILocalFunctionOperation })
                return current;
        }

        return null;
    }

    private static ILoopOperation? FindEnclosingLoop(ILoopOperation loop)
    {
        for (var current = loop.Parent; current is not null; current = current.Parent)
        {
            if (current is ILoopOperation outer)
                return outer;
        }

        return null;
    }

    private static CudaLoopAnalysisResult EmptyResult(IMethodSymbol method) =>
        new(method, [], [], [], [], [], NeedsCooperativeKernel: false);
}
