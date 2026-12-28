using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Microsoft.CodeAnalysis.Text;
using RoslynCompilation = Microsoft.CodeAnalysis.Compilation;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Standalone Roslyn <see cref="IOperation"/> analyzer for <c>for</c> and <c>foreach</c> loops.
/// Produces structured verdicts, diagnostics metadata (CS2CUDA052/053/054/062), exception-round
/// classifications, known patterns, rewrites, and nesting/wait information ready for <c>MarkedMethods/</c>.
/// </summary>
internal static class CudaLoopAnalyzer
{
    private static readonly HashSet<ISymbol> EmptySymbols = new(SymbolEqualityComparer.Default);
    private static readonly Dictionary<ISymbol, int> EmptyMutationLines = new(SymbolEqualityComparer.Default);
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
        var targetLine = CudaLoopBodyCollector.GetLine(loop);
        foreach (var info in result.AllLoops)
        {
            if (info.SourceLine == targetLine)
                return info;
        }
        return null;
    }

    public static bool IsSymbolReadOutsideLoop(ISymbol symbol, ILoopOperation loop, IOperation methodBody) =>
        IsSymbolReadOutsideLoop(symbol, loop, methodBody, symbolReadSpans: null);

    internal static bool IsSymbolReadOutsideLoop(
        ISymbol symbol,
        ILoopOperation loop,
        IOperation methodBody,
        IReadOnlyDictionary<ISymbol, List<TextSpan>>? symbolReadSpans)
    {
        var loopSpan = loop.Syntax.Span;
        var enclosingLoop = FindEnclosingLoop(loop);
        if (symbolReadSpans is not null)
        {
            if (!symbolReadSpans.TryGetValue(symbol, out var spans))
                return false;
            var enclosingSpan = enclosingLoop?.Syntax.Span;
            foreach (ref readonly var span in CollectionsMarshal.AsSpan(spans))
            {
                if (loopSpan.Contains(span))
                    continue;
                if (span.Start >= loopSpan.End ||
                    (enclosingSpan.HasValue && enclosingSpan.Value.Contains(span)))
                {
                    return true;
                }
            }
            return false;
        }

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
        var index = BuildMethodIndex(methodBody, method);
        var duplicateConflicts = FindDuplicateConflicts(requests, index.LoopVarCounts);
        var refLocals = CudaLoopBodyCollector.CollectMethodRefLocals(methodBody);
        var helperCache = new CudaLoopHelperInspector.HelperCache(compilation);
        var loopData = new Dictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)>(index.AllLoops.Count);
        var summariesByOp = new Dictionary<ILoopOperation, CudaLoopBodySummary>(index.AllLoops.Count);

        var topLevelInfos = ImmutableArray.CreateBuilder<CudaLoopInfo>(index.TopLevelLoops.Count);
        foreach (ref readonly var topLoop in CollectionsMarshal.AsSpan(index.TopLevelLoops))
        {
            var rawInfo = AnalyzeLoopRecursive(
                topLoop,
                method,
                methodBody,
                compilation,
                originTracker,
                index,
                refLocals,
                helperCache,
                [],
                requests,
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
        var needsCooperativeKernel = AnyRequiresCooperativeWait(allInfos);

        return new CudaLoopAnalysisResult(
            method, topLevel, allInfos, duplicateConflicts, crossLoopRewrites, parallelIntents, needsCooperativeKernel);
    }

    private static bool AnyRequiresCooperativeWait(ImmutableArray<CudaLoopInfo> loops)
    {
        foreach (var info in loops)
        {
            if (info.Nesting.RequiresCooperativeWait)
                return true;
        }
        return false;
    }

    private static CudaLoopInfo AnalyzeLoopRecursive(
        ILoopOperation loop,
        IMethodSymbol method,
        IOperation methodBody,
        RoslynCompilation compilation,
        CudaOriginTracker originTracker,
        MethodAnalysisIndex index,
        CudaLoopBodyCollector.MethodRefLocals refLocals,
        CudaLoopHelperInspector.HelperCache helperCache,
        ImmutableArray<ISymbol> outerInductionVars,
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IDictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)> loopData,
        IDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var headerInduction = index.HeaderInductions[loop];
        var innerVars = CollectDescendantInductionVars(loop, index);
        var scopeVars = outerInductionVars.AddRange(innerVars);

        var summary = CudaLoopBodyCollector.Collect(
            loop, method, compilation, originTracker, headerInduction.VariableSymbol,
            scopeVars, innerVars, refLocals, helperCache);
        MarkLiveOutScalars(summary, loop, methodBody, index.SymbolReadSpans);

        var induction = CudaLoopInductionAnalyzer.Analyze(loop, method, summary.MutatedSymbols, summary.ListMutatedTargets, summary.FirstMutationLine);
        loopData[loop] = (induction, summary);
        summariesByOp[loop] = summary;

        var varName = induction.VariableName;
        var hasDuplicate = varName is not null && index.LoopVarCounts.GetValueOrDefault(varName) > 1;
        var matchingRequest = FindRequest(requests, loop, varName);
        var hasDuplicateConflict = hasDuplicate && matchingRequest is { LoopSyntax: null };
        var requestedOrder = matchingRequest?.Order ?? CudaLoopOrderKind.Default;
        var nextOuter = induction.VariableSymbol is not null ? outerInductionVars.Add(induction.VariableSymbol) : outerInductionVars;

        var childInfos = AnalyzeChildLoops(
            summary.DirectChildLoops, method, methodBody, compilation, originTracker,
            index, refLocals, helperCache, nextOuter, requests, loopData, summariesByOp);

        return EvaluateLoopInfo(
            loop, methodBody, originTracker, outerInductionVars, index,
            induction, summary, requestedOrder, hasDuplicate, hasDuplicateConflict, childInfos);
    }

    private static CudaLoopInfo EvaluateLoopInfo(
        ILoopOperation loop,
        IOperation methodBody,
        CudaOriginTracker originTracker,
        ImmutableArray<ISymbol> outerInductionVars,
        MethodAnalysisIndex index,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        CudaLoopOrderKind requestedOrder,
        bool hasDuplicate,
        bool hasDuplicateConflict,
        ImmutableArray<CudaLoopInfo> childInfos)
    {
        var patterns = CudaLoopPatternAnalyzer.DetectPatterns(loop, induction, summary, isInsideParallelOuterLoop: false);
        var rewrites = CudaLoopPatternAnalyzer.DetectLoopLocalRewrites(
            loop, methodBody, induction, summary, originTracker, index.RangesByVar, index.SymbolReadSpans);
        var dependence = CudaLoopDependenceAnalyzer.Analyze(
            induction,
            summary,
            outerInductionVars,
            index.RangesByVar,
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
        MethodAnalysisIndex index,
        CudaLoopBodyCollector.MethodRefLocals refLocals,
        CudaLoopHelperInspector.HelperCache helperCache,
        ImmutableArray<ISymbol> nextOuter,
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IDictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)> loopData,
        IDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var childInfos = ImmutableArray.CreateBuilder<CudaLoopInfo>(directChildLoops.Count);
        foreach (ref readonly var childLoop in CollectionsMarshal.AsSpan(directChildLoops))
        {
            childInfos.Add(AnalyzeLoopRecursive(
                childLoop,
                method,
                methodBody,
                compilation,
                originTracker,
                index,
                refLocals,
                helperCache,
                nextOuter,
                requests,
                loopData,
                summariesByOp));
        }

        return childInfos.ToImmutable();
    }

    private static void MarkLiveOutScalars(
        CudaLoopBodySummary summary,
        ILoopOperation loop,
        IOperation methodBody,
        IReadOnlyDictionary<ISymbol, List<TextSpan>> symbolReadSpans)
    {
        foreach (var scalar in summary.Scalars.Values)
        {
            if (scalar.HasWrite && scalar.IsLocalDeclaredOutside)
                scalar.IsLiveOutAfterLoop = IsSymbolReadOutsideLoop(scalar.Symbol, loop, methodBody, symbolReadSpans);
        }
    }

    private static bool IsPureWriteTarget(IOperation reference) =>
        reference.Parent is ISimpleAssignmentOperation assign && ReferenceEquals(assign.Target, reference);

    private static CudaLoopInductionInfo TryGetHeaderInduction(ILoopOperation loop, IMethodSymbol method) =>
        CudaLoopInductionAnalyzer.Analyze(loop, method, EmptySymbols, [], EmptyMutationLines);

    private static ImmutableArray<ISymbol> CollectDescendantInductionVars(ILoopOperation loop, MethodAnalysisIndex index)
    {
        var result = ImmutableArray.CreateBuilder<ISymbol>();
        CollectDescendantInductionVarsRecursive(loop, index, result);
        return result.ToImmutable();
    }

    private static void CollectDescendantInductionVarsRecursive(
        ILoopOperation loop,
        MethodAnalysisIndex index,
        ImmutableArray<ISymbol>.Builder result)
    {
        if (!index.NestedLoopsByBody.TryGetValue(loop, out var nested))
            return;

        foreach (ref readonly var child in CollectionsMarshal.AsSpan(nested))
        {
            var ind = index.HeaderInductions[child];
            if (ind.VariableSymbol is not null)
                result.Add(ind.VariableSymbol);
            CollectDescendantInductionVarsRecursive(child, index, result);
        }
    }

    private static MethodAnalysisIndex BuildMethodIndex(IOperation methodBody, IMethodSymbol method)
    {
        var allLoops = new List<ILoopOperation>();
        var topLevelLoops = new List<ILoopOperation>();
        var nestedLoopsByBody = new Dictionary<ILoopOperation, List<ILoopOperation>>();
        var symbolReadSpans = new Dictionary<ISymbol, List<TextSpan>>(SymbolEqualityComparer.Default);
        var activeBodyLoops = new List<ILoopOperation>();

        IndexOperation(
            methodBody,
            inTopLevelSearch: true,
            activeBodyLoops,
            allLoops,
            topLevelLoops,
            nestedLoopsByBody,
            symbolReadSpans);

        var headerInductions = new Dictionary<ILoopOperation, CudaLoopInductionInfo>(allLoops.Count);
        var loopVarCounts = new Dictionary<string, int>(StringComparer.Ordinal);
        var rangesByVar = new Dictionary<ISymbol, CudaLoopRangeInfo>(SymbolEqualityComparer.Default);
        foreach (ref readonly var loop in CollectionsMarshal.AsSpan(allLoops))
        {
            var ind = TryGetHeaderInduction(loop, method);
            headerInductions[loop] = ind;
            if (ind.VariableName is not null)
                loopVarCounts[ind.VariableName] = loopVarCounts.GetValueOrDefault(ind.VariableName) + 1;
            if (ind.VariableSymbol is not null && !rangesByVar.ContainsKey(ind.VariableSymbol))
                rangesByVar[ind.VariableSymbol] = new CudaLoopRangeInfo(ind.StartConstant, ind.BoundKind, ind.StepConstant, ind.BoundSymbol);
        }

        return new MethodAnalysisIndex(
            allLoops,
            topLevelLoops,
            nestedLoopsByBody,
            symbolReadSpans,
            headerInductions,
            loopVarCounts,
            rangesByVar);
    }

    private static void IndexOperation(
        IOperation op,
        bool inTopLevelSearch,
        List<ILoopOperation> activeBodyLoops,
        List<ILoopOperation> allLoops,
        List<ILoopOperation> topLevelLoops,
        Dictionary<ILoopOperation, List<ILoopOperation>> nestedLoopsByBody,
        Dictionary<ISymbol, List<TextSpan>> symbolReadSpans)
    {
        if (op is ILocalReferenceOperation localRef && !IsPureWriteTarget(op))
            AddSymbolReadSpan(symbolReadSpans, localRef.Local, op.Syntax.Span);
        else if (op is IParameterReferenceOperation paramRef && !IsPureWriteTarget(op))
            AddSymbolReadSpan(symbolReadSpans, paramRef.Parameter, op.Syntax.Span);

        if (op is ILoopOperation loop)
        {
            allLoops.Add(loop);
            if (inTopLevelSearch)
                topLevelLoops.Add(loop);
            if (activeBodyLoops.Count > 0)
            {
                var parentLoop = activeBodyLoops[^1];
                if (!nestedLoopsByBody.TryGetValue(parentLoop, out var list))
                {
                    list = [];
                    nestedLoopsByBody[parentLoop] = list;
                }
                list.Add(loop);
            }

            foreach (var child in loop.ChildOperations)
            {
                var isBody = ReferenceEquals(child, loop.Body);
                if (isBody)
                    activeBodyLoops.Add(loop);
                IndexOperation(child, inTopLevelSearch: false, activeBodyLoops, allLoops, topLevelLoops, nestedLoopsByBody, symbolReadSpans);
                if (isBody)
                    activeBodyLoops.RemoveAt(activeBodyLoops.Count - 1);
            }
            return;
        }

        var nextTopLevel = inTopLevelSearch && op is not (IAnonymousFunctionOperation or ILocalFunctionOperation);
        foreach (var child in op.ChildOperations)
            IndexOperation(child, nextTopLevel, activeBodyLoops, allLoops, topLevelLoops, nestedLoopsByBody, symbolReadSpans);
    }

    private static void AddSymbolReadSpan(
        Dictionary<ISymbol, List<TextSpan>> symbolReadSpans,
        ISymbol symbol,
        TextSpan span)
    {
        if (!symbolReadSpans.TryGetValue(symbol, out var spans))
        {
            spans = [];
            symbolReadSpans[symbol] = spans;
        }
        spans.Add(span);
    }

    private sealed record MethodAnalysisIndex(
        List<ILoopOperation> AllLoops,
        List<ILoopOperation> TopLevelLoops,
        Dictionary<ILoopOperation, List<ILoopOperation>> NestedLoopsByBody,
        Dictionary<ISymbol, List<TextSpan>> SymbolReadSpans,
        Dictionary<ILoopOperation, CudaLoopInductionInfo> HeaderInductions,
        Dictionary<string, int> LoopVarCounts,
        Dictionary<ISymbol, CudaLoopRangeInfo> RangesByVar);

    private static ImmutableArray<CudaLoopOrderRequest> FindDuplicateConflicts(
        IReadOnlyList<CudaLoopOrderRequest> requests,
        IReadOnlyDictionary<string, int> loopVarCounts)
    {
        var conflicts = ImmutableArray.CreateBuilder<CudaLoopOrderRequest>();
        foreach (var request in requests)
        {
            if (request.LoopSyntax is null && loopVarCounts.GetValueOrDefault(request.VariableName) > 1)
                conflicts.Add(request);
        }

        return conflicts.ToImmutable();
    }

    private static CudaLoopOrderRequest? FindRequest(IReadOnlyList<CudaLoopOrderRequest> requests, ILoopOperation loop, string? varName)
    {
        foreach (var request in requests)
        {
            if (request.LoopSyntax is not null && ReferenceEquals(request.LoopSyntax, loop.Syntax))
                return request;
        }
        if (varName is null)
            return null;
        foreach (var request in requests)
        {
            if (request.LoopSyntax is null && string.Equals(request.VariableName, varName, StringComparison.Ordinal))
                return request;
        }

        return null;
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
