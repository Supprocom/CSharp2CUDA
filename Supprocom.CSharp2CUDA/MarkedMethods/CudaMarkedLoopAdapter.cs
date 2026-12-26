using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Bridges <see cref="CudaLoopAnalyzer"/> (single source of truth for loop verdicts, nesting,
/// exception rounds, and <c>[CudaLoop]</c> diagnostics) into <c>MarkedMethods/</c>.
/// </summary>
internal static class CudaMarkedLoopAdapter
{
    public static void Analyze(MarkedMethodPlan method, MarkedContext context)
    {
        if (method.Syntax.Body is null && method.Syntax.ExpressionBody is null)
            return;

        var requests = method.LoopOrders
            .Select(static kvp => new CudaLoopOrderRequest(
                kvp.Key,
                kvp.Value == CudaLoopOrder.Any ? CudaLoopOrderKind.Any : CudaLoopOrderKind.AsWritten))
            .ToList();

        var result = CudaLoopAnalyzer.AnalyzeMethod(method.Symbol, method.Model, requests);
        method.LoopAnalysis = result;

        foreach (var conflict in result.DuplicateVariableNameConflicts)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                method.Syntax.Identifier.GetLocation(),
                $"duplicate loop variable '{conflict.VariableName}' referenced by [CudaLoop]"));
        }

        if (method.Syntax.Body is { } body)
            MapLoopsToSyntax(body, result, method);

        foreach (var loop in result.AllLoops)
        {
            EmitLoopDiagnostic(loop, method, context);
            if (IsParallelMode(loop.ExecutionMode))
                method.HasParallelLoops = true;
            if (loop.ExceptionRound is CudaExceptionRoundKind.OneRoundNonEscapingWrites or CudaExceptionRoundKind.TwoRoundDataDependent)
            {
                method.UsesError = true;
                method.UsesMinError = true;
                context.UsesMinError = true;
            }
            if (loop.ExceptionRound is CudaExceptionRoundKind.TwoRoundDataDependent)
            {
                method.NeedsCooperativeKernel = true;
                method.UsesWait = true;
                context.NeedsCooperativeKernel = true;
                context.UsesWait = true;
            }
            if (loop.ExceptionRound is CudaExceptionRoundKind.LimitComputable)
            {
                method.UsesError = true;
            }
        }

        if (result.NeedsCooperativeKernel)
        {
            method.NeedsCooperativeKernel = true;
            method.UsesWait = true;
            context.NeedsCooperativeKernel = true;
            context.UsesWait = true;
        }
    }

    public static bool IsParallelMode(CudaLoopExecutionMode mode) =>
        mode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;

    private static void MapLoopsToSyntax(BlockSyntax body, CudaLoopAnalysisResult result, MarkedMethodPlan method)
    {
        var byLine = new Dictionary<int, List<CudaLoopInfo>>();
        foreach (var info in result.AllLoops)
        {
            if (!byLine.TryGetValue(info.SourceLine, out var list))
            {
                list = [];
                byLine[info.SourceLine] = list;
            }
            list.Add(info);
        }

        foreach (var stmt in body.DescendantNodes().OfType<StatementSyntax>())
        {
            if (stmt is not (ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax))
                continue;
            var line = stmt.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            if (byLine.TryGetValue(line, out var matches) && matches.Count > 0)
            {
                method.LoopsBySyntax[stmt] = matches[0];
                if (matches.Count > 1)
                    matches.RemoveAt(0);
            }
        }
    }

    private static void EmitLoopDiagnostic(CudaLoopInfo loop, MarkedMethodPlan method, MarkedContext context)
    {
        var location = FindLoopLocation(method, loop.SourceLine);
        var varName = loop.Induction.VariableName ?? "loop";
        var primary = loop.Reasons.FirstOrDefault(r => r.VerdictContribution == loop.Verdict) ?? loop.Reasons.FirstOrDefault();
        var symbolName = primary?.SymbolNames.FirstOrDefault() ?? primary?.Message ?? varName;
        var reasonText = primary?.Message ?? "the loop steps cannot be proven independent";
        var depLine = primary?.SourceLine > 0 ? primary.SourceLine : loop.SourceLine;

        switch (loop.DiagnosticKind)
        {
            case CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.LoopNotProvenIndependent,
                    location,
                    varName,
                    reasonText));
                break;

            case CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.LoopCarriedDependency,
                    location,
                    varName,
                    symbolName,
                    depLine));
                break;

            case CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.LoopOrderAnyConflict,
                    location,
                    symbolName,
                    depLine,
                    varName));
                break;

            case CudaLoopDiagnosticKind.DuplicateLoopVariableConflict:
                context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    location,
                    $"duplicate loop variable '{varName}' referenced by [CudaLoop]"));
                break;
        }
    }

    private static Location FindLoopLocation(MarkedMethodPlan method, int line)
    {
        foreach (var (syntax, info) in method.LoopsBySyntax)
        {
            if (info.SourceLine == line)
                return syntax.GetLocation();
        }
        return method.Syntax.Identifier.GetLocation();
    }
}
