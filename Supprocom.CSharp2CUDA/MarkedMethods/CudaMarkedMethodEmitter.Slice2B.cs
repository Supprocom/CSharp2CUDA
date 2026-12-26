using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    private sealed record TryFrame(
        string CatchLabel,
        string FinallyLabel,
        string ErrorVar,
        string? ReturnValueVar,
        string HasReturnVar);

    private void ResolveCatchPlaceholders()
    {
        if (context.PendingCatches.Count == 0)
            return;

        var replacements = new List<(string Placeholder, string Expr)>(context.PendingCatches.Count);
        foreach (ref readonly var pending in CollectionsMarshal.AsSpan(context.PendingCatches))
        {
            var matching = context.Errors
                .Where(e => IsExceptionAssignableTo(e.ExceptionName, pending.CaughtFullName, pending.CaughtName))
                .Select(e => $"{pending.ErrorVar} == {e.Code}")
                .ToList();
            replacements.Add((pending.Placeholder, matching.Count > 0 ? string.Join(" || ", matching) : "false"));
        }

        foreach (var method in context.Methods.Values)
        {
            var body = method.RenderedBody;
            foreach (ref readonly var rep in CollectionsMarshal.AsSpan(replacements))
                body = body.Replace(rep.Placeholder, rep.Expr, StringComparison.Ordinal);
            method.RenderedBody = body;
        }
    }

    private static bool IsExceptionAssignableTo(string thrownName, string caughtFullName, string caughtName)
    {
        if (string.Equals(caughtFullName, "System.Exception", StringComparison.Ordinal) ||
            string.Equals(caughtName, "Exception", StringComparison.Ordinal))
        {
            return true;
        }
        var current = thrownName;
        while (current is not null)
        {
            if (string.Equals(current, caughtName, StringComparison.Ordinal) ||
                string.Equals($"System.{current}", caughtFullName, StringComparison.Ordinal))
            {
                return true;
            }
            current = GetStandardExceptionBase(current);
        }
        return false;
    }

    private static string? GetStandardExceptionBase(string name) => name switch
    {
        "ArgumentNullException" or "ArgumentOutOfRangeException" => "ArgumentException",
        "DivideByZeroException" or "OverflowException" => "ArithmeticException",
        "ArgumentException" or "ArithmeticException" or "IndexOutOfRangeException" or
            "OutOfMemoryException" or "InvalidOperationException" or "NullReferenceException" or
            "NotSupportedException" or "FormatException" => "SystemException",
        "SystemException" => "Exception",
        _ => null
    };

    private void EmitParallelOrStructuredFor(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (loopInfo.ExecutionMode is CudaLoopExecutionMode.SequentialQuiet or CudaLoopExecutionMode.SequentialWithFinding)
        {
            if (state.Method.HasParallelLoops && !loopInfo.Nesting.IsInsideParallelOuterLoop && !loopInfo.Nesting.RequiresCooperativeWait)
            {
                EmitThreadZeroFallback(forStmt, state, indent);
                return;
            }
            EmitPlainForStatement(forStmt, state, indent);
            return;
        }

        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.SequentialRequired)
        {
            EmitThreadZeroFallback(forStmt, state, indent);
            return;
        }

        var waited = loopInfo.Nesting.CollapsibleChain.Length >= 2 &&
                     CudaMarkedLoopAdapter.TryGetCollapsibleInnerFor(forStmt, out var innerFor)
            ? EmitCollapsedParallelFor(forStmt, innerFor, loopInfo, state, indent)
            : EmitSingleParallelFor(forStmt, loopInfo, state, indent);

        if (!waited && state.Method.NeedsCooperativeKernel && !loopInfo.Nesting.IsInsideParallelOuterLoop)
            state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitThreadZeroFallback(ForStatementSyntax forStmt, EmitState state, string indent)
    {
        if (state.InsideThreadZeroFallback)
        {
            EmitPlainForStatement(forStmt, state, indent);
            return;
        }
        var isCoop = state.Method.NeedsCooperativeKernel;
        var exitLabel = isCoop ? state.NextTemp("c2c_t0_end") : null;
        var needsRet = isCoop && !state.Method.IsEntryPoint && state.Method.ReturnKind != MarkedReturnKind.Void;
        var retVar = needsRet ? state.NextTemp("c2c_t0_ret") : null;
        var hasRetVar = isCoop ? state.NextTemp("c2c_t0_has_ret") : null;
        if (retVar is not null)
            state.Body.Append(indent).Append(FormatType(state.Method.Symbol.ReturnType)).Append(' ').Append(retVar).Append(" = {};").Append(nl);
        if (hasRetVar is not null)
            state.Body.Append(indent).Append("bool ").Append(hasRetVar).Append(" = false;").Append(nl);

        var prevInside = state.InsideThreadZeroFallback;
        var prevLabel = state.ThreadZeroExitLabel;
        var prevRet = state.ThreadZeroReturnValueVar;
        var prevHasRet = state.ThreadZeroHasReturnVar;
        state.InsideThreadZeroFallback = true;
        state.ThreadZeroExitLabel = exitLabel;
        state.ThreadZeroReturnValueVar = retVar;
        state.ThreadZeroHasReturnVar = hasRetVar;

        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        EmitPlainForStatement(forStmt, state, indent + "    ");
        if (exitLabel is not null)
            state.Body.Append(indent).Append("    ").Append(exitLabel).Append(": ;").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);

        state.InsideThreadZeroFallback = prevInside;
        state.ThreadZeroExitLabel = prevLabel;
        state.ThreadZeroReturnValueVar = prevRet;
        state.ThreadZeroHasReturnVar = prevHasRet;
        if (isCoop)
            EmitThreadZeroExit(retVar, hasRetVar!, state, indent);
    }

    private void EmitThreadZeroExit(string? retVar, string hasRetVar, EmitState state, string indent)
    {
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        if (state.Method.UsesError)
            EmitErrorExitIfSet(state, indent);
        if (state.TryFrames.Count > 0)
        {
            var outer = state.TryFrames.Peek();
            state.Body.Append(indent).Append("if (").Append(hasRetVar).Append(") { ");
            if (retVar is not null)
                state.Body.Append(outer.ReturnValueVar).Append(" = ").Append(retVar).Append("; ");
            state.Body.Append(outer.HasReturnVar).Append(" = true; goto ").Append(outer.FinallyLabel).Append("; }").Append(nl);
            return;
        }
        state.Body.Append(indent).Append("if (").Append(hasRetVar).Append(") ");
        if (retVar is not null)
            state.Body.Append("return ").Append(retVar).Append(';').Append(nl);
        else
            state.Body.Append("return;").Append(nl);
    }

    private bool EmitSingleParallelFor(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (!TryExtractCanonicalBounds(forStmt, loopInfo, state, out var loopSym, out var varName, out var startExpr, out var endExpr, out var stepExpr))
        {
            EmitThreadZeroFallback(forStmt, state, indent);
            return true;
        }

        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.LimitComputable)
        {
            if (state.BranchDepth == 0 &&
                TryCollectZeroOffsetUnitStep1DArrays(forStmt.Statement, loopSym, varName, stepExpr, state, out var lengthExprs))
            {
                EmitLimitComputableParallelFor(forStmt, loopInfo, loopSym, varName, startExpr, endExpr, stepExpr, lengthExprs, state, indent);
                return false;
            }
            return EmitTwoRoundParallelFor(forStmt, loopSym, varName, startExpr, endExpr, stepExpr, state, indent);
        }
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites)
            return EmitOneRoundParallelFor(forStmt, loopSym, varName, startExpr, endExpr, stepExpr, state, indent);
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.TwoRoundDataDependent)
            return EmitTwoRoundParallelFor(forStmt, loopSym, varName, startExpr, endExpr, stepExpr, state, indent);

        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, state.NextTemp("c2c_step"), startExpr, endExpr, stepExpr, state, indent);
        return false;
    }

    private bool EmitOneRoundParallelFor(
        ForStatementSyntax forStmt,
        ILocalSymbol? loopSym,
        string varName,
        string startExpr,
        string endExpr,
        string stepExpr,
        EmitState state,
        string indent)
    {
        if (state.BranchDepth > 0 || CudaMarkedLoopAdapter.BodyRequiresThreadZeroFallback(forStmt.Statement, state.Method, context))
        {
            EmitThreadZeroFallback(forStmt, state, indent);
            return true;
        }
        var stepVar = state.NextTemp("c2c_step");
        var emitVar = loopSym is not null ? state.RegisterLocal(loopSym) : varName;
        EmitMinErrorPreamble(state, indent);
        state.InOneRoundMinError = true;
        state.StepExpr = stepVar;
        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, endExpr, stepExpr, state, indent);
        state.InOneRoundMinError = false;
        state.StepExpr = "0";
        EmitDecodeMinStep(state, indent);
        EmitSingleWinningStepCapture(forStmt.Statement, emitVar, state, indent);
        EmitMinErrorPostamble(state, indent);
        return true;
    }

    private bool EmitTwoRoundParallelFor(
        ForStatementSyntax forStmt,
        ILocalSymbol? loopSym,
        string varName,
        string startExpr,
        string endExpr,
        string stepExpr,
        EmitState state,
        string indent)
    {
        if (state.BranchDepth > 0 || CudaMarkedLoopAdapter.BodyRequiresThreadZeroFallback(forStmt.Statement, state.Method, context))
        {
            EmitThreadZeroFallback(forStmt, state, indent);
            return true;
        }

        var stepVar1 = state.NextTemp("c2c_step");
        var stepVar2 = state.NextTemp("c2c_step");
        var emitVar = loopSym is not null ? state.RegisterLocal(loopSym) : varName;
        EmitMinErrorPreamble(state, indent);
        state.InDryRun = true;
        state.StepExpr = stepVar1;
        state.Body.Append(indent).Append("/* Phase 1: agree on earliest failing step */").Append(nl);
        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar1, startExpr, endExpr, stepExpr, state, indent);
        state.InDryRun = false;
        EmitDecodeMinStep(state, indent);
        state.InPhaseTwoWrite = true;
        state.StepExpr = stepVar2;
        state.Body.Append(indent).Append("/* Phase 2: execute writes strictly before earliest failing step */").Append(nl);
        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar2, startExpr, endExpr, stepExpr, state, indent, guardWithMinStep: true);
        state.InPhaseTwoWrite = false;
        state.StepExpr = "0";
        EmitSingleWinningStepCapture(forStmt.Statement, emitVar, state, indent);
        EmitMinErrorPostamble(state, indent);
        return true;
    }

    private void EmitSingleWinningStepCapture(StatementSyntax body, string emitVar, EmitState state, string indent)
    {
        var capLabel = state.NextTemp("c2c_cap_end");
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr && error->has_min_step != 0)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitVar).Append(" = (int)error->step;").Append(nl);
        var prevCap = state.InCaptureWinningError;
        var prevLabel = state.CaptureExitLabel;
        var prevStep = state.StepExpr;
        state.InCaptureWinningError = true;
        state.CaptureExitLabel = capLabel;
        state.StepExpr = "error->step";
        EmitStatement(body, state, indent + "    ");
        state.InCaptureWinningError = prevCap;
        state.CaptureExitLabel = prevLabel;
        state.StepExpr = prevStep;
        state.Body.Append(indent).Append("    ").Append(capLabel).Append(": ;").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private bool EmitCollapsedParallelFor(
        ForStatementSyntax outerFor,
        ForStatementSyntax innerFor,
        CudaLoopInfo outerInfo,
        EmitState state,
        string indent)
    {
        var innerInfo = state.Method.LoopsBySyntax.TryGetValue(innerFor, out var found) ? found : null;
        if (innerInfo is null ||
            !TryExtractCanonicalBounds(outerFor, outerInfo, state, out var outerSym, out var outerVar, out var outerStart, out var outerEnd, out var outerStep) ||
            !TryExtractCanonicalBounds(innerFor, innerInfo, state, out var innerSym, out var innerVar, out var innerStart, out var innerEnd, out var innerStep))
        {
            return EmitSingleParallelFor(outerFor, outerInfo, state, indent);
        }

        var isTwoRound = outerInfo.ExceptionRound is CudaExceptionRoundKind.TwoRoundDataDependent or CudaExceptionRoundKind.LimitComputable ||
                         innerInfo.ExceptionRound is CudaExceptionRoundKind.TwoRoundDataDependent or CudaExceptionRoundKind.LimitComputable;
        var isOneRound = !isTwoRound &&
                         (outerInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites ||
                          innerInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites);

        if ((isTwoRound || isOneRound) &&
            (state.BranchDepth > 0 || CudaMarkedLoopAdapter.BodyRequiresThreadZeroFallback(innerFor.Statement, state.Method, context)))
        {
            EmitThreadZeroFallback(outerFor, state, indent);
            return true;
        }

        var nOuter = AppendCollapsedAxisCount(outerStart, outerEnd, outerStep, "c2c_n0", state, indent);
        var nInner = AppendCollapsedAxisCount(innerStart, innerEnd, innerStep, "c2c_n1", state, indent);
        var total = state.NextTemp("c2c_total");
        state.Body.Append(indent).Append("long long ").Append(total).Append(" = (").Append(nOuter).Append(" > 0 && ").Append(nInner).Append(" > 0) ? (").Append(nOuter).Append(" * ").Append(nInner).Append(") : 0LL;").Append(nl);
        var emitOuter = outerSym is not null ? state.RegisterLocal(outerSym) : outerVar;
        var emitInner = innerSym is not null ? state.RegisterLocal(innerSym) : innerVar;

        if (isTwoRound)
            return EmitCollapsedTwoRound(innerFor.Statement, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, state, indent);
        if (isOneRound)
            return EmitCollapsedOneRound(innerFor.Statement, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, state, indent);

        EmitCollapsedLoopPass(innerFor.Statement, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, state.NextTemp("c2c_step"), state, indent, guardWithMinStep: false);
        return false;
    }

    private bool EmitCollapsedOneRound(
        StatementSyntax body,
        string emitOuter,
        string emitInner,
        string outerStart,
        string outerStep,
        string innerStart,
        string innerStep,
        string nInner,
        string total,
        EmitState state,
        string indent)
    {
        var stepVar = state.NextTemp("c2c_step");
        EmitMinErrorPreamble(state, indent);
        state.InOneRoundMinError = true;
        state.StepExpr = stepVar;
        EmitCollapsedLoopPass(body, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, stepVar, state, indent, guardWithMinStep: false);
        state.InOneRoundMinError = false;
        state.StepExpr = "0";
        EmitDecodeMinStep(state, indent);
        EmitCollapsedWinningStepCapture(body, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, state, indent);
        EmitMinErrorPostamble(state, indent);
        return true;
    }

    private bool EmitCollapsedTwoRound(
        StatementSyntax body,
        string emitOuter,
        string emitInner,
        string outerStart,
        string outerStep,
        string innerStart,
        string innerStep,
        string nInner,
        string total,
        EmitState state,
        string indent)
    {
        var stepVar1 = state.NextTemp("c2c_step");
        var stepVar2 = state.NextTemp("c2c_step");
        EmitMinErrorPreamble(state, indent);
        state.InDryRun = true;
        state.StepExpr = stepVar1;
        state.Body.Append(indent).Append("/* Phase 1: agree on earliest failing step */").Append(nl);
        EmitCollapsedLoopPass(body, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, stepVar1, state, indent, guardWithMinStep: false);
        state.InDryRun = false;
        EmitDecodeMinStep(state, indent);
        state.InPhaseTwoWrite = true;
        state.StepExpr = stepVar2;
        state.Body.Append(indent).Append("/* Phase 2: execute writes strictly before earliest failing step */").Append(nl);
        EmitCollapsedLoopPass(body, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, total, stepVar2, state, indent, guardWithMinStep: true);
        state.InPhaseTwoWrite = false;
        state.StepExpr = "0";
        EmitCollapsedWinningStepCapture(body, emitOuter, emitInner, outerStart, outerStep, innerStart, innerStep, nInner, state, indent);
        EmitMinErrorPostamble(state, indent);
        return true;
    }

    private void EmitCollapsedWinningStepCapture(
        StatementSyntax body,
        string emitOuter,
        string emitInner,
        string outerStart,
        string outerStep,
        string innerStart,
        string innerStep,
        string nInner,
        EmitState state,
        string indent)
    {
        var capLabel = state.NextTemp("c2c_cap_end");
        var outerIdx = FormatCollapsedOuterIndex("error->step", nInner, outerStep);
        var innerIdx = FormatCollapsedInnerIndex("error->step", nInner, innerStep);
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr && error->has_min_step != 0)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitOuter).Append(" = (int)((long long)(").Append(outerStart).Append(") + ").Append(outerIdx).Append(");").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitInner).Append(" = (int)((long long)(").Append(innerStart).Append(") + ").Append(innerIdx).Append(");").Append(nl);
        var prevCap = state.InCaptureWinningError;
        var prevLabel = state.CaptureExitLabel;
        var prevStep = state.StepExpr;
        state.InCaptureWinningError = true;
        state.CaptureExitLabel = capLabel;
        state.StepExpr = "error->step";
        EmitStatement(body, state, indent + "    ");
        state.InCaptureWinningError = prevCap;
        state.CaptureExitLabel = prevLabel;
        state.StepExpr = prevStep;
        state.Body.Append(indent).Append("    ").Append(capLabel).Append(": ;").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private string AppendCollapsedAxisCount(string start, string end, string step, string prefix, EmitState state, string indent)
    {
        var nVar = state.NextTemp(prefix);
        if (string.Equals(step, "1", StringComparison.Ordinal))
        {
            state.Body.Append(indent).Append("long long ").Append(nVar).Append(" = (long long)(").Append(end).Append(") - (long long)(").Append(start).Append(");").Append(nl);
            return nVar;
        }
        var dVar = state.NextTemp(prefix + "_span");
        state.Body.Append(indent).Append("long long ").Append(dVar).Append(" = (long long)(").Append(end).Append(") - (long long)(").Append(start).Append(");").Append(nl);
        state.Body.Append(indent).Append("long long ").Append(nVar).Append(" = (").Append(dVar).Append(" > 0) ? ((").Append(dVar).Append(" + (long long)(").Append(step).Append(") - 1LL) / (long long)(").Append(step).Append(")) : 0LL;").Append(nl);
        return nVar;
    }

    private static string FormatCollapsedOuterIndex(string stepVar, string nInner, string outerStep) =>
        string.Equals(outerStep, "1", StringComparison.Ordinal)
            ? $"({stepVar} / {nInner})"
            : $"(({stepVar} / {nInner}) * (long long)({outerStep}))";

    private static string FormatCollapsedInnerIndex(string stepVar, string nInner, string innerStep) =>
        string.Equals(innerStep, "1", StringComparison.Ordinal)
            ? $"({stepVar} % {nInner})"
            : $"(({stepVar} % {nInner}) * (long long)({innerStep}))";

    private void EmitCollapsedLoopPass(
        StatementSyntax body,
        string emitOuter,
        string emitInner,
        string outerStart,
        string outerStep,
        string innerStart,
        string innerStep,
        string nInner,
        string total,
        string stepVar,
        EmitState state,
        string indent,
        bool guardWithMinStep)
    {
        var outerIdx = FormatCollapsedOuterIndex(stepVar, nInner, outerStep);
        var innerIdx = FormatCollapsedInnerIndex(stepVar, nInner, innerStep);
        state.Body.Append(indent).Append("for (long long ").Append(stepVar).Append(" = csharp2cuda_thread(); ").Append(stepVar).Append(" < ").Append(total).Append("; ").Append(stepVar).Append(" += csharp2cuda_threads())").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        if (guardWithMinStep)
            state.Body.Append(indent).Append("    if (error != nullptr && error->has_min_step != 0 && ").Append(stepVar).Append(" >= error->step) continue;").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitOuter).Append(" = (int)((long long)(").Append(outerStart).Append(") + ").Append(outerIdx).Append(");").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitInner).Append(" = (int)((long long)(").Append(innerStart).Append(") + ").Append(innerIdx).Append(");").Append(nl);
        var prevParallel = state.InParallelBody;
        state.InParallelBody = true;
        state.ControlDepth++;
        EmitStatement(body, state, indent + "    ");
        state.ControlDepth--;
        state.InParallelBody = prevParallel;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private void EmitLimitComputableParallelFor(
        ForStatementSyntax forStmt,
        CudaLoopInfo loopInfo,
        ILocalSymbol? loopSym,
        string varName,
        string startExpr,
        string endExpr,
        string stepExpr,
        List<string> lengthExprs,
        EmitState state,
        string indent)
    {
        var startTemp = state.NextTemp("c2c_start");
        var execEnd = state.NextTemp("c2c_exec_end");
        var failCode = context.RegisterError("IndexOutOfRangeException", loopInfo.SourceLine, "Index was outside the bounds of the array.");
        var failFlag = state.NextTemp("c2c_has_fail");
        var failStep = state.NextTemp("c2c_fail_step");
        state.Body.Append(indent).Append("long long ").Append(startTemp).Append(" = (long long)(").Append(startExpr).Append(");").Append(nl);
        state.Body.Append(indent).Append("long long ").Append(execEnd).Append(" = (long long)(").Append(endExpr).Append(");").Append(nl);
        state.Body.Append(indent).Append("bool ").Append(failFlag).Append(" = false;").Append(nl);
        state.Body.Append(indent).Append("long long ").Append(failStep).Append(" = 0;").Append(nl);

        foreach (ref readonly var lenExpr in CollectionsMarshal.AsSpan(lengthExprs))
        {
            state.Body.Append(indent).Append("if (").Append(startTemp).Append(" < ").Append(execEnd).Append(" && (long long)(").Append(lenExpr).Append(") < ").Append(execEnd).Append(") { long long c2c_lim = (long long)(").Append(lenExpr).Append("); ").Append(execEnd).Append(" = c2c_lim < ").Append(startTemp).Append(" ? ").Append(startTemp).Append(" : c2c_lim; ").Append(failStep).Append(" = ").Append(execEnd).Append("; ").Append(failFlag).Append(" = true; }").Append(nl);
        }
        state.Body.Append(indent).Append("if (").Append(startTemp).Append(" < 0 && ").Append(startTemp).Append(" < ").Append(execEnd).Append(") { ").Append(execEnd).Append(" = ").Append(startTemp).Append("; ").Append(failStep).Append(" = ").Append(startTemp).Append("; ").Append(failFlag).Append(" = true; }").Append(nl);

        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, state.NextTemp("c2c_step"), startTemp, execEnd, stepExpr, state, indent);
        if (state.Method.NeedsCooperativeKernel)
            state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        var prevStep = state.StepExpr;
        state.StepExpr = failStep;
        state.Body.Append(indent).Append("if (").Append(failFlag).Append(") ").Append(BuildErrorActionStatement(state, failCode)).Append(nl);
        state.StepExpr = prevStep;
    }

    private bool TryCollectZeroOffsetUnitStep1DArrays(
        StatementSyntax body,
        ILocalSymbol? loopSym,
        string varName,
        string stepExpr,
        EmitState state,
        out List<string> lengthExprs)
    {
        lengthExprs = [];
        if (!string.Equals(stepExpr, "1", StringComparison.Ordinal))
            return false;
        if (CudaMarkedLoopAdapter.BodyMayThrowOutsideUnitArrayBounds(body, state.Method.Model))
            return false;

        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var access in body.DescendantNodes().OfType<ElementAccessExpressionSyntax>())
        {
            if (CudaMarkedLoopAdapter.HasConditionalAncestor(access, body) || access.ArgumentList.Arguments.Count != 1)
                return false;
            if (UnwrapParens(access.Expression) is not IdentifierNameSyntax id)
                return false;
            if (state.Method.Model.GetTypeInfo(id).Type is not IArrayTypeSymbol { Rank: 1 })
                return false;
            if (UnwrapParens(access.ArgumentList.Arguments[0].Expression) is not IdentifierNameSyntax idxId)
                return false;
            var idxSym = state.Method.Model.GetSymbolInfo(idxId).Symbol;
            var matchesLoop = loopSym is not null
                ? SymbolEqualityComparer.Default.Equals(idxSym, loopSym)
                : string.Equals(idxId.Identifier.ValueText, varName, StringComparison.Ordinal);
            if (!matchesLoop || !TryResolveArrayLengthExpr(id, state, out var lenExpr))
                return false;
            if (seen.Add(lenExpr))
                lengthExprs.Add(lenExpr);
        }
        return lengthExprs.Count > 0;
    }

    private static ExpressionSyntax UnwrapParens(ExpressionSyntax expr)
    {
        while (expr is ParenthesizedExpressionSyntax paren)
            expr = paren.Expression;
        return expr;
    }

    private bool TryResolveArrayLengthExpr(IdentifierNameSyntax id, EmitState state, out string lengthExpr)
    {
        var sym = state.Method.Model.GetSymbolInfo(id).Symbol;
        if (sym is not null && state.LengthNames.TryGetValue(sym, out var localLen))
        {
            lengthExpr = localLen;
            return true;
        }
        if (sym is IParameterSymbol paramSym)
        {
            var mapped = state.Method.Parameters.FirstOrDefault(p => SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym));
            if (mapped is { Kind: MarkedParamKind.ReadOnlySequence or MarkedParamKind.WritableSequence })
            {
                lengthExpr = $"{mapped.Name}_length";
                return true;
            }
        }
        if (sym is IFieldSymbol { IsStatic: true } field &&
            context.Statics.TryGetValue(field, out var staticEntry) &&
            staticEntry.IsArray)
        {
            lengthExpr = staticEntry.Kind == MarkedStaticKind.LiteralDeviceConst
                ? staticEntry.Length.ToString(System.Globalization.CultureInfo.InvariantCulture)
                : $"{staticEntry.CudaName}_length";
            return true;
        }
        lengthExpr = string.Empty;
        return false;
    }

    private void EmitMinErrorPreamble(EmitState state, string indent)
    {
        EmitErrorExitIfSet(state, indent);
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr) { error->min_step_key = ~0ull; error->has_min_step = 0; }").Append(nl);
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitDecodeMinStep(EmitState state, string indent)
    {
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr && error->has_min_step != 0) error->step = (long long)(error->min_step_key ^ 0x8000000000000000ull);").Append(nl);
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitMinErrorPostamble(EmitState state, string indent)
    {
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr) { error->min_step_key = ~0ull; error->has_min_step = 0; }").Append(nl);
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        EmitErrorExitIfSet(state, indent);
    }

    private void EmitErrorExitIfSet(EmitState state, string indent)
    {
        if (state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) { ").Append(frame.ErrorVar).Append(" = error->code; goto ").Append(frame.CatchLabel).Append("; }").Append(nl);
            return;
        }
        if (state.ThreadZeroExitLabel is { } t0Label && state.Method.NeedsCooperativeKernel)
        {
            state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) goto ").Append(t0Label).Append(';').Append(nl);
            return;
        }
        state.Body.Append(indent).Append("if (error != nullptr && error->code != 0) return;").Append(nl);
    }

    private void EmitThreadStridedLoop(
        StatementSyntax body,
        ILocalSymbol? loopSym,
        string varName,
        string stepVar,
        string startExpr,
        string endExpr,
        string stepExpr,
        EmitState state,
        string indent,
        bool guardWithMinStep = false)
    {
        var emitVar = loopSym is not null ? state.RegisterLocal(loopSym) : varName;
        var stride = string.Equals(stepExpr, "1", StringComparison.Ordinal)
            ? "csharp2cuda_threads()"
            : $"(csharp2cuda_threads() * ({stepExpr}))";
        var startOff = string.Equals(stepExpr, "1", StringComparison.Ordinal)
            ? "csharp2cuda_thread()"
            : $"(csharp2cuda_thread() * ({stepExpr}))";

        state.Body.Append(indent).Append("for (long long ").Append(stepVar).Append(" = (long long)(").Append(startExpr).Append(") + ").Append(startOff).Append("; ").Append(stepVar).Append(" < (long long)(").Append(endExpr).Append("); ").Append(stepVar).Append(" += ").Append(stride).Append(')').Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        if (guardWithMinStep)
            state.Body.Append(indent).Append("    if (error != nullptr && error->has_min_step != 0 && ").Append(stepVar).Append(" >= error->step) continue;").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitVar).Append(" = (int)").Append(stepVar).Append(';').Append(nl);
        var prevParallel = state.InParallelBody;
        state.InParallelBody = true;
        state.ControlDepth++;
        EmitStatement(body, state, indent + "    ");
        state.ControlDepth--;
        state.InParallelBody = prevParallel;
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private bool TryExtractCanonicalBounds(
        ForStatementSyntax forStmt,
        CudaLoopInfo info,
        EmitState state,
        out ILocalSymbol? loopSym,
        out string varName,
        out string startExpr,
        out string endExpr,
        out string stepExpr)
    {
        loopSym = null;
        varName = info.Induction.VariableName ?? "i";
        startExpr = "0";
        endExpr = "0";
        stepExpr = "1";

        if (!info.Induction.IsCanonical ||
            info.Induction.StepDirection != CudaLoopStepDirection.Ascending ||
            info.Induction.StepConstant is not { } stepConstant ||
            stepConstant <= 0)
        {
            return false;
        }
        stepExpr = stepConstant.ToString(System.Globalization.CultureInfo.InvariantCulture);
        if (forStmt.Declaration is not { Variables.Count: 1 } decl)
            return false;
        loopSym = state.Method.Model.GetDeclaredSymbol(decl.Variables[0]) as ILocalSymbol;
        varName = decl.Variables[0].Identifier.ValueText;
        var pre = new List<string>();
        startExpr = decl.Variables[0].Initializer is { } init
            ? LowerExpression(init.Value, state, pre)
            : "0";
        if (forStmt.Condition is not BinaryExpressionSyntax bin)
            return false;
        var rawBound = LowerExpression(bin.Right, state, pre);
        endExpr = bin.IsKind(SyntaxKind.LessThanOrEqualExpression)
            ? $"((long long)({rawBound}) + 1LL)"
            : rawBound;
        return pre.Count == 0;
    }

    private void EmitThrowStatement(ThrowStatementSyntax throwStmt, EmitState state, string indent, List<string> pre)
    {
        var line = throwStmt.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var (exceptionName, template, args) = ExtractThrowInfo(throwStmt, state, pre);
        EmitPre(pre, state, indent);
        state.Method.UsesError = true;
        var code = context.RegisterError(exceptionName, line, template, template);
        var v0 = args.Count > 0 ? $"(long long)({args[0]})" : "0";
        var v1 = args.Count > 1 ? $"(long long)({args[1]})" : "0";
        EmitErrorActionLines(state, code, v0, v1, indent);
    }

    private (string ExceptionName, string Template, List<string> Args) ExtractThrowInfo(
        ThrowStatementSyntax throwStmt,
        EmitState state,
        List<string> pre)
    {
        var args = new List<string>();
        if (throwStmt.Expression is not ObjectCreationExpressionSyntax creation)
            return ("Exception", "Exception thrown.", args);

        var exType = state.Method.Model.GetTypeInfo(creation).Type;
        var exName = exType?.Name ?? "Exception";
        if (creation.ArgumentList is not { Arguments.Count: >= 1 } argList)
            return (exName, exName, args);

        var msgExpr = argList.Arguments[0].Expression;
        if (msgExpr is LiteralExpressionSyntax lit && lit.IsKind(SyntaxKind.StringLiteralExpression))
            return (exName, lit.Token.ValueText, args);

        if (msgExpr is InterpolatedStringExpressionSyntax interpolated)
        {
            var sb = new StringBuilder();
            var idx = 0;
            foreach (var content in interpolated.Contents)
            {
                if (content is InterpolatedStringTextSyntax text)
                {
                    sb.Append(text.TextToken.ValueText);
                }
                else if (content is InterpolationSyntax interp)
                {
                    if (idx >= 2)
                    {
                        context.Diagnostics.Add(Diagnostic.Create(
                            CudaDiagnostics.NoTranslation,
                            interp.GetLocation(),
                            "throw",
                            "interpolated throw messages support at most 2 format arguments",
                            "Reduce the interpolated values to 2 or fewer"));
                        return (exName, sb.ToString(), args);
                    }
                    sb.Append('{').Append(idx++).Append('}');
                    args.Add(LowerExpression(interp.Expression, state, pre));
                }
            }
            return (exName, sb.ToString(), args);
        }
        return (exName, msgExpr.ToString(), args);
    }

    private void EmitErrorActionLines(EmitState state, int code, string v0, string v1, string indent)
    {
        state.Body.Append(indent).Append(BuildErrorActionStatement(state, code, v0, v1)).Append(nl);
    }

    private static string BuildErrorActionStatement(EmitState state, int code, string v0 = "0", string v1 = "0")
    {
        if (state.TryFrames.Count > 0)
        {
            var frame = state.TryFrames.Peek();
            return $"{{ if (error != nullptr) {{ error->code = {code}; error->step = {state.StepExpr}; error->value0 = {v0}; error->value1 = {v1}; }} {frame.ErrorVar} = {code}; goto {frame.CatchLabel}; }}";
        }
        if (state.InCaptureWinningError)
            return $"{{ csharp2cuda_record_step_error(error, {code}, {state.StepExpr}, {v0}, {v1}); goto {state.CaptureExitLabel}; }}";
        if (state.InDryRun || state.InOneRoundMinError)
            return $"{{ csharp2cuda_record_min_step(error, {state.StepExpr}); continue; }}";
        if (state.InPhaseTwoWrite)
            return "continue;";
        if (state.ThreadZeroExitLabel is { } t0Label && state.Method.NeedsCooperativeKernel)
            return $"{{ csharp2cuda_throw(error, {code}, {state.StepExpr}, {v0}, {v1}); goto {t0Label}; }}";
        if (state.InParallelBody && state.Method.NeedsCooperativeKernel)
            return $"{{ csharp2cuda_throw(error, {code}, {state.StepExpr}, {v0}, {v1}); continue; }}";
        return $"{{ csharp2cuda_throw(error, {code}, {state.StepExpr}, {v0}, {v1}); {ErrorReturnStatement(state)} }}";
    }

    private void EmitTryStatement(TryStatementSyntax tryStmt, EmitState state, string indent)
    {
        state.Method.UsesError = true;
        var errVar = state.NextTemp("c2c_err");
        var needsRetVar = !state.Method.IsEntryPoint && state.Method.ReturnKind != MarkedReturnKind.Void;
        var retVar = needsRetVar ? state.NextTemp("c2c_ret") : null;
        var hasRetVar = state.NextTemp("c2c_has_ret");
        var catchLabel = state.NextTemp("c2c_catch");
        var finallyLabel = state.NextTemp("c2c_finally");
        var frame = new TryFrame(catchLabel, finallyLabel, errVar, retVar, hasRetVar);

        state.Body.Append(indent).Append("int ").Append(errVar).Append(" = 0;").Append(nl);
        if (retVar is not null)
            state.Body.Append(indent).Append(FormatType(state.Method.Symbol.ReturnType)).Append(' ').Append(retVar).Append(" = {};").Append(nl);
        state.Body.Append(indent).Append("bool ").Append(hasRetVar).Append(" = false;").Append(nl);

        state.TryFrames.Push(frame);
        EmitStatement(tryStmt.Block, state, indent);
        state.TryFrames.Pop();
        state.Body.Append(indent).Append("goto ").Append(finallyLabel).Append(';').Append(nl);

        state.Body.Append(indent).Append(catchLabel).Append(": ;").Append(nl);
        foreach (var clause in tryStmt.Catches)
            EmitCatchClause(clause, errVar, finallyLabel, retVar, hasRetVar, state, indent);

        state.Body.Append(indent).Append(finallyLabel).Append(": ;").Append(nl);
        if (tryStmt.Finally is not null)
        {
            state.BranchDepth++;
            EmitStatement(tryStmt.Finally.Block, state, indent);
            state.BranchDepth--;
        }
        EmitTryExitPropagation(errVar, retVar, hasRetVar, state, indent);
    }

    private void EmitCatchClause(
        CatchClauseSyntax clause,
        string errVar,
        string finallyLabel,
        string? retVar,
        string hasRetVar,
        EmitState state,
        string indent)
    {
        var cond = BuildCatchCondition(clause, errVar, state);
        state.Body.Append(indent).Append("if (").Append(cond).Append(')').Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    ").Append(errVar).Append(" = 0; if (error != nullptr) { error->code = 0; error->step = 0; error->value0 = 0; error->value1 = 0; }").Append(nl);
        state.TryFrames.Push(new TryFrame(finallyLabel, finallyLabel, errVar, retVar, hasRetVar));
        state.BranchDepth++;
        EmitStatement(clause.Block, state, indent + "    ");
        state.BranchDepth--;
        state.TryFrames.Pop();
        state.Body.Append(indent).Append("    goto ").Append(finallyLabel).Append(';').Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private string BuildCatchCondition(CatchClauseSyntax clause, string errVar, EmitState state)
    {
        string cond;
        if (clause.Declaration is null)
        {
            cond = $"{errVar} != 0";
        }
        else
        {
            var caughtTypeSymbol = state.Method.Model.GetTypeInfo(clause.Declaration.Type).Type;
            var caughtFullName = caughtTypeSymbol?.ToDisplayString() ?? "System.Exception";
            var caughtName = caughtTypeSymbol?.Name ?? "Exception";
            if (string.Equals(caughtFullName, "System.Exception", StringComparison.Ordinal))
            {
                cond = $"{errVar} != 0";
            }
            else
            {
                var placeholder = $"/*C2C_CATCH_{context.PendingCatches.Count}*/";
                context.PendingCatches.Add(new PendingCatch(placeholder, errVar, caughtFullName, caughtName));
                cond = placeholder;
            }
        }
        if (clause.Filter is null)
            return cond;
        var filterPre = new List<string>();
        var filterExpr = LowerExpression(clause.Filter.FilterExpression, state, filterPre);
        if (filterPre.Count > 0)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                clause.Filter.GetLocation(),
                "catch when",
                "exception filter expressions that require helper statements are not supported",
                "Use a pure boolean filter expression or move the check inside the catch block"));
            return "false";
        }
        return $"({cond}) && ({filterExpr})";
    }

    private void EmitTryExitPropagation(string errVar, string? retVar, string hasRetVar, EmitState state, string indent)
    {
        if (state.TryFrames.Count > 0)
        {
            var outer = state.TryFrames.Peek();
            state.Body.Append(indent).Append("if (").Append(errVar).Append(" != 0) { ").Append(outer.ErrorVar).Append(" = ").Append(errVar).Append("; goto ").Append(outer.CatchLabel).Append("; }").Append(nl);
            state.Body.Append(indent).Append("if (").Append(hasRetVar).Append(") { ");
            if (retVar is not null)
                state.Body.Append(outer.ReturnValueVar).Append(" = ").Append(retVar).Append("; ");
            state.Body.Append(outer.HasReturnVar).Append(" = true; goto ").Append(outer.FinallyLabel).Append("; }").Append(nl);
            return;
        }
        if (state.ThreadZeroExitLabel is { } t0Label && state.Method.NeedsCooperativeKernel)
            state.Body.Append(indent).Append("if (").Append(errVar).Append(" != 0) goto ").Append(t0Label).Append(';').Append(nl);
        else
            state.Body.Append(indent).Append("if (").Append(errVar).Append(" != 0) { ").Append(ErrorReturnStatement(state)).Append(" }").Append(nl);

        state.Body.Append(indent).Append("if (").Append(hasRetVar).Append(") ");
        if (retVar is not null)
            state.Body.Append("return ").Append(retVar).Append(';').Append(nl);
        else
            state.Body.Append("return;").Append(nl);
    }

    private string LowerTupleSwap(TupleExpressionSyntax lhs, TupleExpressionSyntax rhs, EmitState state, List<string> pre)
    {
        var count = Math.Min(lhs.Arguments.Count, rhs.Arguments.Count);
        var temps = new List<string>(count);
        for (var i = 0; i < count; i++)
        {
            var rExpr = rhs.Arguments[i].Expression;
            var rType = state.Method.Model.GetTypeInfo(rExpr).Type!;
            var rVal = LowerExpression(rExpr, state, pre);
            var temp = state.NextTemp("c2c_swap");
            pre.Add($"{FormatType(rType)} {temp} = {rVal};");
            temps.Add(temp);
        }
        for (var i = 0; i < count; i++)
        {
            var lExpr = lhs.Arguments[i].Expression;
            var lVal = LowerExpression(lExpr, state, pre);
            if (state.SkipNonLocalWrites && IsNonLocalWriteTarget(lExpr, state))
                pre.Add($"(void){temps[i]};");
            else
                pre.Add($"{lVal} = {temps[i]};");
        }
        return string.Empty;
    }

    private string LowerListCall(IMethodSymbol method, InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        if (invocation.Expression is not MemberAccessExpressionSyntax ma)
            return "0";
        var receiverSym = state.Method.Model.GetSymbolInfo(ma.Expression).Symbol;
        var listExpr = LowerExpression(ma.Expression, state, pre);
        var isLocal = receiverSym is not null && state.LocalLists.Contains(receiverSym);
        if (string.Equals(method.Name, "Clear", StringComparison.Ordinal))
        {
            if (isLocal)
                return $"{listExpr}.count = 0";
            return state.SkipNonLocalWrites ? string.Empty : $"(*{listExpr}_count) = 0";
        }
        if (string.Equals(method.Name, "Add", StringComparison.Ordinal))
        {
            var value = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            state.Method.UsesError = true;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for list growth.");
            if (!isLocal && state.SkipNonLocalWrites)
            {
                pre.Add($"if ({listExpr} == nullptr || {listExpr}_count == nullptr || *{listExpr}_count < 0 || *{listExpr}_count >= {listExpr}_length) {BuildErrorActionStatement(state, oomCode)}");
                return string.Empty;
            }
            state.Method.UsesListHelper = true;
            context.UsesListHelper = true;
            if (isLocal)
            {
                state.Method.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
                pre.Add($"csharp2cuda_add(&{listExpr}, {value}, memory, memory_length, {memUsed}, error, {oomCode});");
            }
            else
            {
                pre.Add($"csharp2cuda_param_list_add({listExpr}, {listExpr}_length, {listExpr}_count, {value}, error, {oomCode});");
            }
            pre.Add($"if (error != nullptr && error->code != 0) {BuildErrorActionStatement(state, oomCode)}");
            return string.Empty;
        }
        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported List<T> member", "Use Add, Clear, Count, or indexer");
        return "0";
    }
}
