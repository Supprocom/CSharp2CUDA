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
    private sealed record TryFrame(string CatchLabel, string FinallyLabel, string ErrorVar);

    private void EmitParallelOrStructuredFor(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (loopInfo.ExecutionMode is CudaLoopExecutionMode.SequentialQuiet or CudaLoopExecutionMode.SequentialWithFinding)
        {
            if (state.Method.HasParallelLoops && !loopInfo.Nesting.IsInsideParallelOuterLoop && !loopInfo.Nesting.RequiresCooperativeWait)
            {
                state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0)").Append(nl);
                state.Body.Append(indent).Append('{').Append(nl);
                EmitPlainForStatement(forStmt, state, indent + "    ");
                state.Body.Append(indent).Append('}').Append(nl);
                if (state.Method.NeedsCooperativeKernel)
                    state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
                return;
            }
            EmitPlainForStatement(forStmt, state, indent);
            return;
        }

        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.SequentialRequired)
        {
            state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0)").Append(nl);
            state.Body.Append(indent).Append('{').Append(nl);
            EmitPlainForStatement(forStmt, state, indent + "    ");
            state.Body.Append(indent).Append('}').Append(nl);
            if (state.Method.NeedsCooperativeKernel)
                state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
            return;
        }

        if (loopInfo.Nesting.CollapsibleChain.Length >= 2 &&
            TryGetCollapsibleInnerFor(forStmt, out var innerFor))
        {
            EmitCollapsedParallelFor(forStmt, innerFor, loopInfo, state, indent);
        }
        else
        {
            EmitSingleParallelFor(forStmt, loopInfo, state, indent);
        }

        if (state.Method.NeedsCooperativeKernel && !loopInfo.Nesting.IsInsideParallelOuterLoop)
            state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
    }

    private static bool TryGetCollapsibleInnerFor(ForStatementSyntax outer, out ForStatementSyntax inner)
    {
        if (outer.Statement is ForStatementSyntax direct)
        {
            inner = direct;
            return true;
        }
        if (outer.Statement is BlockSyntax { Statements: [ForStatementSyntax nested] })
        {
            inner = nested;
            return true;
        }
        inner = null!;
        return false;
    }

    private void EmitSingleParallelFor(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (!TryExtractCanonicalBounds(forStmt, loopInfo, state, out var loopSym, out var varName, out var startExpr, out var endExpr, out var stepExpr))
        {
            EmitPlainForStatement(forStmt, state, indent);
            return;
        }

        var stepVar = state.NextTemp("c2c_step");
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.LimitComputable)
        {
            EmitLimitComputableParallelFor(forStmt, loopInfo, loopSym, varName, startExpr, endExpr, stepExpr, state, indent);
            return;
        }
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites)
        {
            EmitMinErrorPreamble(state, indent);
            state.InOneRoundMinError = true;
            state.StepExpr = stepVar;
            EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, endExpr, stepExpr, state, indent);
            state.InOneRoundMinError = false;
            state.StepExpr = "0";
            EmitMinErrorPostamble(state, indent);
            return;
        }
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.TwoRoundDataDependent)
        {
            EmitMinErrorPreamble(state, indent);
            state.InDryRun = true;
            state.StepExpr = stepVar;
            state.Body.Append(indent).Append("/* Phase 1: agree on earliest failing step */").Append(nl);
            EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, endExpr, stepExpr, state, indent);
            state.InDryRun = false;
            state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
            state.InPhaseTwoWrite = true;
            state.Body.Append(indent).Append("/* Phase 2: execute writes strictly before earliest failing step */").Append(nl);
            EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, endExpr, stepExpr, state, indent, guardWithMinStep: true);
            state.InPhaseTwoWrite = false;
            state.StepExpr = "0";
            EmitMinErrorPostamble(state, indent);
            return;
        }
        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, endExpr, stepExpr, state, indent);
    }

    private void EmitCollapsedParallelFor(
        ForStatementSyntax outerFor,
        ForStatementSyntax innerFor,
        CudaLoopInfo outerInfo,
        EmitState state,
        string indent)
    {
        var innerInfo = state.Method.LoopsBySyntax.TryGetValue(innerFor, out var found) ? found : null;
        if (innerInfo is null ||
            !TryExtractCanonicalBounds(outerFor, outerInfo, state, out var outerSym, out var outerVar, out var outerStart, out var outerEnd, out _) ||
            !TryExtractCanonicalBounds(innerFor, innerInfo, state, out var innerSym, out var innerVar, out var innerStart, out var innerEnd, out _))
        {
            EmitSingleParallelFor(outerFor, outerInfo, state, indent);
            return;
        }

        var nOuter = state.NextTemp("c2c_n0");
        var nInner = state.NextTemp("c2c_n1");
        var total = state.NextTemp("c2c_total");
        var stepVar = state.NextTemp("c2c_step");
        var emitOuter = outerSym is not null ? state.RegisterLocal(outerSym) : outerVar;
        var emitInner = innerSym is not null ? state.RegisterLocal(innerSym) : innerVar;

        state.Body.Append(indent).Append("long long ").Append(nOuter).Append(" = (long long)(").Append(outerEnd).Append(") - (long long)(").Append(outerStart).Append(");").Append(nl);
        state.Body.Append(indent).Append("long long ").Append(nInner).Append(" = (long long)(").Append(innerEnd).Append(") - (long long)(").Append(innerStart).Append(");").Append(nl);
        state.Body.Append(indent).Append("long long ").Append(total).Append(" = (").Append(nOuter).Append(" > 0 && ").Append(nInner).Append(" > 0) ? (").Append(nOuter).Append(" * ").Append(nInner).Append(") : 0LL;").Append(nl);

        var useMinError = outerInfo.ExceptionRound is CudaExceptionRoundKind.OneRoundNonEscapingWrites or CudaExceptionRoundKind.TwoRoundDataDependent ||
                          innerInfo.ExceptionRound is CudaExceptionRoundKind.OneRoundNonEscapingWrites or CudaExceptionRoundKind.TwoRoundDataDependent;
        if (useMinError)
        {
            EmitMinErrorPreamble(state, indent);
            state.InOneRoundMinError = true;
            state.StepExpr = stepVar;
        }

        state.Body.Append(indent).Append("for (long long ").Append(stepVar).Append(" = csharp2cuda_thread(); ").Append(stepVar).Append(" < ").Append(total).Append("; ").Append(stepVar).Append(" += csharp2cuda_threads())").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitOuter).Append(" = (int)((").Append(outerStart).Append(") + ").Append(stepVar).Append(" / ").Append(nInner).Append(");").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitInner).Append(" = (int)((").Append(innerStart).Append(") + ").Append(stepVar).Append(" % ").Append(nInner).Append(");").Append(nl);
        EmitStatement(innerFor.Statement, state, indent + "    ");
        state.Body.Append(indent).Append('}').Append(nl);

        if (useMinError)
        {
            state.InOneRoundMinError = false;
            state.StepExpr = "0";
            EmitMinErrorPostamble(state, indent);
        }
    }

    private void EmitLimitComputableParallelFor(
        ForStatementSyntax forStmt,
        CudaLoopInfo loopInfo,
        ILocalSymbol? loopSym,
        string varName,
        string startExpr,
        string endExpr,
        string stepExpr,
        EmitState state,
        string indent)
    {
        var execEnd = state.NextTemp("c2c_exec_end");
        var failCode = context.RegisterError("IndexOutOfRangeException", loopInfo.SourceLine, "Index was outside the bounds of the array.");
        var failFlag = state.NextTemp("c2c_has_fail");
        state.Body.Append(indent).Append("long long ").Append(execEnd).Append(" = (long long)(").Append(endExpr).Append(");").Append(nl);
        state.Body.Append(indent).Append("bool ").Append(failFlag).Append(" = false;").Append(nl);

        foreach (ref readonly var arrName in CollectionsMarshal.AsSpan(CollectIndexedArrayNames(forStmt.Statement, state)))
        {
            state.Body.Append(indent).Append("if (").Append(arrName).Append("_length < ").Append(execEnd).Append(") { ").Append(execEnd).Append(" = (long long)").Append(arrName).Append("_length; ").Append(failFlag).Append(" = true; }").Append(nl);
        }
        state.Body.Append(indent).Append("if ((").Append(startExpr).Append(") < 0 && ").Append(execEnd).Append(" > 0) { ").Append(execEnd).Append(" = 0; ").Append(failFlag).Append(" = true; }").Append(nl);

        var stepVar = state.NextTemp("c2c_step");
        EmitThreadStridedLoop(forStmt.Statement, loopSym, varName, stepVar, startExpr, execEnd, stepExpr, state, indent);
        if (state.Method.NeedsCooperativeKernel)
            state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        state.Body.Append(indent).Append("if (").Append(failFlag).Append(" && csharp2cuda_thread() == 0) { csharp2cuda_throw(error, ").Append(failCode).Append(", ").Append(execEnd).Append("); }").Append(nl);
    }

    private static List<string> CollectIndexedArrayNames(StatementSyntax body, EmitState state)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        var names = new List<string>();
        foreach (var access in body.DescendantNodes().OfType<ElementAccessExpressionSyntax>())
        {
            if (access.Expression is IdentifierNameSyntax id)
            {
                var sym = state.Method.Model.GetSymbolInfo(id).Symbol;
                var type = state.Method.Model.GetTypeInfo(id).Type;
                if (type is IArrayTypeSymbol { Rank: 1 })
                {
                    var name = sym is not null && state.Aliases.TryGetValue(sym, out var alias)
                        ? alias
                        : sym is not null && state.LocalNames.TryGetValue(sym, out var local)
                            ? local
                            : id.Identifier.ValueText;
                    if (seen.Add(name))
                        names.Add(name);
                }
            }
        }
        return names;
    }

    private void EmitMinErrorPreamble(EmitState state, string indent)
    {
        state.Method.UsesError = true;
        state.Method.UsesMinError = true;
        context.UsesMinError = true;
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr) error->step = 0x7fffffffffffffffLL;").Append(nl);
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitMinErrorPostamble(EmitState state, string indent)
    {
        state.Body.Append(indent).Append("csharp2cuda_wait();").Append(nl);
        state.Body.Append(indent).Append("if (csharp2cuda_thread() == 0 && error != nullptr && error->step == 0x7fffffffffffffffLL) error->step = 0;").Append(nl);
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
            state.Body.Append(indent).Append("    if (error != nullptr && ").Append(stepVar).Append(" >= error->step) continue;").Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitVar).Append(" = (int)").Append(stepVar).Append(';').Append(nl);
        EmitStatement(body, state, indent + "    ");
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
        stepExpr = info.Induction.StepConstant is > 0 and var s ? s.ToString(System.Globalization.CultureInfo.InvariantCulture) : "1";

        if (!info.Induction.IsCanonical || info.Induction.StepDirection != CudaLoopStepDirection.Ascending)
            return false;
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
        if (pre.Count > 0)
            return false;
        return true;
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
                    sb.Append('{').Append(idx++).Append('}');
                    if (args.Count < 2)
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
        if (state.InDryRun)
            return $"{{ if (error != nullptr) atomicMin((unsigned long long*)&error->step, (unsigned long long)({state.StepExpr})); continue; }}";
        if (state.InOneRoundMinError)
            return $"{{ csharp2cuda_record_min_step(error, {code}, {state.StepExpr}, {v0}, {v1}); continue; }}";
        if (state.InPhaseTwoWrite)
            return $"{{ if (error != nullptr && (long long)({state.StepExpr}) == error->step && error->code == 0) {{ error->code = {code}; error->value0 = {v0}; error->value1 = {v1}; }} continue; }}";
        return $"{{ csharp2cuda_throw(error, {code}, {state.StepExpr}, {v0}, {v1}); {ErrorReturnStatement(state)} }}";
    }

    private void EmitTryStatement(TryStatementSyntax tryStmt, EmitState state, string indent)
    {
        state.Method.UsesError = true;
        var errVar = state.NextTemp("c2c_err");
        var catchLabel = state.NextTemp("c2c_catch");
        var finallyLabel = state.NextTemp("c2c_finally");
        var frame = new TryFrame(catchLabel, finallyLabel, errVar);

        state.Body.Append(indent).Append("int ").Append(errVar).Append(" = 0;").Append(nl);
        state.TryFrames.Push(frame);
        EmitStatement(tryStmt.Block, state, indent);
        state.TryFrames.Pop();
        state.Body.Append(indent).Append("goto ").Append(finallyLabel).Append(';').Append(nl);

        state.Body.Append(indent).Append(catchLabel).Append(": ;").Append(nl);
        var hasCatchAll = false;
        foreach (var clause in tryStmt.Catches)
        {
            if (clause.Declaration is null)
            {
                hasCatchAll = true;
                state.Body.Append(indent).Append("if (").Append(errVar).Append(" != 0) { ").Append(errVar).Append(" = 0; if (error != nullptr) { error->code = 0; error->step = 0; } }").Append(nl);
                EmitStatement(clause.Block, state, indent);
            }
            else
            {
                var caughtType = state.Method.Model.GetTypeInfo(clause.Declaration.Type).Type?.Name ?? "Exception";
                var matchingCodes = context.Errors
                    .Where(e => string.Equals(e.ExceptionName, caughtType, StringComparison.Ordinal) ||
                                string.Equals(caughtType, "Exception", StringComparison.Ordinal))
                    .Select(e => $"{errVar} == {e.Code}")
                    .ToList();
                var cond = matchingCodes.Count > 0 ? string.Join(" || ", matchingCodes) : "true";
                state.Body.Append(indent).Append("if (").Append(cond).Append(')').Append(nl);
                state.Body.Append(indent).Append('{').Append(nl);
                state.Body.Append(indent).Append("    ").Append(errVar).Append(" = 0; if (error != nullptr) { error->code = 0; error->step = 0; }").Append(nl);
                EmitStatement(clause.Block, state, indent + "    ");
                state.Body.Append(indent).Append("    goto ").Append(finallyLabel).Append(';').Append(nl);
                state.Body.Append(indent).Append('}').Append(nl);
            }
        }
        if (hasCatchAll)
            state.Body.Append(indent).Append("/* catch-all handled */").Append(nl);

        state.Body.Append(indent).Append(finallyLabel).Append(": ;").Append(nl);
        if (tryStmt.Finally is not null)
            EmitStatement(tryStmt.Finally.Block, state, indent);
        state.Body.Append(indent).Append("if (").Append(errVar).Append(" != 0) { ").Append(ErrorReturnStatement(state)).Append(" }").Append(nl);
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
            var lVal = LowerExpression(lhs.Arguments[i].Expression, state, pre);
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
            return state.InDryRun ? string.Empty : $"(*{listExpr}_count) = 0";
        }
        if (string.Equals(method.Name, "Add", StringComparison.Ordinal))
        {
            var value = LowerExpression(invocation.ArgumentList.Arguments[0].Expression, state, pre);
            if (!isLocal && state.InDryRun)
                return string.Empty;
            var line = invocation.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            state.Method.UsesError = true;
            state.Method.UsesListHelper = true;
            context.UsesListHelper = true;
            var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for list growth.");
            if (isLocal)
            {
                state.Method.UsesMemoryArena = true;
                context.UsesMemoryArena = true;
                var memUsed = state.Method.IsEntryPoint ? "&c2c_mem_used" : "memory_used";
                pre.Add($"csharp2cuda_add(&{listExpr}, {value}, memory, memory_length, {memUsed}, error, {oomCode});");
            }
            else
            {
                pre.Add($"csharp2cuda_param_list_add({listExpr}, {listExpr}_length, {listExpr}_count, {value}, error, {oomCode});");
            }
            pre.Add($"if (error != nullptr && error->code != 0) {{ {ErrorReturnStatement(state)} }}");
            return string.Empty;
        }
        context.RefuseMethod(method, state.Method.Symbol, invocation.GetLocation(), "unsupported List<T> member", "Use Add, Clear, Count, or indexer");
        return "0";
    }
}
