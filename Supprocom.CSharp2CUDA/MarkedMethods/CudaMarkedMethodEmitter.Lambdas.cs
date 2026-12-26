using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedLambdaAnalyzer;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    private MarkedLambdaAnalysisResult? lambdaAnalysis;
    private readonly Stack<MarkedDelegateHelperSpecializationPlan> activeDelegateSpecializations = new();

    internal MarkedLambdaAnalysisResult GetOrAnalyzeLambdas() =>
        lambdaAnalysis ??= MarkedLambdaAnalyzer.Analyze(context);

    internal void SetLambdaAnalysis(MarkedLambdaAnalysisResult analysis) =>
        lambdaAnalysis = analysis;

    internal void EmitLambdaPrototypes()
    {
        var text = BuildLambdaPrototypes(includeAllLambdas: false);
        if (text.Length > 0)
            builder.Append(text);
    }

    internal void EmitLambdaDefinitions()
    {
        var text = BuildLambdaDefinitions(includeAllLambdas: false);
        if (text.Length > 0)
            builder.Append(text);
    }

    internal string BuildLambdaPrototypes(bool includeAllLambdas = false)
    {
        var analysis = GetOrAnalyzeLambdas();
        var sb = new StringBuilder();
        foreach (ref readonly var lambda in CollectionsMarshal.AsSpan(analysis.Lambdas))
        {
            if (lambda.TargetKind == MarkedDelegateTargetKind.MethodGroup)
                continue;
            if (includeAllLambdas || lambda.NeedsStaticHelper)
                sb.Append(BuildLambdaHelperPrototype(lambda)).Append(nl);
        }
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(analysis.HelperSpecializations))
            sb.Append(BuildSpecializedHelperPrototype(spec)).Append(nl);
        if (sb.Length > 0)
            sb.Append(nl);
        return sb.ToString();
    }

    internal string BuildLambdaDefinitions(bool includeAllLambdas = false)
    {
        var analysis = GetOrAnalyzeLambdas();
        var sb = new StringBuilder();
        foreach (ref readonly var lambda in CollectionsMarshal.AsSpan(analysis.Lambdas))
        {
            if (lambda.TargetKind == MarkedDelegateTargetKind.MethodGroup)
                continue;
            if (includeAllLambdas || lambda.NeedsStaticHelper)
                sb.Append(BuildLambdaHelperDefinition(lambda));
        }
        foreach (ref readonly var spec in CollectionsMarshal.AsSpan(analysis.HelperSpecializations))
            sb.Append(BuildSpecializedHelperDefinition(spec));
        return sb.ToString();
    }

    internal string BuildLambdaHelperPrototype(MarkedLambdaPlan lambda) =>
        $"static __device__ {FormatType(lambda.ReturnType)} {lambda.EmittedName}({FormatLambdaHelperParams(lambda)});";

    internal string BuildLambdaHelperDefinition(MarkedLambdaPlan lambda)
    {
        var plan = CreateLambdaSyntheticMethodPlan(lambda);
        var reserved = BuildLambdaReservedNames(lambda);
        var state = new EmitState(plan, new StringBuilder(), reserved);
        BindLambdaStateAliases(lambda, state);
        EmitLambdaBody(lambda, state);
        var sb = new StringBuilder();
        sb.Append("static __device__ ").Append(FormatType(lambda.ReturnType))
            .Append(' ').Append(lambda.EmittedName)
            .Append('(').Append(FormatLambdaHelperParams(lambda)).Append(')').Append(nl)
            .Append('{').Append(nl).Append(state.Body).Append('}').Append(nl).Append(nl);
        return sb.ToString();
    }

    internal string BuildSpecializedHelperPrototype(MarkedDelegateHelperSpecializationPlan spec) =>
        $"__device__ {FormatReturnType(spec.TemplateMethod)} {spec.EmittedName}({FormatSpecializedHelperParams(spec)});";

    internal string BuildSpecializedHelperDefinition(MarkedDelegateHelperSpecializationPlan spec)
    {
        var template = spec.TemplateMethod;
        var body = new StringBuilder();
        var reserved = BuildReservedNames(template);
        ReserveSpecializedNames(spec, reserved);
        var state = new EmitState(template, body, reserved);
        BindSpecializedCaptures(spec, state);

        activeDelegateSpecializations.Push(spec);
        try
        {
            if (template.Syntax.Body is { } block)
                EmitStatements(block.Statements, state, "    ");
            else if (template.Syntax.ExpressionBody?.Expression is { } expr)
            {
                var pre = new List<string>();
                var rendered = LowerExpression(expr, state, pre);
                EmitPre(pre, state, "    ");
                EmitReturnValue(rendered, template, state, "    ");
            }
        }
        finally
        {
            activeDelegateSpecializations.Pop();
        }

        var sb = new StringBuilder();
        sb.Append("__device__ ").Append(FormatReturnType(template))
            .Append(' ').Append(spec.EmittedName)
            .Append('(').Append(FormatSpecializedHelperParams(spec)).Append(')').Append(nl)
            .Append('{').Append(nl).Append(body).Append('}').Append(nl).Append(nl);
        return sb.ToString();
    }

    internal string EmitInlineLambdaCallForTest(
        MarkedLambdaPlan lambda,
        IReadOnlyList<string> argExprs,
        MarkedMethodPlan? hostMethod = null)
    {
        var method = hostMethod ?? lambda.OwnerMethod;
        var state = new EmitState(method, new StringBuilder(), BuildReservedNames(method));
        var pre = new List<string>();
        var result = LowerInlineLambdaInvocation(lambda, [.. argExprs], state, pre);
        EmitPre(pre, state, string.Empty);
        if (state.Body.Length == 0)
            return result;
        return state.Body.Append(result).ToString();
    }

    internal string EmitDelegateLocalStatementForTest(
        LocalDeclarationStatementSyntax localDecl,
        MarkedMethodPlan hostMethod)
    {
        var state = new EmitState(hostMethod, new StringBuilder(), BuildReservedNames(hostMethod));
        var pre = new List<string>();
        foreach (var variable in localDecl.Declaration.Variables)
        {
            if (hostMethod.Model.GetDeclaredSymbol(variable) is ILocalSymbol local)
                TryEmitDelegateLocalDeclaration(local, variable, state, string.Empty, pre);
        }
        return state.Body.ToString().TrimEnd('\r', '\n');
    }

    internal string EmitDelegateAssignmentForTest(
        AssignmentExpressionSyntax assign,
        MarkedMethodPlan hostMethod)
    {
        var state = new EmitState(hostMethod, new StringBuilder(), BuildReservedNames(hostMethod));
        var pre = new List<string>();
        if (!TryLowerDelegateAssignment(assign, state, pre, out var rendered))
            return string.Empty;
        EmitPre(pre, state, string.Empty);
        return state.Body.Append(rendered).ToString();
    }

    internal string EmitDelegateInvocationForTest(
        InvocationExpressionSyntax invocation,
        MarkedMethodPlan hostMethod,
        MarkedDelegateHelperSpecializationPlan? activeSpec = null)
    {
        var state = new EmitState(hostMethod, new StringBuilder(), BuildReservedNames(hostMethod));
        if (activeSpec is not null)
        {
            BindSpecializedCaptures(activeSpec, state);
            activeDelegateSpecializations.Push(activeSpec);
        }
        try
        {
            var pre = new List<string>();
            if (!TryLowerDelegateInvocation(invocation, state, pre, out var rendered))
                return string.Empty;
            EmitPre(pre, state, string.Empty);
            if (!string.IsNullOrEmpty(rendered))
                state.Body.Append(rendered);
            return state.Body.ToString().TrimEnd('\r', '\n');
        }
        finally
        {
            if (activeSpec is not null)
                activeDelegateSpecializations.Pop();
        }
    }

    private bool TryEmitDelegateLocalDeclaration(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        EmitState state,
        string indent,
        List<string> pre)
    {
        if (!IsDelegateType(local.Type))
            return false;
        var analysis = GetOrAnalyzeLambdas();
        if (!analysis.DispatchByLocal.TryGetValue(local, out var dispatch))
            return false;

        state.Aliases[local] = dispatch.TagVariableName;
        var initTag = variable.Initializer?.Value is { } initExpr
            ? LowerDelegateTagExpression(initExpr, dispatch, state, pre)
            : "0";
        EmitPre(pre, state, indent);
        state.Body.Append(indent).Append("int ").Append(dispatch.TagVariableName)
            .Append(" = ").Append(initTag).Append(';').Append(nl);
        return true;
    }

    private bool TryLowerDelegateAssignment(
        AssignmentExpressionSyntax assign,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (state.Method.Model.GetSymbolInfo(assign.Left).Symbol is ILocalSymbol local &&
            IsDelegateType(local.Type) &&
            GetOrAnalyzeLambdas().DispatchByLocal.TryGetValue(local, out var dispatch))
        {
            var rhsTag = LowerDelegateTagExpression(assign.Right, dispatch, state, pre);
            rendered = $"{dispatch.TagVariableName} = {rhsTag}";
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerDelegateInvocation(
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        var analysis = GetOrAnalyzeLambdas();
        if (TryLowerActiveSpecializationDelegateParamCall(invocation, state, pre, out rendered))
            return true;
        var callerCacheKey = activeDelegateSpecializations.Count > 0
            ? activeDelegateSpecializations.Peek().CacheKey
            : null;
        if (analysis.TryGetCallSpecialization(state.Method.Symbol, callerCacheKey, invocation, out var specCall))
        {
            rendered = LowerSpecializedHelperCall(specCall, invocation, state, pre);
            return true;
        }
        if (analysis.LocalDelegateInvocations.TryGetValue(invocation, out var localDispatch))
        {
            var args = LowerInvocationArguments(invocation, state, pre);
            rendered = LowerDispatchInvocation(
                localDispatch.TagVariableName,
                localDispatch,
                args,
                invocation.GetLocation(),
                state,
                pre);
            return true;
        }
        if (analysis.DirectLambdaInvocations.TryGetValue(invocation, out var directLambda))
        {
            var args = LowerInvocationArguments(invocation, state, pre);
            rendered = LowerSingleLambdaTargetCall(directLambda, args, state, pre);
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private bool TryLowerActiveSpecializationDelegateParamCall(
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre,
        out string rendered)
    {
        if (activeDelegateSpecializations.Count == 0)
        {
            rendered = string.Empty;
            return false;
        }
        var receiver = UnwrapDelegateInvokeReceiver(invocation, state.Method.Model);
        if (receiver is null ||
            state.Method.Model.GetSymbolInfo(UnwrapDelegateWrapper(receiver, state.Method.Model)).Symbol is not IParameterSymbol paramSym)
        {
            rendered = string.Empty;
            return false;
        }
        var spec = activeDelegateSpecializations.Peek();
        if (!spec.TryGetBinding(paramSym, out var binding))
        {
            rendered = string.Empty;
            return false;
        }
        var args = LowerInvocationArguments(invocation, state, pre);
        if (binding.SingleLambda is { } single)
        {
            rendered = LowerSingleLambdaTargetCall(single, args, state, pre);
            return true;
        }
        if (binding.DispatchPlan is { } dispatch)
        {
            rendered = LowerDispatchInvocation(
                $"{binding.ParameterName}_tag",
                dispatch,
                args,
                invocation.GetLocation(),
                state,
                pre);
            return true;
        }
        rendered = string.Empty;
        return false;
    }

    private string LowerDispatchInvocation(
        string tagExpr,
        MarkedDelegateDispatchPlan dispatch,
        List<string> argExprs,
        Location location,
        EmitState state,
        List<string> pre)
    {
        if (dispatch.Targets.Length == 0 && !dispatch.MayBeNull)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                location,
                dispatch.Variable.Name,
                "Delegate has no statically known targets",
                "Assign a lambda expression or method group before invoking the delegate"));
            return dispatch.InvokeMethod.ReturnsVoid ? string.Empty : "{}";
        }
        if (dispatch.IsSingleTarget)
            return LowerSingleLambdaTargetCall(dispatch.Targets[0].Lambda, argExprs, state, pre);

        var returnsVoid = dispatch.InvokeMethod.ReturnsVoid;
        var resultVar = returnsVoid ? string.Empty : state.NextTemp("c2c_del");
        if (!returnsVoid)
            pre.Add($"{FormatType(dispatch.InvokeMethod.ReturnType)} {resultVar} = {{}};");
        pre.Add($"switch ({tagExpr})");
        pre.Add("{");
        foreach (var target in dispatch.Targets)
        {
            var call = BuildStaticOrMethodGroupCall(target.Lambda, argExprs, state);
            var bodyStmt = returnsVoid ? $"{call};" : $"{resultVar} = {call};";
            pre.Add(string.Create(CultureInfo.InvariantCulture, $"    case {target.Tag}: {bodyStmt} break;"));
        }
        if (dispatch.MayBeNull)
        {
            state.Method.UsesError = true;
            var line = location.GetLineSpan().StartLinePosition.Line + 1;
            var nullCode = context.RegisterError("NullReferenceException", line, "Delegate target was null.");
            pre.Add($"    default: {BuildErrorActionStatement(state, nullCode)} break;");
        }
        else
        {
            pre.Add("    default: break;");
        }
        pre.Add("}");
        return resultVar;
    }

    private string LowerSingleLambdaTargetCall(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        EmitState state,
        List<string> pre)
    {
        if (lambda.TargetKind == MarkedDelegateTargetKind.MethodGroup)
            return BuildMethodGroupCall(lambda, argExprs, state);
        if (lambda.CanInline && lambda.BodySyntax is ExpressionSyntax)
            return LowerInlineLambdaInvocation(lambda, argExprs, state, pre);
        return BuildStaticLambdaCall(lambda, argExprs, state);
    }

    private string BuildStaticOrMethodGroupCall(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        EmitState state) =>
        lambda.TargetKind == MarkedDelegateTargetKind.MethodGroup
            ? BuildMethodGroupCall(lambda, argExprs, state)
            : BuildStaticLambdaCall(lambda, argExprs, state);

    private string BuildMethodGroupCall(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        EmitState state)
    {
        var targetName = lambda.TargetMethod is { } targetSym && context.Methods.TryGetValue(targetSym, out var plan)
            ? plan.EmittedName
            : lambda.TargetMethod?.Name ?? lambda.EmittedName;
        var callArgs = new List<string>(argExprs);
        if (lambda.TargetMethod is { } sym && context.Methods.TryGetValue(sym, out var targetPlan))
            AppendObjectExtraArgs(callArgs, targetPlan.UsesMemoryArena, targetPlan.UsesError, state);
        return $"{targetName}({string.Join(", ", callArgs)})";
    }

    private static string BuildStaticLambdaCall(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        EmitState state)
    {
        var callArgs = new List<string>();
        foreach (var cap in lambda.Captures)
            AppendCaptureCallArg(cap, state, callArgs);
        foreach (ref readonly var arg in CollectionsMarshal.AsSpan(argExprs))
            callArgs.Add(arg);
        AppendObjectExtraArgs(callArgs, lambda.UsesMemoryArena, lambda.UsesError, state);
        return $"{lambda.EmittedName}({string.Join(", ", callArgs)})";
    }

    private string LowerInlineLambdaInvocation(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        EmitState outerState,
        List<string> pre)
    {
        if (lambda.BodySyntax is not ExpressionSyntax bodyExpr)
            return BuildStaticLambdaCall(lambda, argExprs, outerState);

        var evalState = CreateInlineEvalState(lambda, outerState);
        var hasMutatedCapture = HasAnyMutatedCapture(lambda);
        var savedAliases = BindAllInlineArguments(lambda, argExprs, bodyExpr, hasMutatedCapture, evalState, pre);
        try
        {
            return LowerExpression(bodyExpr, evalState, pre);
        }
        finally
        {
            RestoreSavedAliases(evalState, savedAliases);
            PropagateInlineStateEffects(evalState, outerState);
            if (!ReferenceEquals(evalState, outerState))
                AdvanceTempCounterToMatch(outerState, ReadNextTempIndex(evalState));
        }
    }

    private List<(ISymbol Symbol, bool HadPrevious, string? Previous)> BindAllInlineArguments(
        MarkedLambdaPlan lambda,
        List<string> argExprs,
        ExpressionSyntax bodyExpr,
        bool hasMutatedCapture,
        EmitState evalState,
        List<string> pre)
    {
        var savedAliases = new List<(ISymbol Symbol, bool HadPrevious, string? Previous)>();
        var index = 0;
        foreach (var param in lambda.Parameters)
        {
            if (index < argExprs.Count)
            {
                var boundValue = BindInlineArgument(param, argExprs[index], bodyExpr, hasMutatedCapture, evalState, pre);
                if (param.Symbol is not null && boundValue is not null)
                {
                    var hadPrev = evalState.Aliases.TryGetValue(param.Symbol, out var prev);
                    savedAliases.Add((param.Symbol, hadPrev, prev));
                    evalState.Aliases[param.Symbol] = boundValue;
                }
            }
            index++;
        }
        return savedAliases;
    }

    private static void RestoreSavedAliases(
        EmitState evalState,
        List<(ISymbol Symbol, bool HadPrevious, string? Previous)> savedAliases)
    {
        for (var i = savedAliases.Count - 1; i >= 0; i--)
        {
            var entry = savedAliases[i];
            if (entry.HadPrevious)
                evalState.Aliases[entry.Symbol] = entry.Previous!;
            else
                evalState.Aliases.Remove(entry.Symbol);
        }
    }

    private void PropagateInlineStateEffects(EmitState evalState, EmitState outerState)
    {
        if (ReferenceEquals(evalState, outerState))
            return;
        if (evalState.Method.UsesError)
            outerState.Method.UsesError = true;
        if (evalState.Method.UsesMemoryArena)
        {
            outerState.Method.UsesMemoryArena = true;
            context.UsesMemoryArena = true;
        }
        if (evalState.Method.UsesListHelper)
        {
            outerState.Method.UsesListHelper = true;
            context.UsesListHelper = true;
        }
        if (evalState.Method.UsesNullable)
        {
            outerState.Method.UsesNullable = true;
            context.UsesNullable = true;
        }
    }

    private static EmitState CreateInlineEvalState(MarkedLambdaPlan lambda, EmitState outerState)
    {
        if (lambda.Model.SyntaxTree == outerState.Method.Model.SyntaxTree)
            return outerState;
        var synthetic = CreateLambdaSyntheticMethodPlan(lambda);
        var reserved = BuildLambdaReservedNames(lambda);
        foreach (var val in outerState.LocalNames.Values)
            reserved.Add(val);
        foreach (var val in outerState.LengthNames.Values)
            reserved.Add(val);
        var child = new EmitState(synthetic, outerState.Body, reserved)
        {
            InDryRun = outerState.InDryRun,
            InCaptureWinningError = outerState.InCaptureWinningError,
            InOneRoundMinError = outerState.InOneRoundMinError,
            InPhaseTwoWrite = outerState.InPhaseTwoWrite,
            InParallelBody = outerState.InParallelBody,
            InsideThreadZeroFallback = outerState.InsideThreadZeroFallback,
            ControlDepth = outerState.ControlDepth,
            BranchDepth = outerState.BranchDepth,
            ThreadZeroExitLabel = outerState.ThreadZeroExitLabel,
            CaptureExitLabel = outerState.CaptureExitLabel,
            StepExpr = outerState.StepExpr
        };
        CopyEmitStateMaps(outerState, child);
        AdvanceTempCounterToMatch(child, ReadNextTempIndex(outerState));
        return child;
    }

    private static int ReadNextTempIndex(EmitState state)
    {
        var probe = state.NextTemp("c2c_sync");
        var sep = probe.LastIndexOf('_');
        return sep >= 0 && int.TryParse(probe[(sep + 1)..], NumberStyles.Integer, CultureInfo.InvariantCulture, out var num)
            ? num + 1
            : 1;
    }

    private static void AdvanceTempCounterToMatch(EmitState state, int targetIndex)
    {
        var current = ReadNextTempIndex(state);
        while (current < targetIndex)
            current = ReadNextTempIndex(state);
    }

    private static void CopyEmitStateMaps(EmitState source, EmitState target)
    {
        foreach (var pair in source.Aliases)
            target.Aliases[pair.Key] = pair.Value;
        foreach (var pair in source.LocalNames)
            target.LocalNames[pair.Key] = pair.Value;
        foreach (var pair in source.LengthNames)
            target.LengthNames[pair.Key] = pair.Value;
        foreach (var item in source.LocalLists)
            target.LocalLists.Add(item);
        foreach (var item in source.LocalArrays)
            target.LocalArrays.Add(item);
        var frames = source.TryFrames.ToArray();
        for (var i = frames.Length - 1; i >= 0; i--)
            target.TryFrames.Push(frames[i]);
    }

    private string? BindInlineArgument(
        MarkedLambdaParameter param,
        string argExpr,
        ExpressionSyntax bodyExpr,
        bool hasMutatedCapture,
        EmitState evalState,
        List<string> pre)
    {
        var refCount = param.Symbol is null ? 0 : CountSymbolReferences(bodyExpr, param.Symbol, evalState.Method.Model);
        var isPureSimple = IsPureSimpleArgument(argExpr);
        if (refCount == 0)
        {
            if (!isPureSimple)
            {
                var unusedTemp = evalState.NextTemp($"c2c_{param.Name}");
                pre.Add($"{FormatType(param.Type)} {unusedTemp} = {argExpr};");
            }
            return null;
        }
        if (isPureSimple && !hasMutatedCapture)
            return argExpr;
        var temp = evalState.NextTemp($"c2c_{param.Name}");
        pre.Add($"{FormatType(param.Type)} {temp} = {argExpr};");
        return temp;
    }

    private static bool HasAnyMutatedCapture(MarkedLambdaPlan lambda)
    {
        foreach (var cap in lambda.Captures)
        {
            if (cap.IsMutated)
                return true;
        }
        return false;
    }

    private string LowerSpecializedHelperCall(
        MarkedDelegateHelperSpecializationPlan spec,
        InvocationExpressionSyntax invocation,
        EmitState state,
        List<string> pre)
    {
        var callArgs = new List<string>();
        var passedCaptures = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var template = spec.TemplateMethod;
        foreach (var param in template.Parameters)
        {
            if (spec.TryGetBinding(param.Symbol, out var binding))
            {
                AppendSpecializedDelegateCallArgs(binding, invocation, param.Symbol, passedCaptures, state, pre, callArgs);
            }
            else
            {
                var argExpr = FindArgumentForParameter(invocation, param.Symbol);
                if (argExpr is not null)
                {
                    var lowered = LowerExpression(argExpr, state, pre);
                    AppendUserCallArg(param.Kind, argExpr, lowered, state, callArgs);
                }
            }
        }
        foreach (var s in context.GetUsedStatics(template))
        {
            if (s.Kind == MarkedStaticKind.LiteralDeviceConst)
                continue;
            callArgs.Add(s.CudaName);
            if (s.IsArray)
                callArgs.Add($"{s.CudaName}_length");
        }
        AppendObjectExtraArgs(callArgs, spec.UsesMemoryArena, spec.UsesError, state);
        return $"{spec.EmittedName}({string.Join(", ", callArgs)})";
    }

    private void AppendSpecializedDelegateCallArgs(
        MarkedDelegateParamBinding binding,
        InvocationExpressionSyntax invocation,
        IParameterSymbol paramSymbol,
        HashSet<ISymbol> passedCaptures,
        EmitState state,
        List<string> pre,
        List<string> callArgs)
    {
        if (binding.DispatchPlan is { } dispatch)
        {
            var argExpr = FindArgumentForParameter(invocation, paramSymbol);
            var tagExpr = argExpr is not null
                ? LowerDelegateTagExpression(argExpr, dispatch, state, pre)
                : dispatch.TagVariableName;
            callArgs.Add(tagExpr);
        }
        foreach (var cap in binding.ExtraCaptures)
        {
            if (passedCaptures.Add(cap.Symbol))
                AppendCaptureCallArg(cap, state, callArgs);
        }
    }

    private string LowerDelegateTagExpression(
        ExpressionSyntax expr,
        MarkedDelegateDispatchPlan dispatch,
        EmitState state,
        List<string> pre)
    {
        var unwrapped = UnwrapDelegateWrapper(expr, state.Method.Model);
        if (unwrapped.IsKind(SyntaxKind.NullLiteralExpression) ||
            unwrapped.IsKind(SyntaxKind.DefaultLiteralExpression) ||
            unwrapped is DefaultExpressionSyntax)
        {
            return "0";
        }
        if (dispatch.TargetTagsBySyntax.TryGetValue(expr, out var outerTag))
            return outerTag.ToString(CultureInfo.InvariantCulture);
        if (dispatch.TargetTagsBySyntax.TryGetValue(unwrapped, out var innerTag))
            return innerTag.ToString(CultureInfo.InvariantCulture);
        if (unwrapped is ConditionalExpressionSyntax cond)
        {
            var c = LowerExpression(cond.Condition, state, pre);
            var t = LowerDelegateTagExpression(cond.WhenTrue, dispatch, state, pre);
            var f = LowerDelegateTagExpression(cond.WhenFalse, dispatch, state, pre);
            return $"(({c}) ? ({t}) : ({f}))";
        }
        if (state.Method.Model.GetSymbolInfo(unwrapped).Symbol is ILocalSymbol otherLocal &&
            GetOrAnalyzeLambdas().DispatchByLocal.TryGetValue(otherLocal, out var otherDispatch))
        {
            return otherDispatch.TagVariableName;
        }
        if (state.Method.Model.GetSymbolInfo(unwrapped).Symbol is IParameterSymbol paramSym)
            return $"{paramSym.Name}_tag";
        return "0";
    }

    private string FormatLambdaHelperParams(MarkedLambdaPlan lambda)
    {
        var parts = new List<string>();
        foreach (var cap in lambda.Captures)
            AppendCaptureParamSignature(cap, parts);
        foreach (var param in lambda.Parameters)
        {
            var pType = FormatType(param.Type);
            if (param.RefKind is RefKind.Ref or RefKind.Out)
                parts.Add($"{pType}* {param.Name}");
            else
                parts.Add($"{pType} {param.Name}");
        }
        AppendObjectExtraParams(parts, lambda.UsesMemoryArena, lambda.UsesError);
        return string.Join(", ", parts);
    }

    private string FormatSpecializedHelperParams(MarkedDelegateHelperSpecializationPlan spec)
    {
        var template = spec.TemplateMethod;
        var list = new List<(string Type, string Name)>();
        var emittedCaptures = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        if (template.IsInstanceMember && template.OwnerClass is { } owner)
            list.Add(($"{owner.CudaName}*", "c2c_this"));

        foreach (var param in template.Parameters)
        {
            if (spec.TryGetBinding(param.Symbol, out var binding))
            {
                if (binding.DispatchPlan is not null)
                    list.Add(("int", $"{binding.ParameterName}_tag"));
                foreach (var cap in binding.ExtraCaptures)
                {
                    if (emittedCaptures.Add(cap.Symbol))
                        AppendCaptureParamTuple(cap, list);
                }
            }
            else
            {
                AddParamSignature(param, list);
            }
        }
        AppendSpecializedStaticsAndExtras(spec, list);
        var formatted = new List<string>(list.Count);
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(list))
            formatted.Add($"{item.Type} {item.Name}");
        return string.Join(", ", formatted);
    }

    private void AppendSpecializedStaticsAndExtras(
        MarkedDelegateHelperSpecializationPlan spec,
        List<(string Type, string Name)> list)
    {
        foreach (var s in context.GetUsedStatics(spec.TemplateMethod))
        {
            if (s.Kind == MarkedStaticKind.ComputedParameter)
            {
                list.Add((s.IsArray ? $"const {FormatType(s.ElementType)}*" : $"const {FormatType(s.ElementType)}", s.CudaName));
                if (s.IsArray)
                    list.Add(("int", s.CudaName + "_length"));
            }
            else if (s.Kind == MarkedStaticKind.WrittenParameter)
            {
                list.Add(($"{FormatType(s.ElementType)}*", s.CudaName));
                if (s.IsArray)
                    list.Add(("int", s.CudaName + "_length"));
            }
        }
        if (spec.UsesMemoryArena)
        {
            list.Add(("char*", "memory"));
            list.Add(("long long", "memory_length"));
            list.Add(("unsigned long long*", "memory_used"));
        }
        if (spec.UsesError)
            list.Add(("csharp2cuda_error*", "error"));
    }

    private void AppendCaptureParamSignature(MarkedCapturedVariable cap, List<string> parts)
    {
        var tuples = new List<(string Type, string Name)>(3);
        AppendCaptureParamTuple(cap, tuples);
        foreach (ref readonly var item in CollectionsMarshal.AsSpan(tuples))
            parts.Add($"{item.Type} {item.Name}");
    }

    private void AppendCaptureParamTuple(MarkedCapturedVariable cap, List<(string Type, string Name)> list)
    {
        switch (cap.Kind)
        {
            case MarkedCapturedKind.LocalListPointer:
                context.UsesListHelper = true;
                var listElem = cap.SequenceElementType ?? ((INamedTypeSymbol)cap.Type).TypeArguments[0];
                list.Add(($"csharp2cuda_list<{FormatType(listElem)}>*", cap.CudaParamName));
                break;
            case MarkedCapturedKind.WritableListParam:
                list.Add(($"{FormatType(cap.SequenceElementType!)}*", cap.CudaParamName));
                list.Add(("int", $"{cap.CudaParamName}_length"));
                list.Add(("int*", $"{cap.CudaParamName}_count"));
                break;
            case MarkedCapturedKind.WritableSequence:
                list.Add(($"{FormatType(cap.SequenceElementType!)}*", cap.CudaParamName));
                list.Add(("int", $"{cap.CudaParamName}_length"));
                break;
            case MarkedCapturedKind.ReadOnlySequence:
                list.Add(($"const {FormatType(cap.SequenceElementType!)}*", cap.CudaParamName));
                list.Add(("int", $"{cap.CudaParamName}_length"));
                break;
            case MarkedCapturedKind.MutatedPointer:
                list.Add(($"{FormatType(cap.Type)}*", cap.CudaParamName));
                break;
            default:
                list.Add((FormatType(cap.Type), cap.CudaParamName));
                break;
        }
    }

    private static void AppendCaptureCallArg(
        MarkedCapturedVariable cap,
        EmitState state,
        List<string> args)
    {
        var baseName = ResolveCapturedSymbolExpr(cap, state, out var isDerefPointer, out var isAlreadyPointer);
        switch (cap.Kind)
        {
            case MarkedCapturedKind.LocalListPointer:
            case MarkedCapturedKind.MutatedPointer:
                if (isDerefPointer)
                    args.Add(StripDereference(baseName));
                else if (isAlreadyPointer)
                    args.Add(baseName);
                else
                    args.Add($"&{baseName}");
                break;
            case MarkedCapturedKind.WritableListParam:
                args.Add(baseName);
                args.Add(state.LengthNames.TryGetValue(cap.Symbol, out var wlLen) ? wlLen : $"{baseName}_length");
                args.Add($"{baseName}_count");
                break;
            case MarkedCapturedKind.ReadOnlySequence:
            case MarkedCapturedKind.WritableSequence:
                args.Add(baseName);
                args.Add(state.LengthNames.TryGetValue(cap.Symbol, out var seqLen) ? seqLen : $"{baseName}_length");
                break;
            default:
                args.Add(baseName);
                break;
        }
    }

    private static string ResolveCapturedSymbolExpr(
        MarkedCapturedVariable cap,
        EmitState state,
        out bool isDerefPointer,
        out bool isAlreadyPointer)
    {
        if (state.Aliases.TryGetValue(cap.Symbol, out var alias))
        {
            isDerefPointer = alias.StartsWith("(*", StringComparison.Ordinal) && alias.EndsWith(')');
            isAlreadyPointer = false;
            return alias;
        }
        if (state.LocalNames.TryGetValue(cap.Symbol, out var localName))
        {
            isDerefPointer = false;
            isAlreadyPointer = false;
            return localName;
        }
        if (cap.Symbol is IParameterSymbol paramSym)
        {
            foreach (var p in state.Method.Parameters)
            {
                if (SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym))
                {
                    if (p.Kind == MarkedParamKind.RefOrOutScalar)
                    {
                        isDerefPointer = true;
                        isAlreadyPointer = false;
                        return $"(*{p.Name})";
                    }
                    isDerefPointer = false;
                    isAlreadyPointer = p.Kind is MarkedParamKind.LocalListRef or MarkedParamKind.HeapObject or MarkedParamKind.ValueObjectRef;
                    return p.Name;
                }
            }
        }
        isDerefPointer = false;
        isAlreadyPointer = false;
        return cap.Name;
    }

    private static string StripDereference(string expr) => expr[2..^1];

    private static void BindLambdaStateAliases(MarkedLambdaPlan lambda, EmitState state)
    {
        foreach (var cap in lambda.Captures)
            BindSingleCapturedAlias(cap, state);
        foreach (var param in lambda.Parameters)
        {
            if (param.Symbol is null)
                continue;
            state.Aliases[param.Symbol] = param.RefKind is RefKind.Ref or RefKind.Out
                ? $"(*{param.Name})"
                : param.Name;
        }
    }

    private static void BindSpecializedCaptures(MarkedDelegateHelperSpecializationPlan spec, EmitState state)
    {
        foreach (var cap in spec.AllInjectedCaptures)
            BindSingleCapturedAlias(cap, state);
    }

    private static void BindSingleCapturedAlias(MarkedCapturedVariable cap, EmitState state)
    {
        switch (cap.Kind)
        {
            case MarkedCapturedKind.LocalListPointer:
                state.Aliases[cap.Symbol] = $"(*{cap.CudaParamName})";
                state.LocalLists.Add(cap.Symbol);
                break;
            case MarkedCapturedKind.WritableListParam:
            case MarkedCapturedKind.ReadOnlySequence:
            case MarkedCapturedKind.WritableSequence:
                state.Aliases[cap.Symbol] = cap.CudaParamName;
                state.LengthNames[cap.Symbol] = $"{cap.CudaParamName}_length";
                break;
            case MarkedCapturedKind.MutatedPointer:
                state.Aliases[cap.Symbol] = $"(*{cap.CudaParamName})";
                break;
            default:
                state.Aliases[cap.Symbol] = cap.CudaParamName;
                break;
        }
    }

    private void EmitLambdaBody(MarkedLambdaPlan lambda, EmitState state)
    {
        if (lambda.BodySyntax is BlockSyntax block)
        {
            EmitStatements(block.Statements, state, "    ");
            return;
        }
        if (lambda.BodySyntax is ExpressionSyntax expr)
        {
            var pre = new List<string>();
            var rendered = LowerExpression(expr, state, pre);
            EmitPre(pre, state, "    ");
            if (lambda.ReturnsVoid)
            {
                if (!string.IsNullOrEmpty(rendered))
                    state.Body.Append("    ").Append(rendered).Append(';').Append(nl);
            }
            else
            {
                state.Body.Append("    return ").Append(rendered).Append(';').Append(nl);
            }
        }
    }

    private List<string> LowerInvocationArguments(InvocationExpressionSyntax invocation, EmitState state, List<string> pre)
    {
        var args = invocation.ArgumentList.Arguments;
        var list = new List<string>(args.Count);
        for (var i = 0; i < args.Count; i++)
            list.Add(LowerExpression(args[i].Expression, state, pre));
        return list;
    }

    private static MarkedMethodPlan CreateLambdaSyntheticMethodPlan(MarkedLambdaPlan lambda)
    {
        var syntax = SyntaxFactory.MethodDeclaration(
            SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword)),
            lambda.EmittedName);
        var returnKind = lambda.ReturnsVoid ? MarkedReturnKind.Void : MarkedReturnKind.Scalar;
        var returnElem = lambda.ReturnsVoid ? null : lambda.ReturnType;
        return new MarkedMethodPlan(
            lambda.TargetMethod ?? lambda.DelegateInvokeMethod,
            syntax,
            lambda.Model,
            lambda.EmittedName,
            isEntryPoint: false,
            [],
            returnKind,
            returnElem,
            [],
            ImmutableDictionary<string, CudaLoopOrder>.Empty)
        {
            UsesError = lambda.UsesError,
            UsesMemoryArena = lambda.UsesMemoryArena
        };
    }

    private static HashSet<string> BuildLambdaReservedNames(MarkedLambdaPlan lambda)
    {
        var reserved = new HashSet<string>(StringComparer.Ordinal)
        {
            "result", "result_length", "result_count", "error", "memory", "memory_length", "memory_used", "c2c_this", "c2c_mem_used"
        };
        foreach (var cap in lambda.Captures)
        {
            reserved.Add(cap.CudaParamName);
            reserved.Add($"{cap.CudaParamName}_length");
            reserved.Add($"{cap.CudaParamName}_count");
        }
        foreach (var param in lambda.Parameters)
            reserved.Add(param.Name);
        return reserved;
    }

    private static void ReserveSpecializedNames(MarkedDelegateHelperSpecializationPlan spec, HashSet<string> reserved)
    {
        foreach (var cap in spec.AllInjectedCaptures)
        {
            reserved.Add(cap.CudaParamName);
            reserved.Add($"{cap.CudaParamName}_length");
            reserved.Add($"{cap.CudaParamName}_count");
        }
        foreach (var binding in spec.DelegateBindings)
            reserved.Add($"{binding.ParameterName}_tag");
    }

    private static bool IsPureSimpleArgument(string expr) =>
        IsPureIdentifier(expr) || IsPureNumericLiteral(expr);

    private static bool IsPureIdentifier(string expr)
    {
        if (string.IsNullOrEmpty(expr))
            return false;
        if (!(char.IsLetter(expr[0]) || expr[0] == '_'))
            return false;
        for (var i = 1; i < expr.Length; i++)
        {
            if (!(char.IsLetterOrDigit(expr[i]) || expr[i] == '_'))
                return false;
        }
        return true;
    }

    private static bool IsPureNumericLiteral(string expr)
    {
        if (string.IsNullOrEmpty(expr))
            return false;
        var hasDigit = false;
        var dotSeen = false;
        for (var i = 0; i < expr.Length; i++)
        {
            var c = expr[i];
            if (char.IsDigit(c))
            {
                hasDigit = true;
            }
            else if (c == '.' && !dotSeen)
            {
                dotSeen = true;
            }
            else if (i >= expr.Length - 3 && c is 'f' or 'F' or 'u' or 'U' or 'l' or 'L')
            {
                continue;
            }
            else
            {
                return false;
            }
        }
        return hasDigit;
    }

    private static int CountSymbolReferences(SyntaxNode root, ISymbol target, SemanticModel model)
    {
        var count = 0;
        foreach (var id in root.DescendantNodesAndSelf().OfType<IdentifierNameSyntax>())
        {
            if (SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(id).Symbol, target))
                count++;
        }
        return count;
    }
}
