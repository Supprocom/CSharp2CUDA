using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedYieldInliner
{
    internal sealed record YieldIteratorInfo(
        IMethodSymbol Symbol,
        MethodDeclarationSyntax Syntax,
        SemanticModel Model,
        ITypeSymbol ElementType);

    internal sealed class InlineOptions
    {
        public Func<ExpressionSyntax, SemanticModel, IReadOnlyDictionary<ISymbol, string>, List<string>, string>? LowerExpression { get; init; }
        public Func<ITypeSymbol, string>? FormatType { get; init; }
        public Func<string, string>? NextTemp { get; init; }
        public Func<int, string>? BuildErrorAction { get; init; }
        public bool IsEntryPoint { get; init; } = true;
        public string NewLine { get; init; } = "\n";
        public IReadOnlyDictionary<ISymbol, string>? OuterBindings { get; init; }
    }

    internal sealed class LabelSlot(string name)
    {
        public string Name { get; } = name;
        public bool Used { get; set; }
    }

    private sealed record IteratorLoopContext(
        LabelSlot YieldExitSlot,
        LabelSlot? LocalBreakSlot,
        LabelSlot? LocalContinueSlot,
        int LocalLoopDepth,
        int LocalSwitchDepth);

    private sealed record ConsumerLoopContext(
        LabelSlot BreakSlot,
        LabelSlot ContinueSlot,
        bool UseGotoForBreak,
        bool UseGotoForContinue,
        int LoopDepth,
        int SwitchDepth);

    private sealed class InlineState(
        IMethodSymbol callerSymbol,
        MarkedContext context,
        InlineOptions options)
    {
        private int tempCounter;

        public IMethodSymbol CallerSymbol { get; } = callerSymbol;
        public MarkedContext Context { get; } = context;
        public InlineOptions Options { get; } = options;
        public string NewLine => Options.NewLine;
        public HashSet<IMethodSymbol> ActiveIterators { get; } = new(SymbolEqualityComparer.Default);

        public string NextTemp(string prefix)
        {
            if (Options.NextTemp is { } next)
                return next(prefix);
            var id = tempCounter++;
            return prefix + "_" + id.ToString(CultureInfo.InvariantCulture);
        }

        public string FormatType(ITypeSymbol type)
        {
            if (Options.FormatType is { } fmt)
                return fmt(type);
            return FormatTypeDefault(type, Context);
        }

        public string BuildErrorAction(int code)
        {
            if (Options.BuildErrorAction is { } build)
                return build(code);
            var ret = Options.IsEntryPoint ? "return;" : "return {};";
            return "{ csharp2cuda_throw(error, " + code.ToString(CultureInfo.InvariantCulture) + "); " + ret + " }";
        }
    }

    public static bool IsYieldIteratorMethod(MethodDeclarationSyntax syntax) =>
        syntax.Body is not null && ContainsYieldStatement(syntax.Body);

    public static bool IsIteratorReturnType(ITypeSymbol? type) =>
        TryGetIteratorElementType(type, out _);

    public static bool TryGetIteratorElementType(ITypeSymbol? type, [NotNullWhen(true)] out ITypeSymbol? elementType)
    {
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
            string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
            named.Name is "IEnumerable" or "IEnumerator")
        {
            elementType = named.TypeArguments[0];
            return true;
        }
        elementType = null;
        return false;
    }

    public static bool TryResolveYieldIteratorCall(
        ExpressionSyntax expression,
        SemanticModel callerModel,
        MarkedContext context,
        [NotNullWhen(true)] out YieldIteratorInfo? info)
    {
        info = null;
        if (UnwrapParens(expression) is not InvocationExpressionSyntax invocation)
            return false;
        if (callerModel.GetSymbolInfo(invocation).Symbol is not IMethodSymbol method)
            return false;
        return TryResolveYieldIteratorSymbol(method, context, out info);
    }

    public static bool TryResolveYieldIteratorSymbol(
        IMethodSymbol method,
        MarkedContext context,
        [NotNullWhen(true)] out YieldIteratorInfo? info)
    {
        info = null;
        if (!TryGetIteratorElementType(method.ReturnType, out var elemType))
            return false;
        var syntax = FindMethodSyntax(method);
        if (syntax is null || !IsYieldIteratorMethod(syntax))
            return false;
        var model = context.Compilation.GetSemanticModel(syntax.SyntaxTree, ignoreAccessibility: true);
        info = new YieldIteratorInfo(method, syntax, model, elemType);
        return true;
    }

    public static bool IsRecursiveIterator(YieldIteratorInfo root, MarkedContext context)
    {
        var visiting = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var visited = new HashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        return HasIteratorCycle(root, context, visiting, visited);
    }

    public static void ValidateNoEscapingIterators(
        MethodDeclarationSyntax methodSyntax,
        IMethodSymbol methodSymbol,
        SemanticModel model,
        MarkedContext context,
        bool isEntryPoint)
    {
        if (isEntryPoint && (IsYieldIteratorMethod(methodSyntax) || IsIteratorReturnType(methodSymbol.ReturnType)))
        {
            RefuseIterator(
                methodSymbol,
                methodSymbol,
                methodSyntax.Identifier.GetLocation(),
                "returning an IEnumerable/IEnumerator or marking a yield iterator as a CUDA entry point is not supported",
                "Consume the yield iterator inside a marked method using foreach or a LINQ terminal",
                context);
        }

        var body = (SyntaxNode?)methodSyntax.Body ?? methodSyntax.ExpressionBody?.Expression;
        if (body is not null)
            ValidateBodyIteratorUses(body, methodSymbol, model, context);
    }

    public static bool TryInlineForEach(
        ForEachStatementSyntax forEachStmt,
        IMethodSymbol callerSymbol,
        SemanticModel callerModel,
        MarkedContext context,
        StringBuilder output,
        string indent,
        InlineOptions? options = null)
    {
        if (UnwrapParens(forEachStmt.Expression) is not InvocationExpressionSyntax callSyntax ||
            !TryResolveYieldIteratorCall(callSyntax, callerModel, context, out var iterInfo))
        {
            return false;
        }

        var state = new InlineState(callerSymbol, context, options ?? new InlineOptions());
        if (!ValidateInlinableIterator(iterInfo, callSyntax.GetLocation(), state))
            return true;

        var exitSlot = new LabelSlot(state.NextTemp("c2c_yield_end"));
        var outerBindings = CopyBindings(state.Options.OuterBindings);
        EmitDriverInternal(
            callSyntax,
            iterInfo,
            callerModel,
            outerBindings,
            state,
            exitSlot,
            emitExitLabel: true,
            (valExpr, stepContSlot, innerExitSlot, sb, bodyIndent) =>
                EmitForEachConsumerBlock(forEachStmt, iterInfo.ElementType, callerModel, outerBindings, state, valExpr, stepContSlot, innerExitSlot, sb, bodyIndent),
            output,
            indent);
        return true;
    }

    public static bool EmitInlinedYieldDriver(
        InvocationExpressionSyntax callSyntax,
        YieldIteratorInfo iterInfo,
        IMethodSymbol callerSymbol,
        SemanticModel callerModel,
        MarkedContext context,
        StringBuilder output,
        string indent,
        LabelSlot exitSlot,
        bool emitExitLabel,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumerForYieldedValue,
        InlineOptions? options = null)
    {
        var state = new InlineState(callerSymbol, context, options ?? new InlineOptions());
        if (!ValidateInlinableIterator(iterInfo, callSyntax.GetLocation(), state))
            return false;

        var outerBindings = CopyBindings(state.Options.OuterBindings);
        EmitDriverInternal(
            callSyntax,
            iterInfo,
            callerModel,
            outerBindings,
            state,
            exitSlot,
            emitExitLabel,
            emitConsumerForYieldedValue,
            output,
            indent);
        return true;
    }

    internal static void EmitStandaloneConsumerBody(
        StatementSyntax body,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        MarkedContext context,
        LabelSlot? stepContSlot,
        LabelSlot exitSlot,
        StringBuilder output,
        string indent,
        InlineOptions? options = null)
    {
        var state = new InlineState(callerSymbol, context, options ?? new InlineOptions());
        var contSlot = stepContSlot ?? new LabelSlot(state.NextTemp("c2c_cont"));
        var ctx = new ConsumerLoopContext(exitSlot, contSlot, UseGotoForBreak: true, UseGotoForContinue: stepContSlot is not null, LoopDepth: 0, SwitchDepth: 0);
        EmitConsumerStatement(body, model, bindings, state, ctx, output, indent);
    }

    private static void EmitForEachConsumerBlock(
        ForEachStatementSyntax forEachStmt,
        ITypeSymbol fallbackElemType,
        SemanticModel callerModel,
        Dictionary<ISymbol, string> outerBindings,
        InlineState state,
        string yieldedExpr,
        LabelSlot stepContSlot,
        LabelSlot innerExitSlot,
        StringBuilder sb,
        string bodyIndent)
    {
        var elemType = callerModel.GetTypeInfo(forEachStmt.Type).Type ?? fallbackElemType;
        var itemSym = callerModel.GetDeclaredSymbol(forEachStmt);
        var itemBindings = CopyBindings(outerBindings);
        var itemName = itemSym is not null ? BindLocal(itemSym, itemBindings, state) : forEachStmt.Identifier.ValueText;
        sb.Append(bodyIndent).Append('{').Append(state.NewLine);
        var innerIndent = bodyIndent + "    ";
        sb.Append(innerIndent).Append(state.FormatType(elemType)).Append(' ').Append(itemName)
            .Append(" = ").Append(yieldedExpr).Append(';').Append(state.NewLine);
        var ctx = new ConsumerLoopContext(innerExitSlot, stepContSlot, UseGotoForBreak: true, UseGotoForContinue: true, LoopDepth: 0, SwitchDepth: 0);
        EmitConsumerStatement(forEachStmt.Statement, callerModel, itemBindings, state, ctx, sb, innerIndent);
        sb.Append(bodyIndent).Append('}').Append(state.NewLine);
    }

    private static bool ValidateInlinableIterator(YieldIteratorInfo iterInfo, Location location, InlineState state)
    {
        if (IsRecursiveIterator(iterInfo, state.Context))
        {
            RefuseIterator(
                iterInfo.Symbol,
                state.CallerSymbol,
                location,
                "recursive yield iterators cannot be inlined into a CUDA loop",
                "Rewrite the recursive iterator with an explicit loop",
                state.Context);
            return false;
        }
        if (iterInfo.Syntax.Body is not null && HasTryWrappingYield(iterInfo.Syntax.Body))
        {
            RefuseIterator(
                iterInfo.Symbol,
                state.CallerSymbol,
                location,
                "yield inside try/finally cannot be inlined",
                "Move cleanup outside the iterator or rewrite as a plain loop",
                state.Context);
            return false;
        }
        return true;
    }

    private static void EmitDriverInternal(
        InvocationExpressionSyntax callSyntax,
        YieldIteratorInfo iterInfo,
        SemanticModel callerModel,
        Dictionary<ISymbol, string> callerBindings,
        InlineState state,
        LabelSlot exitSlot,
        bool emitExitLabel,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumerForYieldedValue,
        StringBuilder output,
        string indent)
    {
        if (!state.ActiveIterators.Add(iterInfo.Symbol.OriginalDefinition))
        {
            RefuseIterator(
                iterInfo.Symbol,
                state.CallerSymbol,
                callSyntax.GetLocation(),
                "recursive yield iterator cycle detected during inlining",
                "Rewrite the recursive iterator with an explicit loop",
                state.Context);
            return;
        }

        output.Append(indent).Append('{').Append(state.NewLine);
        var bodyIndent = indent + "    ";
        var iterBindings = BindIteratorParameters(callSyntax, iterInfo, callerModel, callerBindings, state, output, bodyIndent);
        var loopCtx = new IteratorLoopContext(exitSlot, null, null, 0, 0);
        if (iterInfo.Syntax.Body is { } body)
            EmitIteratorStatements(body.Statements, iterInfo, iterBindings, state, loopCtx, emitConsumerForYieldedValue, output, bodyIndent);
        if (emitExitLabel && exitSlot.Used)
            output.Append(bodyIndent).Append(exitSlot.Name).Append(":;").Append(state.NewLine);
        output.Append(indent).Append('}').Append(state.NewLine);
        state.ActiveIterators.Remove(iterInfo.Symbol.OriginalDefinition);
    }

    private static Dictionary<ISymbol, string> BindIteratorParameters(
        InvocationExpressionSyntax callSyntax,
        YieldIteratorInfo iterInfo,
        SemanticModel callerModel,
        Dictionary<ISymbol, string> callerBindings,
        InlineState state,
        StringBuilder output,
        string indent)
    {
        var iterBindings = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
        var argExprs = MapArgumentsToParameters(callSyntax, iterInfo.Symbol);
        var paramIdx = 0;
        foreach (var param in iterInfo.Symbol.Parameters)
        {
            var argName = state.NextTemp("c2c_arg_" + param.Name);
            iterBindings[param] = argName;
            var pre = new List<string>();
            var rendered = argExprs[paramIdx] is { } expr
                ? LowerExpr(expr, callerModel, callerBindings, state, pre)
                : param.HasExplicitDefaultValue
                    ? MarkedLiteralFormatter.Format(param.ExplicitDefaultValue, param.Type)
                    : "{}";
            EmitPreLines(pre, output, indent, state.NewLine);
            output.Append(indent).Append(state.FormatType(param.Type)).Append(' ').Append(argName)
                .Append(" = ").Append(rendered).Append(';').Append(state.NewLine);
            paramIdx++;
        }
        return iterBindings;
    }

    private static ExpressionSyntax?[] MapArgumentsToParameters(InvocationExpressionSyntax call, IMethodSymbol method)
    {
        var mapped = new ExpressionSyntax?[method.Parameters.Length];
        var argIdx = 0;
        foreach (var arg in call.ArgumentList.Arguments)
        {
            if (arg.NameColon is { } named)
            {
                var foundIdx = FindParameterIndex(method.Parameters, named.Name.Identifier.ValueText);
                if (foundIdx >= 0)
                    mapped[foundIdx] = arg.Expression;
            }
            else if (argIdx < mapped.Length)
            {
                mapped[argIdx] = arg.Expression;
            }
            argIdx++;
        }
        return mapped;
    }

    private static int FindParameterIndex(ImmutableArray<IParameterSymbol> parameters, string name)
    {
        var idx = 0;
        foreach (var p in parameters)
        {
            if (string.Equals(p.Name, name, StringComparison.Ordinal))
                return idx;
            idx++;
        }
        return -1;
    }

    private static void EmitIteratorStatements(
        SyntaxList<StatementSyntax> statements,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        foreach (var stmt in statements)
            EmitIteratorStatement(stmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
    }

    private static void EmitIteratorStatement(
        StatementSyntax stmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        switch (stmt)
        {
            case YieldStatementSyntax yieldStmt:
                EmitYieldStatement(yieldStmt, iterInfo, iterBindings, state, loopCtx.YieldExitSlot, emitConsumer, output, indent);
                break;
            case BlockSyntax block:
                output.Append(indent).Append('{').Append(state.NewLine);
                EmitIteratorStatements(block.Statements, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent + "    ");
                output.Append(indent).Append('}').Append(state.NewLine);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                EmitLocalDeclaration(localDecl, iterInfo.Model, iterBindings, state, output, indent);
                break;
            case ExpressionStatementSyntax exprStmt:
                EmitExpressionStatement(exprStmt, iterInfo.Model, iterBindings, state, output, indent);
                break;
            case IfStatementSyntax ifStmt:
                EmitIteratorIf(ifStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case ForStatementSyntax forStmt:
                EmitIteratorFor(forStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitIteratorWhile(whileStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case DoStatementSyntax doStmt:
                EmitIteratorDo(doStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case ForEachStatementSyntax feStmt:
                EmitIteratorForEach(feStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            default:
                EmitIteratorControlOrRefuse(stmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
        }
    }

    private static void EmitIteratorControlOrRefuse(
        StatementSyntax stmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        switch (stmt)
        {
            case SwitchStatementSyntax switchStmt:
                EmitIteratorSwitch(switchStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case BreakStatementSyntax:
                EmitIteratorBreak(loopCtx, state.NewLine, output, indent);
                break;
            case ContinueStatementSyntax:
                EmitIteratorContinue(loopCtx, state.NewLine, output, indent);
                break;
            case CheckedStatementSyntax checkedStmt when checkedStmt.IsKind(SyntaxKind.UncheckedStatement):
                EmitIteratorStatement(checkedStmt.Block, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case LockStatementSyntax lockStmt:
                EmitIteratorStatement(lockStmt.Statement, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
                break;
            case EmptyStatementSyntax:
                break;
            default:
                RefuseIterator(
                    iterInfo.Symbol,
                    state.CallerSymbol,
                    stmt.GetLocation(),
                    "unsupported statement '" + stmt.Kind().ToString() + "' inside yield iterator",
                    "Simplify the iterator body to plain loops, branches, and yield statements",
                    state.Context);
                break;
        }
    }

    private static void EmitIteratorBreak(IteratorLoopContext loopCtx, string nl, StringBuilder output, string indent)
    {
        if (loopCtx.LocalLoopDepth == 0 && loopCtx.LocalSwitchDepth == 0 && loopCtx.LocalBreakSlot is { } brk)
        {
            brk.Used = true;
            output.Append(indent).Append("goto ").Append(brk.Name).Append(';').Append(nl);
            return;
        }
        output.Append(indent).Append("break;").Append(nl);
    }

    private static void EmitIteratorContinue(IteratorLoopContext loopCtx, string nl, StringBuilder output, string indent)
    {
        if (loopCtx.LocalLoopDepth == 0 && loopCtx.LocalContinueSlot is { } cont)
        {
            cont.Used = true;
            output.Append(indent).Append("goto ").Append(cont.Name).Append(';').Append(nl);
            return;
        }
        output.Append(indent).Append("continue;").Append(nl);
    }

    private static void EmitYieldStatement(
        YieldStatementSyntax yieldStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        LabelSlot exitSlot,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        if (yieldStmt.IsKind(SyntaxKind.YieldBreakStatement))
        {
            exitSlot.Used = true;
            output.Append(indent).Append("goto ").Append(exitSlot.Name).Append(';').Append(state.NewLine);
            return;
        }
        if (yieldStmt.Expression is null)
            return;
        var pre = new List<string>();
        var valueExpr = LowerExpr(yieldStmt.Expression, iterInfo.Model, iterBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        var stepContSlot = new LabelSlot(state.NextTemp("c2c_yield_cont"));
        emitConsumer(valueExpr, stepContSlot, exitSlot, output, indent);
        if (stepContSlot.Used)
            output.Append(indent).Append(stepContSlot.Name).Append(":;").Append(state.NewLine);
    }

    private static void EmitIteratorIf(
        IfStatementSyntax ifStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var cond = LowerExpr(ifStmt.Condition, iterInfo.Model, iterBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        output.Append(indent).Append("if (").Append(cond).Append(')').Append(state.NewLine);
        var thenIndent = ifStmt.Statement is BlockSyntax ? indent : indent + "    ";
        EmitIteratorStatement(ifStmt.Statement, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, thenIndent);
        if (ifStmt.Else is not null)
        {
            output.Append(indent).Append("else").Append(state.NewLine);
            var elseIndent = ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ";
            EmitIteratorStatement(ifStmt.Else.Statement, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, elseIndent);
        }
    }

    private static void EmitIteratorFor(
        ForStatementSyntax forStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var initPre = new List<string>();
        var condPre = new List<string>();
        var incPre = new List<string>();
        var init = BuildForInitializer(forStmt, iterInfo.Model, iterBindings, state, initPre);
        var cond = forStmt.Condition is null ? string.Empty : LowerExpr(forStmt.Condition, iterInfo.Model, iterBindings, state, condPre);
        var inc = BuildForIncrementors(forStmt, iterInfo.Model, iterBindings, state, incPre);
        var nestedCtx = loopCtx with { LocalLoopDepth = loopCtx.LocalLoopDepth + 1 };
        if (condPre.Count == 0 && incPre.Count == 0)
        {
            EmitPreLines(initPre, output, indent, state.NewLine);
            output.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(state.NewLine);
            var bodyIndent = forStmt.Statement is BlockSyntax ? indent : indent + "    ";
            EmitIteratorStatement(forStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, bodyIndent);
            return;
        }
        EmitGuardedForShell(initPre, init, condPre, cond, incPre, inc, state, output, indent, (sb, loopIndent) =>
            EmitIteratorStatement(forStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, sb, loopIndent));
    }

    private static void EmitGuardedForShell(
        List<string> initPre,
        string init,
        List<string> condPre,
        string cond,
        List<string> incPre,
        string inc,
        InlineState state,
        StringBuilder output,
        string indent,
        Action<StringBuilder, string> emitBody)
    {
        output.Append(indent).Append('{').Append(state.NewLine);
        var scopeIndent = indent + "    ";
        EmitPreLines(initPre, output, scopeIndent, state.NewLine);
        if (!string.IsNullOrEmpty(init))
            output.Append(scopeIndent).Append(init).Append(';').Append(state.NewLine);
        var firstVar = state.NextTemp("c2c_first");
        output.Append(scopeIndent).Append("bool ").Append(firstVar).Append(" = true;").Append(state.NewLine);
        output.Append(scopeIndent).Append("while (true)").Append(state.NewLine);
        output.Append(scopeIndent).Append('{').Append(state.NewLine);
        var bodyIndent = scopeIndent + "    ";
        if (incPre.Count > 0 || !string.IsNullOrEmpty(inc))
        {
            output.Append(bodyIndent).Append("if (!").Append(firstVar).Append(')').Append(state.NewLine);
            output.Append(bodyIndent).Append('{').Append(state.NewLine);
            EmitPreLines(incPre, output, bodyIndent + "    ", state.NewLine);
            if (!string.IsNullOrEmpty(inc))
                output.Append(bodyIndent).Append("    ").Append(inc).Append(';').Append(state.NewLine);
            output.Append(bodyIndent).Append('}').Append(state.NewLine);
        }
        output.Append(bodyIndent).Append(firstVar).Append(" = false;").Append(state.NewLine);
        EmitPreLines(condPre, output, bodyIndent, state.NewLine);
        if (!string.IsNullOrEmpty(cond))
            output.Append(bodyIndent).Append("if (!(").Append(cond).Append(")) break;").Append(state.NewLine);
        emitBody(output, bodyIndent);
        output.Append(scopeIndent).Append('}').Append(state.NewLine);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitIteratorWhile(
        WhileStatementSyntax whileStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpr(whileStmt.Condition, iterInfo.Model, iterBindings, state, condPre);
        var nestedCtx = loopCtx with { LocalLoopDepth = loopCtx.LocalLoopDepth + 1 };
        if (condPre.Count == 0)
        {
            output.Append(indent).Append("while (").Append(cond).Append(')').Append(state.NewLine);
            var bodyIndent = whileStmt.Statement is BlockSyntax ? indent : indent + "    ";
            EmitIteratorStatement(whileStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, bodyIndent);
            return;
        }
        output.Append(indent).Append("while (true)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var innerIndent = indent + "    ";
        EmitPreLines(condPre, output, innerIndent, state.NewLine);
        output.Append(innerIndent).Append("if (!(").Append(cond).Append(")) break;").Append(state.NewLine);
        EmitIteratorStatement(whileStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, innerIndent);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitIteratorDo(
        DoStatementSyntax doStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpr(doStmt.Condition, iterInfo.Model, iterBindings, state, condPre);
        if (condPre.Count == 0)
        {
            output.Append(indent).Append("do").Append(state.NewLine);
            var bodyIndent = doStmt.Statement is BlockSyntax ? indent : indent + "    ";
            var nestedCtx = loopCtx with { LocalLoopDepth = loopCtx.LocalLoopDepth + 1 };
            EmitIteratorStatement(doStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, bodyIndent);
            output.Append(indent).Append("while (").Append(cond).Append(");").Append(state.NewLine);
            return;
        }
        var doCondSlot = new LabelSlot(state.NextTemp("c2c_do_cond"));
        var doCtx = new IteratorLoopContext(loopCtx.YieldExitSlot, null, doCondSlot, 0, 0);
        output.Append(indent).Append("while (true)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var innerIndent = indent + "    ";
        EmitIteratorStatement(doStmt.Statement, iterInfo, iterBindings, state, doCtx, emitConsumer, output, innerIndent);
        if (doCondSlot.Used)
            output.Append(innerIndent).Append(doCondSlot.Name).Append(":;").Append(state.NewLine);
        EmitPreLines(condPre, output, innerIndent, state.NewLine);
        output.Append(innerIndent).Append("if (!(").Append(cond).Append(")) break;").Append(state.NewLine);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitIteratorForEach(
        ForEachStatementSyntax feStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        if (UnwrapParens(feStmt.Expression) is InvocationExpressionSyntax innerCall &&
            TryResolveYieldIteratorCall(innerCall, iterInfo.Model, state.Context, out var innerIter))
        {
            var innerExit = new LabelSlot(state.NextTemp("c2c_yield_end"));
            var elemType = iterInfo.Model.GetTypeInfo(feStmt.Type).Type ?? innerIter.ElementType;
            var itemSym = iterInfo.Model.GetDeclaredSymbol(feStmt);
            EmitDriverInternal(
                innerCall,
                innerIter,
                iterInfo.Model,
                iterBindings,
                state,
                innerExit,
                emitExitLabel: true,
                (valExpr, innerCont, innerBrk, sb, bodyIndent) =>
                {
                    var itemName = itemSym is not null ? BindLocal(itemSym, iterBindings, state) : feStmt.Identifier.ValueText;
                    var nestedCtx = new IteratorLoopContext(loopCtx.YieldExitSlot, innerBrk, innerCont, 0, 0);
                    sb.Append(bodyIndent).Append('{').Append(state.NewLine);
                    sb.Append(bodyIndent).Append("    ").Append(state.FormatType(elemType)).Append(' ').Append(itemName)
                        .Append(" = ").Append(valExpr).Append(';').Append(state.NewLine);
                    EmitIteratorStatement(feStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, sb, bodyIndent + "    ");
                    sb.Append(bodyIndent).Append('}').Append(state.NewLine);
                },
                output,
                indent);
            return;
        }
        EmitPlainSequenceForEachInIterator(feStmt, iterInfo, iterBindings, state, loopCtx, emitConsumer, output, indent);
    }

    private static void EmitPlainSequenceForEachInIterator(
        ForEachStatementSyntax feStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var src = LowerExpr(feStmt.Expression, iterInfo.Model, iterBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        var idx = state.NextTemp("c2c_i");
        var elemType = iterInfo.Model.GetTypeInfo(feStmt.Type).Type ?? state.Context.Compilation.GetSpecialType(SpecialType.System_Int32);
        var itemSym = iterInfo.Model.GetDeclaredSymbol(feStmt);
        var itemName = itemSym is not null ? BindLocal(itemSym, iterBindings, state) : feStmt.Identifier.ValueText;
        output.Append(indent).Append("for (int ").Append(idx).Append(" = 0; ").Append(idx).Append(" < ")
            .Append(src).Append("_length; ").Append(idx).Append("++)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        output.Append(indent).Append("    ").Append(state.FormatType(elemType)).Append(' ').Append(itemName)
            .Append(" = ").Append(src).Append('[').Append(idx).Append("];").Append(state.NewLine);
        var nestedCtx = loopCtx with { LocalLoopDepth = loopCtx.LocalLoopDepth + 1 };
        EmitIteratorStatement(feStmt.Statement, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, indent + "    ");
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitIteratorSwitch(
        SwitchStatementSyntax switchStmt,
        YieldIteratorInfo iterInfo,
        Dictionary<ISymbol, string> iterBindings,
        InlineState state,
        IteratorLoopContext loopCtx,
        Action<string, LabelSlot, LabelSlot, StringBuilder, string> emitConsumer,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var expr = LowerExpr(switchStmt.Expression, iterInfo.Model, iterBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        output.Append(indent).Append("switch (").Append(expr).Append(')').Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var nestedCtx = loopCtx with { LocalSwitchDepth = loopCtx.LocalSwitchDepth + 1 };
        foreach (var section in switchStmt.Sections)
        {
            foreach (var label in section.Labels)
                EmitSwitchLabel(label, iterInfo.Model, iterBindings, state, output, indent + "    ");
            EmitIteratorStatements(section.Statements, iterInfo, iterBindings, state, nestedCtx, emitConsumer, output, indent + "        ");
        }
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitConsumerStatement(
        StatementSyntax stmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        switch (stmt)
        {
            case BlockSyntax block:
                output.Append(indent).Append('{').Append(state.NewLine);
                foreach (var s in block.Statements)
                    EmitConsumerStatement(s, model, bindings, state, ctx, output, indent + "    ");
                output.Append(indent).Append('}').Append(state.NewLine);
                break;
            case BreakStatementSyntax:
                EmitConsumerBreak(ctx, state.NewLine, output, indent);
                break;
            case ContinueStatementSyntax:
                EmitConsumerContinue(ctx, state.NewLine, output, indent);
                break;
            case LocalDeclarationStatementSyntax localDecl:
                EmitLocalDeclaration(localDecl, model, bindings, state, output, indent);
                break;
            case ExpressionStatementSyntax exprStmt:
                EmitExpressionStatement(exprStmt, model, bindings, state, output, indent);
                break;
            case IfStatementSyntax ifStmt:
                EmitConsumerIf(ifStmt, model, bindings, state, ctx, output, indent);
                break;
            default:
                EmitConsumerLoopOrReturn(stmt, model, bindings, state, ctx, output, indent);
                break;
        }
    }

    private static void EmitConsumerBreak(ConsumerLoopContext ctx, string nl, StringBuilder output, string indent)
    {
        if (ctx.LoopDepth == 0 && ctx.SwitchDepth == 0 && ctx.UseGotoForBreak)
        {
            ctx.BreakSlot.Used = true;
            output.Append(indent).Append("goto ").Append(ctx.BreakSlot.Name).Append(';').Append(nl);
            return;
        }
        output.Append(indent).Append("break;").Append(nl);
    }

    private static void EmitConsumerContinue(ConsumerLoopContext ctx, string nl, StringBuilder output, string indent)
    {
        if (ctx.LoopDepth == 0 && ctx.UseGotoForContinue)
        {
            ctx.ContinueSlot.Used = true;
            output.Append(indent).Append("goto ").Append(ctx.ContinueSlot.Name).Append(';').Append(nl);
            return;
        }
        output.Append(indent).Append("continue;").Append(nl);
    }

    private static void EmitConsumerIf(
        IfStatementSyntax ifStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var cond = LowerExpr(ifStmt.Condition, model, bindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        output.Append(indent).Append("if (").Append(cond).Append(')').Append(state.NewLine);
        var thenIndent = ifStmt.Statement is BlockSyntax ? indent : indent + "    ";
        EmitConsumerStatement(ifStmt.Statement, model, bindings, state, ctx, output, thenIndent);
        if (ifStmt.Else is not null)
        {
            output.Append(indent).Append("else").Append(state.NewLine);
            var elseIndent = ifStmt.Else.Statement is BlockSyntax ? indent : indent + "    ";
            EmitConsumerStatement(ifStmt.Else.Statement, model, bindings, state, ctx, output, elseIndent);
        }
    }

    private static void EmitConsumerLoopOrReturn(
        StatementSyntax stmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        switch (stmt)
        {
            case ForStatementSyntax forStmt:
                EmitConsumerFor(forStmt, model, bindings, state, ctx, output, indent);
                break;
            case WhileStatementSyntax whileStmt:
                EmitConsumerWhile(whileStmt, model, bindings, state, ctx, output, indent);
                break;
            case DoStatementSyntax doStmt:
                EmitConsumerDo(doStmt, model, bindings, state, ctx, output, indent);
                break;
            case SwitchStatementSyntax switchStmt:
                EmitConsumerSwitch(switchStmt, model, bindings, state, ctx, output, indent);
                break;
            case ReturnStatementSyntax retStmt:
                EmitConsumerReturn(retStmt, model, bindings, state, output, indent);
                break;
            case EmptyStatementSyntax:
                break;
            default:
                state.Context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    stmt.GetLocation(),
                    stmt.Kind().ToString()));
                break;
        }
    }

    private static void EmitConsumerFor(
        ForStatementSyntax forStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        var initPre = new List<string>();
        var condPre = new List<string>();
        var incPre = new List<string>();
        var init = BuildForInitializer(forStmt, model, bindings, state, initPre);
        var cond = forStmt.Condition is null ? string.Empty : LowerExpr(forStmt.Condition, model, bindings, state, condPre);
        var inc = BuildForIncrementors(forStmt, model, bindings, state, incPre);
        var nestedCtx = ctx with { LoopDepth = ctx.LoopDepth + 1 };
        if (condPre.Count == 0 && incPre.Count == 0)
        {
            EmitPreLines(initPre, output, indent, state.NewLine);
            output.Append(indent).Append("for (").Append(init).Append("; ").Append(cond).Append("; ").Append(inc).Append(')').Append(state.NewLine);
            var bodyIndent = forStmt.Statement is BlockSyntax ? indent : indent + "    ";
            EmitConsumerStatement(forStmt.Statement, model, bindings, state, nestedCtx, output, bodyIndent);
            return;
        }
        EmitGuardedForShell(initPre, init, condPre, cond, incPre, inc, state, output, indent, (sb, loopIndent) =>
            EmitConsumerStatement(forStmt.Statement, model, bindings, state, nestedCtx, sb, loopIndent));
    }

    private static void EmitConsumerWhile(
        WhileStatementSyntax whileStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpr(whileStmt.Condition, model, bindings, state, condPre);
        var nestedCtx = ctx with { LoopDepth = ctx.LoopDepth + 1 };
        if (condPre.Count == 0)
        {
            output.Append(indent).Append("while (").Append(cond).Append(')').Append(state.NewLine);
            var bodyIndent = whileStmt.Statement is BlockSyntax ? indent : indent + "    ";
            EmitConsumerStatement(whileStmt.Statement, model, bindings, state, nestedCtx, output, bodyIndent);
            return;
        }
        output.Append(indent).Append("while (true)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var innerIndent = indent + "    ";
        EmitPreLines(condPre, output, innerIndent, state.NewLine);
        output.Append(innerIndent).Append("if (!(").Append(cond).Append(")) break;").Append(state.NewLine);
        EmitConsumerStatement(whileStmt.Statement, model, bindings, state, nestedCtx, output, innerIndent);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitConsumerDo(
        DoStatementSyntax doStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        var condPre = new List<string>();
        var cond = LowerExpr(doStmt.Condition, model, bindings, state, condPre);
        if (condPre.Count == 0)
        {
            output.Append(indent).Append("do").Append(state.NewLine);
            var bodyIndent = doStmt.Statement is BlockSyntax ? indent : indent + "    ";
            EmitConsumerStatement(doStmt.Statement, model, bindings, state, ctx with { LoopDepth = ctx.LoopDepth + 1 }, output, bodyIndent);
            output.Append(indent).Append("while (").Append(cond).Append(");").Append(state.NewLine);
            return;
        }
        var doCondSlot = new LabelSlot(state.NextTemp("c2c_do_cond"));
        var doCtx = new ConsumerLoopContext(ctx.BreakSlot, doCondSlot, UseGotoForBreak: false, UseGotoForContinue: true, LoopDepth: 0, SwitchDepth: 0);
        output.Append(indent).Append("while (true)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var innerIndent = indent + "    ";
        EmitConsumerStatement(doStmt.Statement, model, bindings, state, doCtx, output, innerIndent);
        if (doCondSlot.Used)
            output.Append(innerIndent).Append(doCondSlot.Name).Append(":;").Append(state.NewLine);
        EmitPreLines(condPre, output, innerIndent, state.NewLine);
        output.Append(innerIndent).Append("if (!(").Append(cond).Append(")) break;").Append(state.NewLine);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitConsumerSwitch(
        SwitchStatementSyntax switchStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        ConsumerLoopContext ctx,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var expr = LowerExpr(switchStmt.Expression, model, bindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        output.Append(indent).Append("switch (").Append(expr).Append(')').Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var nestedCtx = ctx with { SwitchDepth = ctx.SwitchDepth + 1 };
        foreach (var section in switchStmt.Sections)
        {
            foreach (var label in section.Labels)
                EmitSwitchLabel(label, model, bindings, state, output, indent + "    ");
            foreach (var s in section.Statements)
                EmitConsumerStatement(s, model, bindings, state, nestedCtx, output, indent + "        ");
        }
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitConsumerReturn(
        ReturnStatementSyntax retStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        StringBuilder output,
        string indent)
    {
        if (retStmt.Expression is null)
        {
            output.Append(indent).Append("return;").Append(state.NewLine);
            return;
        }
        var pre = new List<string>();
        var val = LowerExpr(retStmt.Expression, model, bindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        if (state.Options.IsEntryPoint)
        {
            output.Append(indent).Append("*result = ").Append(val).Append(';').Append(state.NewLine);
            output.Append(indent).Append("return;").Append(state.NewLine);
        }
        else
        {
            output.Append(indent).Append("return ").Append(val).Append(';').Append(state.NewLine);
        }
    }

    private static void EmitSwitchLabel(
        SwitchLabelSyntax label,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        StringBuilder output,
        string indent)
    {
        switch (label)
        {
            case CaseSwitchLabelSyntax caseLabel:
                var pre = new List<string>();
                var val = LowerExpr(caseLabel.Value, model, bindings, state, pre);
                output.Append(indent).Append("case ").Append(val).Append(':').Append(state.NewLine);
                break;
            case DefaultSwitchLabelSyntax:
                output.Append(indent).Append("default:").Append(state.NewLine);
                break;
            default:
                state.Context.Diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.NoTranslation,
                    label.GetLocation(),
                    label.ToString(),
                    "switch label '" + label.Kind().ToString() + "' inside yield/LINQ lowering is not supported",
                    "Use constant case labels or rewrite the switch as if/else statements"));
                break;
        }
    }

    private static void EmitLocalDeclaration(
        LocalDeclarationStatementSyntax localDecl,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        StringBuilder output,
        string indent)
    {
        if (localDecl.UsingKeyword.IsKind(SyntaxKind.UsingKeyword))
        {
            state.Context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                localDecl.GetLocation(),
                localDecl.ToString(),
                "using declarations inside yield/LINQ lowering are not supported",
                "Remove the using declaration or handle resource disposal outside the marked method"));
            return;
        }
        foreach (var variable in localDecl.Declaration.Variables)
        {
            var local = model.GetDeclaredSymbol(variable) as ILocalSymbol;
            var type = local?.Type ?? model.GetTypeInfo(localDecl.Declaration.Type).Type ?? state.Context.Compilation.GetSpecialType(SpecialType.System_Int32);
            var name = local is not null ? BindLocal(local, bindings, state) : variable.Identifier.ValueText;
            if (variable.Initializer is null)
            {
                output.Append(indent).Append(state.FormatType(type)).Append(' ').Append(name).Append(" = {};").Append(state.NewLine);
                continue;
            }
            var pre = new List<string>();
            var val = LowerExpr(variable.Initializer.Value, model, bindings, state, pre);
            EmitPreLines(pre, output, indent, state.NewLine);
            output.Append(indent).Append(state.FormatType(type)).Append(' ').Append(name).Append(" = ").Append(val).Append(';').Append(state.NewLine);
        }
    }

    private static void EmitExpressionStatement(
        ExpressionStatementSyntax exprStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var text = LowerExpr(exprStmt.Expression, model, bindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        if (!string.IsNullOrEmpty(text))
            output.Append(indent).Append(text).Append(';').Append(state.NewLine);
    }

    private static string BuildForInitializer(
        ForStatementSyntax forStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        if (forStmt.Declaration is { Variables.Count: > 0 } decl)
        {
            var type = model.GetTypeInfo(decl.Type).Type ?? state.Context.Compilation.GetSpecialType(SpecialType.System_Int32);
            var sb = new StringBuilder();
            sb.Append(state.FormatType(type)).Append(' ');
            var first = true;
            foreach (var v in decl.Variables)
            {
                if (!first)
                    sb.Append(", ");
                first = false;
                var local = model.GetDeclaredSymbol(v) as ILocalSymbol;
                var name = local is not null ? BindLocal(local, bindings, state) : v.Identifier.ValueText;
                var val = v.Initializer is null ? "{}" : LowerExpr(v.Initializer.Value, model, bindings, state, pre);
                sb.Append(name).Append(" = ").Append(val);
            }
            return sb.ToString();
        }
        return JoinExpressions(forStmt.Initializers, model, bindings, state, pre);
    }

    private static string BuildForIncrementors(
        ForStatementSyntax forStmt,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre) =>
        JoinExpressions(forStmt.Incrementors, model, bindings, state, pre);

    private static string JoinExpressions(
        SeparatedSyntaxList<ExpressionSyntax> expressions,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        if (expressions.Count == 0)
            return string.Empty;
        var sb = new StringBuilder();
        var first = true;
        foreach (var e in expressions)
        {
            if (!first)
                sb.Append(", ");
            first = false;
            sb.Append(LowerExpr(e, model, bindings, state, pre));
        }
        return sb.ToString();
    }

    private static string BindLocal(ISymbol symbol, Dictionary<ISymbol, string> bindings, InlineState state)
    {
        var name = state.NextTemp("c2c_it_" + symbol.Name);
        bindings[symbol] = name;
        return name;
    }

    private static string LowerExpr(
        ExpressionSyntax expr,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        if (state.Options.LowerExpression is { } custom)
            return custom(expr, model, bindings, pre);
        return LowerExprDefault(expr, model, bindings, state, pre);
    }

    private static string LowerExprDefault(
        ExpressionSyntax expr,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        return expr switch
        {
            ParenthesizedExpressionSyntax p => "(" + LowerExprDefault(p.Expression, model, bindings, state, pre) + ")",
            LiteralExpressionSyntax lit => LowerLiteral(lit, model),
            IdentifierNameSyntax id => LowerIdentifier(id, model, bindings),
            DefaultExpressionSyntax => "{}",
            BinaryExpressionSyntax bin => LowerBinary(bin, model, bindings, state, pre),
            PrefixUnaryExpressionSyntax pfx => LowerPrefix(pfx, model, bindings, state, pre),
            PostfixUnaryExpressionSyntax pfx => LowerPostfix(pfx, model, bindings, state, pre),
            AssignmentExpressionSyntax assign => LowerAssignment(assign, model, bindings, state, pre),
            ConditionalExpressionSyntax cond => "((" + LowerExprDefault(cond.Condition, model, bindings, state, pre) + ") ? (" + LowerExprDefault(cond.WhenTrue, model, bindings, state, pre) + ") : (" + LowerExprDefault(cond.WhenFalse, model, bindings, state, pre) + "))",
            CastExpressionSyntax cast => LowerCast(cast, model, bindings, state, pre),
            ElementAccessExpressionSyntax elem => LowerExprDefault(elem.Expression, model, bindings, state, pre) + "[" + LowerExprDefault(elem.ArgumentList.Arguments[0].Expression, model, bindings, state, pre) + "]",
            MemberAccessExpressionSyntax ma => LowerMemberAccess(ma, model, bindings, state, pre),
            _ => expr.ToString()
        };
    }

    private static string LowerLiteral(LiteralExpressionSyntax lit, SemanticModel model)
    {
        if (lit.IsKind(SyntaxKind.NullLiteralExpression))
            return "nullptr";
        var constant = model.GetConstantValue(lit);
        var type = model.GetTypeInfo(lit).Type ?? model.GetTypeInfo(lit).ConvertedType;
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, type);
        return lit.Token.Text.Replace("_", string.Empty, StringComparison.Ordinal);
    }

    private static string LowerIdentifier(IdentifierNameSyntax id, SemanticModel model, Dictionary<ISymbol, string> bindings)
    {
        var sym = model.GetSymbolInfo(id).Symbol;
        if (sym is not null && bindings.TryGetValue(sym, out var bound))
            return bound;
        if (sym is IFieldSymbol { IsStatic: true, HasConstantValue: true } field)
            return MarkedLiteralFormatter.Format(field.ConstantValue, field.Type);
        return id.Identifier.ValueText;
    }

    private static string LowerBinary(
        BinaryExpressionSyntax bin,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var left = LowerExprDefault(bin.Left, model, bindings, state, pre);
        var right = LowerExprDefault(bin.Right, model, bindings, state, pre);
        var resType = model.GetTypeInfo(bin).Type;
        var lType = model.GetTypeInfo(bin.Left).Type;
        var rType = model.GetTypeInfo(bin.Right).Type;
        var isDouble = resType?.SpecialType == SpecialType.System_Double || lType?.SpecialType == SpecialType.System_Double || rType?.SpecialType == SpecialType.System_Double;
        var isFloat = !isDouble && (resType?.SpecialType == SpecialType.System_Single || lType?.SpecialType == SpecialType.System_Single || rType?.SpecialType == SpecialType.System_Single);
        if (isDouble || isFloat)
            return LowerFloatingBinary(bin.Kind(), left, right, isDouble, bin.OperatorToken.Text);
        if (TryLowerIntegralBinary(bin, resType ?? lType, left, right, state, pre, out var intRes))
            return intRes;
        return "(" + left + " " + bin.OperatorToken.Text + " " + right + ")";
    }

    private static string LowerFloatingBinary(SyntaxKind kind, string left, string right, bool isDouble, string op) =>
        kind switch
        {
            SyntaxKind.AddExpression => (isDouble ? "__dadd_rn(" : "__fadd_rn(") + left + ", " + right + ")",
            SyntaxKind.SubtractExpression => (isDouble ? "__dsub_rn(" : "__fsub_rn(") + left + ", " + right + ")",
            SyntaxKind.MultiplyExpression => (isDouble ? "__dmul_rn(" : "__fmul_rn(") + left + ", " + right + ")",
            SyntaxKind.DivideExpression => (isDouble ? "__ddiv_rn(" : "__fdiv_rn(") + left + ", " + right + ")",
            SyntaxKind.ModuloExpression => (isDouble ? "fmod(" : "fmodf(") + left + ", " + right + ")",
            _ => "(" + left + " " + op + " " + right + ")"
        };

    private static bool TryLowerIntegralBinary(
        BinaryExpressionSyntax bin,
        ITypeSymbol? type,
        string left,
        string right,
        InlineState state,
        List<string> pre,
        out string rendered)
    {
        rendered = string.Empty;
        if (type is null || !CudaMarkedMethodTranspiler.IsIntegralType(type))
            return false;
        var is64 = type.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        var isSigned = type.SpecialType is SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64;
        if (bin.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression)
        {
            rendered = EmitGuardedDivRem(bin.GetLocation(), bin.IsKind(SyntaxKind.DivideExpression), type, is64, isSigned, left, right, state, pre);
            return true;
        }
        if (!isSigned)
            return false;
        var p = is64 ? "i64" : "i32";
        switch (bin.Kind())
        {
            case SyntaxKind.AddExpression:
                state.Context.UsesIntHelpers = true;
                rendered = "csharp2cuda_" + p + "_add(" + left + ", " + right + ")";
                return true;
            case SyntaxKind.SubtractExpression:
                state.Context.UsesIntHelpers = true;
                rendered = "csharp2cuda_" + p + "_sub(" + left + ", " + right + ")";
                return true;
            case SyntaxKind.MultiplyExpression:
                state.Context.UsesIntHelpers = true;
                rendered = "csharp2cuda_" + p + "_mul(" + left + ", " + right + ")";
                return true;
            default:
                return false;
        }
    }

    private static string EmitGuardedDivRem(
        Location location,
        bool isDivide,
        ITypeSymbol type,
        bool is64,
        bool isSigned,
        string left,
        string right,
        InlineState state,
        List<string> pre)
    {
        var lTemp = state.NextTemp("c2c_l");
        var rTemp = state.NextTemp("c2c_r");
        var cType = state.FormatType(type);
        var line = location.GetLineSpan().StartLinePosition.Line + 1;
        var divCode = state.Context.RegisterError("DivideByZeroException", line, "Attempted to divide by zero.");
        pre.Add(cType + " " + lTemp + " = " + left + ";");
        pre.Add(cType + " " + rTemp + " = " + right + ";");
        pre.Add("if (" + rTemp + " == 0) " + state.BuildErrorAction(divCode));
        if (isSigned)
        {
            var ovCode = state.Context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
            var minLit = is64 ? "(-9223372036854775807LL - 1LL)" : "(-2147483647 - 1)";
            var negOne = is64 ? "-1LL" : "-1";
            pre.Add("if (" + lTemp + " == " + minLit + " && " + rTemp + " == " + negOne + ") " + state.BuildErrorAction(ovCode));
        }
        return "(" + lTemp + (isDivide ? " / " : " % ") + rTemp + ")";
    }

    private static string LowerPrefix(
        PrefixUnaryExpressionSyntax pfx,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var constant = model.GetConstantValue(pfx);
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, model.GetTypeInfo(pfx).Type);
        var op = LowerExprDefault(pfx.Operand, model, bindings, state, pre);
        var type = model.GetTypeInfo(pfx.Operand).Type;
        if (pfx.IsKind(SyntaxKind.UnaryMinusExpression) && type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            state.Context.UsesIntHelpers = true;
            return "csharp2cuda_" + (type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32") + "_neg(" + op + ")";
        }
        return "(" + pfx.OperatorToken.Text + op + ")";
    }

    private static string LowerPostfix(
        PostfixUnaryExpressionSyntax pfx,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var op = LowerExprDefault(pfx.Operand, model, bindings, state, pre);
        var type = model.GetTypeInfo(pfx.Operand).Type;
        if (pfx.Kind() is SyntaxKind.PostIncrementExpression or SyntaxKind.PostDecrementExpression &&
            type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            state.Context.UsesIntHelpers = true;
            var p = type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
            var fn = pfx.IsKind(SyntaxKind.PostIncrementExpression) ? "post_inc" : "post_dec";
            return "csharp2cuda_" + p + "_" + fn + "(" + op + ")";
        }
        return "(" + op + pfx.OperatorToken.Text + ")";
    }

    private static string LowerAssignment(
        AssignmentExpressionSyntax assign,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var lhs = LowerExprDefault(assign.Left, model, bindings, state, pre);
        var rhs = LowerExprDefault(assign.Right, model, bindings, state, pre);
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
            return lhs + " = " + rhs;
        var lType = model.GetTypeInfo(assign.Left).Type;
        if (lType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single)
        {
            var isDouble = lType.SpecialType == SpecialType.System_Double;
            var kind = assign.Kind() switch
            {
                SyntaxKind.AddAssignmentExpression => SyntaxKind.AddExpression,
                SyntaxKind.SubtractAssignmentExpression => SyntaxKind.SubtractExpression,
                SyntaxKind.MultiplyAssignmentExpression => SyntaxKind.MultiplyExpression,
                SyntaxKind.DivideAssignmentExpression => SyntaxKind.DivideExpression,
                _ => SyntaxKind.None
            };
            return lhs + " = " + LowerFloatingBinary(kind, lhs, rhs, isDouble, "=");
        }
        if (lType?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64 &&
            assign.Kind() is SyntaxKind.AddAssignmentExpression or SyntaxKind.SubtractAssignmentExpression or SyntaxKind.MultiplyAssignmentExpression)
        {
            state.Context.UsesIntHelpers = true;
            var p = lType.SpecialType == SpecialType.System_Int64 ? "i64" : "i32";
            var fn = assign.IsKind(SyntaxKind.AddAssignmentExpression) ? "add" : assign.IsKind(SyntaxKind.SubtractAssignmentExpression) ? "sub" : "mul";
            return lhs + " = csharp2cuda_" + p + "_" + fn + "(" + lhs + ", " + rhs + ")";
        }
        return lhs + " " + assign.OperatorToken.Text + " " + rhs;
    }

    private static string LowerCast(
        CastExpressionSyntax cast,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var target = model.GetTypeInfo(cast.Type).Type;
        var operand = LowerExprDefault(cast.Expression, model, bindings, state, pre);
        if (target is null)
            return operand;
        return "((" + state.FormatType(target) + ")(" + operand + "))";
    }

    private static string LowerMemberAccess(
        MemberAccessExpressionSyntax ma,
        SemanticModel model,
        Dictionary<ISymbol, string> bindings,
        InlineState state,
        List<string> pre)
    {
        var sym = model.GetSymbolInfo(ma).Symbol;
        if (sym is IFieldSymbol { IsStatic: true, HasConstantValue: true } field)
            return MarkedLiteralFormatter.Format(field.ConstantValue, field.Type);
        var target = LowerExprDefault(ma.Expression, model, bindings, state, pre);
        var name = ma.Name.Identifier.ValueText;
        if (string.Equals(name, "Count", StringComparison.Ordinal))
        {
            var targetSym = model.GetSymbolInfo(ma.Expression).Symbol;
            if (targetSym is ILocalSymbol localSym && CudaMarkedMethodTranspiler.IsListType(localSym.Type))
                return target + ".count";
            return target + "_length";
        }
        if (string.Equals(name, "Length", StringComparison.Ordinal))
            return target + "_length";
        return target + "." + name;
    }

    private static void ValidateBodyIteratorUses(
        SyntaxNode body,
        IMethodSymbol methodSymbol,
        SemanticModel model,
        MarkedContext context)
    {
        foreach (var inv in body.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
        {
            if (!TryResolveYieldIteratorCall(inv, model, context, out var iterInfo))
                continue;
            if (IsRecursiveIterator(iterInfo, context))
            {
                RefuseIterator(
                    iterInfo.Symbol,
                    methodSymbol,
                    inv.GetLocation(),
                    "recursive yield iterator cannot be inlined",
                    "Rewrite the iterator without recursion",
                    context);
                continue;
            }
            if (!IsDirectNonEscapingIteratorUse(inv, model))
            {
                RefuseIterator(
                    iterInfo.Symbol,
                    methodSymbol,
                    inv.GetLocation(),
                    "escaping or stored yield iterator enumerator is not supported",
                    "Consume the iterator directly in a foreach loop or a LINQ terminal chain",
                    context);
            }
        }
    }

    private static bool IsDirectNonEscapingIteratorUse(InvocationExpressionSyntax inv, SemanticModel model)
    {
        SyntaxNode current = inv;
        while (current.Parent is ParenthesizedExpressionSyntax paren)
            current = paren;
        if (current.Parent is ForEachStatementSyntax fe && ReferenceEquals(fe.Expression, current))
            return true;
        if (TryGetEnclosingLinqInvocation(current, model, out var parentInv))
            return IsLinqChainConsumedLocally(parentInv, model);
        return false;
    }

    private static bool IsLinqChainConsumedLocally(InvocationExpressionSyntax linqInv, SemanticModel model)
    {
        var current = linqInv;
        while (true)
        {
            SyntaxNode node = current;
            while (node.Parent is ParenthesizedExpressionSyntax paren)
                node = paren;
            if (TryGetEnclosingLinqInvocation(node, model, out var nextInv))
            {
                current = nextInv;
                continue;
            }
            if (node.Parent is ForEachStatementSyntax fe && ReferenceEquals(fe.Expression, node))
                return true;
            var outerSym = model.GetSymbolInfo(current).Symbol as IMethodSymbol;
            return outerSym is not null && !IsIteratorReturnType(outerSym.ReturnType);
        }
    }

    private static bool TryGetEnclosingLinqInvocation(
        SyntaxNode node,
        SemanticModel model,
        [NotNullWhen(true)] out InvocationExpressionSyntax? parentInv)
    {
        parentInv = null;
        if (node.Parent is MemberAccessExpressionSyntax ma &&
            ReferenceEquals(ma.Expression, node) &&
            ma.Parent is InvocationExpressionSyntax extInv &&
            model.GetSymbolInfo(extInv).Symbol is IMethodSymbol extMethod &&
            MarkedLinqLowerer.IsLinqEnumerableMethod(extMethod))
        {
            parentInv = extInv;
            return true;
        }
        if (node.Parent is ArgumentSyntax arg &&
            arg.Parent is ArgumentListSyntax argList &&
            argList.Arguments.Count > 0 &&
            ReferenceEquals(argList.Arguments[0], arg) &&
            argList.Parent is InvocationExpressionSyntax staticInv &&
            model.GetSymbolInfo(staticInv).Symbol is IMethodSymbol staticMethod &&
            MarkedLinqLowerer.IsLinqEnumerableMethod(staticMethod))
        {
            parentInv = staticInv;
            return true;
        }
        return false;
    }

    private static bool HasIteratorCycle(
        YieldIteratorInfo current,
        MarkedContext context,
        HashSet<IMethodSymbol> visiting,
        HashSet<IMethodSymbol> visited)
    {
        var key = current.Symbol.OriginalDefinition;
        if (visited.Contains(key))
            return false;
        if (!visiting.Add(key))
            return true;
        if (current.Syntax.Body is { } body)
        {
            foreach (var inv in body.DescendantNodes().OfType<InvocationExpressionSyntax>())
            {
                if (TryResolveYieldIteratorCall(inv, current.Model, context, out var callee) &&
                    HasIteratorCycle(callee, context, visiting, visited))
                {
                    return true;
                }
            }
        }
        visiting.Remove(key);
        visited.Add(key);
        return false;
    }

    private static bool ContainsYieldStatement(SyntaxNode root)
    {
        foreach (var node in root.DescendantNodes(static n => n is not LocalFunctionStatementSyntax))
        {
            if (node is YieldStatementSyntax)
                return true;
        }
        return false;
    }

    private static bool HasTryWrappingYield(SyntaxNode root)
    {
        foreach (var tryStmt in root.DescendantNodes(static n => n is not LocalFunctionStatementSyntax).OfType<TryStatementSyntax>())
        {
            if (ContainsYieldStatement(tryStmt))
                return true;
        }
        return false;
    }

    private static MethodDeclarationSyntax? FindMethodSyntax(IMethodSymbol method)
    {
        foreach (var syntaxRef in method.DeclaringSyntaxReferences)
        {
            if (syntaxRef.GetSyntax() is MethodDeclarationSyntax decl)
                return decl;
        }
        if (!SymbolEqualityComparer.Default.Equals(method, method.OriginalDefinition))
        {
            foreach (var syntaxRef in method.OriginalDefinition.DeclaringSyntaxReferences)
            {
                if (syntaxRef.GetSyntax() is MethodDeclarationSyntax decl)
                    return decl;
            }
        }
        return null;
    }

    private static void RefuseIterator(
        IMethodSymbol target,
        IMethodSymbol caller,
        Location location,
        string reason,
        string suggestion,
        MarkedContext context) =>
        context.RefuseMethod(target, caller, location, reason, suggestion);

    private static Dictionary<ISymbol, string> CopyBindings(IReadOnlyDictionary<ISymbol, string>? source)
    {
        var copy = new Dictionary<ISymbol, string>(SymbolEqualityComparer.Default);
        if (source is null)
            return copy;
        foreach (var pair in source)
            copy[pair.Key] = pair.Value;
        return copy;
    }

    private static void EmitPreLines(List<string> pre, StringBuilder output, string indent, string nl)
    {
        foreach (ref readonly var line in CollectionsMarshal.AsSpan(pre))
            output.Append(indent).Append(line).Append(nl);
        pre.Clear();
    }

    private static ExpressionSyntax UnwrapParens(ExpressionSyntax expr)
    {
        while (expr is ParenthesizedExpressionSyntax paren)
            expr = paren.Expression;
        return expr;
    }

    internal static string FormatTypeDefault(ITypeSymbol type, MarkedContext context)
    {
        if (CudaMarkedMethodTranspiler.IsNullableType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } nul)
        {
            context.UsesNullable = true;
            return "csharp2cuda_nullable<" + FormatTypeDefault(nul.TypeArguments[0], context) + ">";
        }
        if (CudaMarkedMethodTranspiler.IsListType(type) && type is INamedTypeSymbol { TypeArguments.Length: 1 } list)
        {
            context.UsesListHelper = true;
            return "csharp2cuda_list<" + FormatTypeDefault(list.TypeArguments[0], context) + ">";
        }
        if (type is IArrayTypeSymbol arr)
            return FormatTypeDefault(arr.ElementType, context) + "*";
        return type.SpecialType switch
        {
            SpecialType.System_Void => "void",
            SpecialType.System_Boolean => "bool",
            SpecialType.System_SByte => "signed char",
            SpecialType.System_Byte => "unsigned char",
            SpecialType.System_Int16 => "short",
            SpecialType.System_UInt16 or SpecialType.System_Char => "unsigned short",
            SpecialType.System_Int32 => "int",
            SpecialType.System_UInt32 => "unsigned int",
            SpecialType.System_Int64 => "long long",
            SpecialType.System_UInt64 => "unsigned long long",
            SpecialType.System_Single => "float",
            SpecialType.System_Double => "double",
            _ => type.Name
        };
    }
}
