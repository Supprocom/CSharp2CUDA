using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedLinqLowerer
{
    public const string CheckedArithHelpers = """
        static __device__ __forceinline__ int csharp2cuda_i32_add_checked(int a, int b, csharp2cuda_error* error, int ov_code = 1)
        {
            long long sum = (long long)a + (long long)b;
            if (sum < (-2147483647LL - 1LL) || sum > 2147483647LL)
            {
                csharp2cuda_throw(error, ov_code);
                return 0;
            }
            return (int)sum;
        }
        static __device__ __forceinline__ long long csharp2cuda_i64_add_checked(long long a, long long b, csharp2cuda_error* error, int ov_code = 1)
        {
            if ((b > 0LL && a > 9223372036854775807LL - b) || (b < 0LL && a < (-9223372036854775807LL - 1LL) - b))
            {
                csharp2cuda_throw(error, ov_code);
                return 0LL;
            }
            return a + b;
        }
        """;

    internal enum LinqSourceKind
    {
        Sequence,
        Range,
        YieldIterator
    }

    internal enum LinqStageKind
    {
        Where,
        Select,
        Take,
        Skip,
        Reverse,
        Zip,
        SelectMany
    }

    internal enum LinqTerminalKind
    {
        None,
        Sum,
        Average,
        Count,
        LongCount,
        Any,
        All,
        First,
        FirstOrDefault,
        Last,
        LastOrDefault,
        Min,
        Max,
        Aggregate,
        ToArray,
        ToList
    }

    internal sealed record LinqSource(
        LinqSourceKind Kind,
        ExpressionSyntax Syntax,
        ITypeSymbol ElementType,
        ExpressionSyntax? RangeStart,
        ExpressionSyntax? RangeCount,
        MarkedYieldInliner.YieldIteratorInfo? YieldInfo);

    internal sealed record LinqStage(
        LinqStageKind Kind,
        InvocationExpressionSyntax Invocation,
        ITypeSymbol InputElementType,
        ITypeSymbol OutputElementType,
        ExpressionSyntax? PrimaryArg,
        ExpressionSyntax? SecondaryArg);

    internal sealed record LinqTerminal(
        LinqTerminalKind Kind,
        InvocationExpressionSyntax? Invocation,
        ITypeSymbol InputElementType,
        ITypeSymbol ResultType,
        ExpressionSyntax? LambdaArg,
        ExpressionSyntax? SeedOrDefaultExpr,
        ExpressionSyntax? ResultSelectorExpr,
        bool HasPredicate);

    internal sealed record LinqChainPlan(
        LinqSource Source,
        ImmutableArray<LinqStage> Stages,
        LinqTerminal Terminal);

    internal sealed record LinqLowerResult(
        string ResultExpression,
        string? ResultLengthExpression,
        bool UsesCheckedIntHelpers,
        bool UsesMemoryArena,
        bool UsesListHelper,
        bool UsesError,
        bool UsesExactFloatOrder);

    internal sealed class LowerOptions
    {
        public Func<ExpressionSyntax, IReadOnlyDictionary<ISymbol, string>, List<string>, string>? LowerExpression { get; init; }
        public Func<ITypeSymbol, string>? FormatType { get; init; }
        public Func<string, string>? NextTemp { get; init; }
        public Func<int, string>? BuildErrorAction { get; init; }
        public bool IsEntryPoint { get; init; } = true;
        public string NewLine { get; init; } = "\n";
        public IReadOnlyDictionary<ISymbol, string>? OuterBindings { get; init; }
        public IReadOnlyDictionary<ISymbol, string>? LengthNames { get; init; }
        public IReadOnlySet<ISymbol>? LocalLists { get; init; }
        public IReadOnlySet<ISymbol>? LocalListRefs { get; init; }
        public IReadOnlySet<ISymbol>? WritableLists { get; init; }
    }

    private sealed class StageRuntimeVars
    {
        public string? IndexVar { get; set; }
        public string? LimitVar { get; set; }
        public string? CounterVar { get; set; }
        public string? ZipPtrExpr { get; set; }
        public string? ZipLenExpr { get; set; }
        public string? ZipStartExpr { get; set; }
        public bool ZipIsRange { get; set; }
    }

    private sealed class TerminalVars
    {
        public string ResultVar { get; set; } = string.Empty;
        public string? CountVar { get; set; }
        public string? HasVar { get; set; }
        public string? ListVar { get; set; }
        public string? LengthVar { get; set; }
        public int OverflowCode { get; set; }
        public int EmptyCode { get; set; }
        public int OomCode { get; set; }
    }

    private sealed class LowerState(
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        LowerOptions options)
    {
        private int tempCounter;

        public IMethodSymbol CallerSymbol { get; } = callerSymbol;
        public SemanticModel Model { get; } = model;
        public MarkedContext Context { get; } = context;
        public LowerOptions Options { get; } = options;
        public string NewLine => Options.NewLine;
        public string MemUsedExpr => Options.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        public bool UsesCheckedIntHelpers { get; set; }
        public bool UsesMemoryArena { get; set; }
        public bool UsesListHelper { get; set; }
        public bool UsesError { get; set; }
        public bool UsesExactFloatOrder { get; set; }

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
            return MarkedYieldInliner.FormatTypeDefault(type, Context);
        }

        public string BuildErrorAction(int code)
        {
            UsesError = true;
            if (Options.BuildErrorAction is { } build)
                return build(code);
            var ret = Options.IsEntryPoint ? "return;" : "return {};";
            return "{ csharp2cuda_throw(error, " + code.ToString(CultureInfo.InvariantCulture) + "); " + ret + " }";
        }

        public string BuildErrorReturn() =>
            Options.IsEntryPoint ? "return;" : "return {};";
    }

    private sealed record LoopControl(
        bool UseGotoForExit,
        bool UseGotoForContinue,
        MarkedYieldInliner.LabelSlot ExitLabel,
        MarkedYieldInliner.LabelSlot? ContinueLabel);

    public static bool IsLinqEnumerableMethod(IMethodSymbol? method) =>
        string.Equals(method?.ContainingType?.ToDisplayString(), "System.Linq.Enumerable", StringComparison.Ordinal);

    public static bool IsRefusedSetOrDictionaryOperator(string methodName) =>
        methodName is "Distinct" or "DistinctBy" or "GroupBy" or "Join" or "GroupJoin" or
            "ToDictionary" or "ToHashSet" or "Union" or "UnionBy" or
            "Intersect" or "IntersectBy" or "Except" or "ExceptBy" or "ToLookup";

    public static bool CanHandOffToPatch3ExactSum(LinqChainPlan plan) =>
        plan.Terminal.Kind is LinqTerminalKind.Sum or LinqTerminalKind.Average &&
        plan.Terminal.InputElementType.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
        plan.Source.Kind == LinqSourceKind.Sequence &&
        plan.Stages.Length == 0;

    public static bool TryDecomposeChain(
        InvocationExpressionSyntax invocation,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        out LinqChainPlan? plan,
        out bool refused)
    {
        plan = null;
        refused = false;
        if (!TryExtractLinqCall(invocation, model, out var outerMethod, out var receiver, out var outerArgs))
            return false;
        if (TryRefuseUnsupportedOperator(outerMethod, callerSymbol, invocation.GetLocation(), context))
        {
            refused = true;
            return false;
        }
        if (string.Equals(outerMethod.Name, "Range", StringComparison.Ordinal) && outerArgs.Length == 2)
        {
            plan = BuildStandaloneRangePlan(outerMethod, invocation, outerArgs, context);
            return true;
        }
        var reversedStages = new List<LinqStage>();
        if (!TryClassifyOuterCall(outerMethod, invocation, outerArgs, model, callerSymbol, context, reversedStages, out var terminal, out refused))
            return false;
        return PeelRemainingStagesAndSource(receiver, reversedStages, terminal, callerSymbol, model, context, out plan, out refused);
    }

    private static LinqChainPlan BuildStandaloneRangePlan(
        IMethodSymbol outerMethod,
        InvocationExpressionSyntax invocation,
        ImmutableArray<ExpressionSyntax> outerArgs,
        MarkedContext context)
    {
        var intType = context.Compilation.GetSpecialType(SpecialType.System_Int32);
        var rangeSrc = new LinqSource(LinqSourceKind.Range, invocation, intType, outerArgs[0], outerArgs[1], null);
        var terminal = new LinqTerminal(LinqTerminalKind.None, null, intType, outerMethod.ReturnType, null, null, null, false);
        return new LinqChainPlan(rangeSrc, ImmutableArray<LinqStage>.Empty, terminal);
    }

    private static bool TryClassifyOuterCall(
        IMethodSymbol outerMethod,
        InvocationExpressionSyntax invocation,
        ImmutableArray<ExpressionSyntax> outerArgs,
        SemanticModel model,
        IMethodSymbol callerSymbol,
        MarkedContext context,
        List<LinqStage> reversedStages,
        [NotNullWhen(true)] out LinqTerminal? terminal,
        out bool refused)
    {
        refused = false;
        if (TryClassifyTerminal(outerMethod, invocation, outerArgs, model, out terminal, out var foldedStage))
        {
            if (!ValidateTerminalElementType(outerMethod, invocation, terminal, callerSymbol, context))
            {
                refused = true;
                return false;
            }
            if (foldedStage is not null)
                reversedStages.Add(foldedStage);
            return true;
        }
        if (TryClassifyStage(outerMethod, invocation, outerArgs, model, callerSymbol, context, out var stage, out var stageRefused))
        {
            reversedStages.Add(stage);
            terminal = new LinqTerminal(LinqTerminalKind.None, null, stage.OutputElementType, outerMethod.ReturnType, null, null, null, false);
            return true;
        }
        if (!stageRefused)
            RefuseUnsupportedStage(outerMethod, callerSymbol, invocation.GetLocation(), "LINQ operator '" + outerMethod.Name + "' is not supported", context);
        refused = true;
        return false;
    }

    private static bool ValidateTerminalElementType(
        IMethodSymbol method,
        InvocationExpressionSyntax invocation,
        LinqTerminal terminal,
        IMethodSymbol callerSymbol,
        MarkedContext context)
    {
        var elem = terminal.InputElementType;
        if (terminal.Kind is LinqTerminalKind.Sum or LinqTerminalKind.Average)
        {
            if (elem.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64 or
                SpecialType.System_Single or SpecialType.System_Double)
            {
                return true;
            }
            context.RefuseMethod(
                method,
                callerSymbol,
                invocation.GetLocation(),
                "LINQ " + method.Name + " on element type '" + elem.ToDisplayString() + "' is not supported yet",
                "Use int, long, float, or double elements, or write an explicit loop");
            return false;
        }
        if (terminal.Kind is LinqTerminalKind.Min or LinqTerminalKind.Max && !IsSupportedComparablePrimitive(elem))
        {
            context.RefuseMethod(
                method,
                callerSymbol,
                invocation.GetLocation(),
                "LINQ " + method.Name + " on element type '" + elem.ToDisplayString() + "' is not supported yet",
                "Use primitive numeric elements or write an explicit comparison loop");
            return false;
        }
        return true;
    }

    private static bool IsSupportedComparablePrimitive(ITypeSymbol type) =>
        type.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
            SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or
            SpecialType.System_Single or SpecialType.System_Double;

    private static void RefuseUnsupportedStage(
        IMethodSymbol method,
        IMethodSymbol callerSymbol,
        Location location,
        string reason,
        MarkedContext context) =>
        context.RefuseMethod(method, callerSymbol, location, reason, "Rewrite this LINQ operator with an explicit loop");

    public static bool TryLowerLinqInvocation(
        InvocationExpressionSyntax invocation,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        StringBuilder output,
        string indent,
        out LinqLowerResult? result,
        LowerOptions? options = null)
    {
        result = null;
        if (!TryDecomposeChain(invocation, callerSymbol, model, context, out var plan, out var refused))
        {
            if (!refused)
                return false;
            result = new LinqLowerResult("0", null, false, false, false, false, false);
            return true;
        }
        if (plan is null)
            return false;

        if (plan.Terminal.Kind == LinqTerminalKind.None)
        {
            var sym = model.GetSymbolInfo(invocation).Symbol as IMethodSymbol;
            if (sym is not null)
            {
                context.RefuseMethod(
                    sym,
                    callerSymbol,
                    invocation.GetLocation(),
                    "deferred LINQ query without a terminal operator cannot escape",
                    "Consume the LINQ chain in a foreach loop or terminate it with Sum/Count/ToArray/ToList");
            }
            result = new LinqLowerResult("0", null, false, false, false, false, false);
            return true;
        }

        var state = new LowerState(callerSymbol, model, context, options ?? new LowerOptions());
        result = EmitFusedChain(plan, state, output, indent);
        return true;
    }

    public static bool TryLowerLinqForEach(
        ForEachStatementSyntax forEachStmt,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        StringBuilder output,
        string indent,
        LowerOptions? options = null)
    {
        if (UnwrapParens(forEachStmt.Expression) is not InvocationExpressionSyntax inv)
            return false;
        if (!TryDecomposeChain(inv, callerSymbol, model, context, out var plan, out var refused))
            return refused;
        if (plan is null || plan.Terminal.Kind != LinqTerminalKind.None)
            return false;

        var state = new LowerState(callerSymbol, model, context, options ?? new LowerOptions());
        EmitLinqForEachLoop(plan, forEachStmt, state, output, indent);
        return true;
    }

    private static bool PeelRemainingStagesAndSource(
        ExpressionSyntax? cursor,
        List<LinqStage> reversedStages,
        LinqTerminal terminal,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        out LinqChainPlan? plan,
        out bool refused)
    {
        plan = null;
        refused = false;
        while (cursor is not null && UnwrapParens(cursor) is InvocationExpressionSyntax inv &&
               TryExtractLinqCall(inv, model, out var method, out var nextReceiver, out var args))
        {
            if (TryRefuseUnsupportedOperator(method, callerSymbol, inv.GetLocation(), context))
            {
                refused = true;
                return false;
            }
            if (string.Equals(method.Name, "Range", StringComparison.Ordinal) && args.Length == 2)
            {
                var intType = context.Compilation.GetSpecialType(SpecialType.System_Int32);
                reversedStages.Reverse();
                plan = new LinqChainPlan(new LinqSource(LinqSourceKind.Range, inv, intType, args[0], args[1], null), reversedStages.ToImmutableArray(), terminal);
                return true;
            }
            if (!TryClassifyStage(method, inv, args, model, callerSymbol, context, out var stage, out var stageRefused))
            {
                if (!stageRefused)
                    RefuseUnsupportedStage(method, callerSymbol, inv.GetLocation(), "LINQ operator '" + method.Name + "' is not supported in a fused pipeline", context);
                refused = true;
                return false;
            }
            reversedStages.Add(stage);
            cursor = nextReceiver;
        }
        if (cursor is null || !TryClassifyRootSource(cursor, callerSymbol, model, context, out var source, out refused))
            return false;
        reversedStages.Reverse();
        plan = new LinqChainPlan(source, reversedStages.ToImmutableArray(), terminal);
        return true;
    }

    private static bool TryClassifyRootSource(
        ExpressionSyntax expr,
        IMethodSymbol callerSymbol,
        SemanticModel model,
        MarkedContext context,
        [NotNullWhen(true)] out LinqSource? source,
        out bool refused)
    {
        source = null;
        refused = false;
        if (MarkedYieldInliner.TryResolveYieldIteratorCall(expr, model, context, out var yieldInfo) && yieldInfo is not null)
        {
            if (MarkedYieldInliner.IsRecursiveIterator(yieldInfo, context))
            {
                context.RefuseMethod(
                    yieldInfo.Symbol,
                    callerSymbol,
                    expr.GetLocation(),
                    "recursive yield iterator cannot be fused into a LINQ loop",
                    "Rewrite the iterator without recursion");
                refused = true;
                return false;
            }
            source = new LinqSource(LinqSourceKind.YieldIterator, expr, yieldInfo.ElementType, null, null, yieldInfo);
            return true;
        }

        var exprType = model.GetTypeInfo(expr).Type;
        if (IsDirectSequenceExpression(expr) && TryGetSequenceElementType(exprType, out var elemType))
        {
            source = new LinqSource(LinqSourceKind.Sequence, expr, elemType, null, null, null);
            return true;
        }

        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            expr.GetLocation(),
            expr.ToString(),
            "LINQ source '" + expr + "' of type '" + (exprType?.ToDisplayString() ?? "unknown") + "' is not a directly lowerable sequence",
            "Use an array, span, List<T>, IReadOnlyList<T>, IEnumerable<T>, Enumerable.Range, or a yield iterator"));
        refused = true;
        return false;
    }

    private static bool IsDirectSequenceExpression(ExpressionSyntax expr) =>
        UnwrapParens(expr) is IdentifierNameSyntax or MemberAccessExpressionSyntax or ElementAccessExpressionSyntax;

    private static bool TryRefuseUnsupportedOperator(
        IMethodSymbol method,
        IMethodSymbol callerSymbol,
        Location location,
        MarkedContext context)
    {
        if (IsRefusedSetOrDictionaryOperator(method.Name))
        {
            context.RefuseMethod(
                method,
                callerSymbol,
                location,
                "LINQ set/dictionary operator '" + method.Name + "' has no CUDA translation",
                "Rewrite with an explicit loop");
            return true;
        }
        return false;
    }

    private static bool TryClassifyStage(
        IMethodSymbol method,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        SemanticModel model,
        IMethodSymbol callerSymbol,
        MarkedContext context,
        [NotNullWhen(true)] out LinqStage? stage,
        out bool refused)
    {
        stage = null;
        refused = false;
        var inElem = GetFirstSequenceElementType(method, model);
        var outElem = GetResultSequenceElementType(method, inElem);

        switch (method.Name)
        {
            case "Where" when args.Length == 1:
                stage = new LinqStage(LinqStageKind.Where, inv, inElem, inElem, args[0], null);
                return true;
            case "Select" when args.Length == 1:
                stage = new LinqStage(LinqStageKind.Select, inv, inElem, outElem, args[0], null);
                return true;
            case "Take" when args.Length == 1:
                stage = new LinqStage(LinqStageKind.Take, inv, inElem, inElem, args[0], null);
                return true;
            case "Skip" when args.Length == 1:
                stage = new LinqStage(LinqStageKind.Skip, inv, inElem, inElem, args[0], null);
                return true;
            case "Reverse" when args.Length == 0:
                stage = new LinqStage(LinqStageKind.Reverse, inv, inElem, inElem, null, null);
                return true;
            case "Zip":
                return TryClassifyZipStage(method, inv, args, inElem, outElem, model, callerSymbol, context, out stage, out refused);
            case "SelectMany" when args.Length is 1 or 2:
                return TryClassifySelectManyStage(method, inv, args, inElem, outElem, model, callerSymbol, context, out stage, out refused);
            default:
                return false;
        }
    }

    private static bool TryClassifyZipStage(
        IMethodSymbol method,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol outElem,
        SemanticModel model,
        IMethodSymbol callerSymbol,
        MarkedContext context,
        [NotNullWhen(true)] out LinqStage? stage,
        out bool refused)
    {
        stage = null;
        refused = false;
        if (args.Length != 2)
        {
            context.RefuseMethod(
                method,
                callerSymbol,
                inv.GetLocation(),
                "Zip without a result selector returns a ValueTuple",
                "Pass a result selector lambda: a.Zip(b, (x, y) => ...)");
            refused = true;
            return false;
        }
        if (!IsSupportedSecondarySequence(args[0], model))
        {
            context.RefuseMethod(
                method,
                callerSymbol,
                args[0].GetLocation(),
                "nested LINQ query or non-direct sequence as Zip second argument is not supported",
                "Materialize or bind the second sequence before calling Zip, or use Enumerable.Range");
            refused = true;
            return false;
        }
        stage = new LinqStage(LinqStageKind.Zip, inv, inElem, outElem, args[0], args[1]);
        return true;
    }

    private static bool TryClassifySelectManyStage(
        IMethodSymbol method,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol outElem,
        SemanticModel model,
        IMethodSymbol callerSymbol,
        MarkedContext context,
        [NotNullWhen(true)] out LinqStage? stage,
        out bool refused)
    {
        stage = null;
        refused = false;
        var innerExpr = ExtractLambdaExpression(args[0]);
        if (innerExpr is null || !IsSupportedSelectManyInner(innerExpr, model, context))
        {
            context.RefuseMethod(
                method,
                callerSymbol,
                args[0].GetLocation(),
                "nested LINQ query or non-direct inner sequence in SelectMany is not supported",
                "Use a direct array/list/span, Enumerable.Range, or a non-recursive yield iterator inside SelectMany");
            refused = true;
            return false;
        }
        stage = new LinqStage(LinqStageKind.SelectMany, inv, inElem, outElem, args[0], args.Length == 2 ? args[1] : null);
        return true;
    }

    private static bool IsSupportedSecondarySequence(ExpressionSyntax expr, SemanticModel model)
    {
        if (UnwrapParens(expr) is InvocationExpressionSyntax secInv &&
            TryExtractLinqCall(secInv, model, out var secMethod, out _, out var secArgs) &&
            string.Equals(secMethod.Name, "Range", StringComparison.Ordinal) &&
            secArgs.Length == 2)
        {
            return true;
        }
        return IsDirectSequenceExpression(expr) && TryGetSequenceElementType(model.GetTypeInfo(expr).Type, out _);
    }

    private static bool IsSupportedSelectManyInner(ExpressionSyntax innerExpr, SemanticModel model, MarkedContext context)
    {
        if (IsSupportedSecondarySequence(innerExpr, model))
            return true;
        return MarkedYieldInliner.TryResolveYieldIteratorCall(innerExpr, model, context, out var yieldInfo) &&
               !MarkedYieldInliner.IsRecursiveIterator(yieldInfo, context);
    }

    private static bool TryClassifyTerminal(
        IMethodSymbol method,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        SemanticModel model,
        [NotNullWhen(true)] out LinqTerminal? terminal,
        out LinqStage? foldedStage)
    {
        terminal = null;
        foldedStage = null;
        var inElem = GetFirstSequenceElementType(method, model);
        var retType = method.ReturnType;

        switch (method.Name)
        {
            case "Sum":
                return BuildSelectorTerminal(LinqTerminalKind.Sum, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "Average":
                return BuildSelectorTerminal(LinqTerminalKind.Average, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "Min":
                return BuildSelectorTerminal(LinqTerminalKind.Min, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "Max":
                return BuildSelectorTerminal(LinqTerminalKind.Max, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "Count":
                return BuildPredicateTerminal(LinqTerminalKind.Count, inv, args, inElem, retType, out terminal, out foldedStage);
            case "LongCount":
                return BuildPredicateTerminal(LinqTerminalKind.LongCount, inv, args, inElem, retType, out terminal, out foldedStage);
            case "Any":
                return BuildPredicateTerminal(LinqTerminalKind.Any, inv, args, inElem, retType, out terminal, out foldedStage);
            case "All" when args.Length == 1:
                terminal = new LinqTerminal(LinqTerminalKind.All, inv, inElem, retType, args[0], null, null, true);
                return true;
            default:
                return TryClassifyElementOrMaterializeTerminal(method, inv, args, inElem, retType, model, out terminal, out foldedStage);
        }
    }

    private static bool TryClassifyElementOrMaterializeTerminal(
        IMethodSymbol method,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol retType,
        SemanticModel model,
        [NotNullWhen(true)] out LinqTerminal? terminal,
        out LinqStage? foldedStage)
    {
        terminal = null;
        foldedStage = null;
        switch (method.Name)
        {
            case "First":
                return BuildPredicateTerminal(LinqTerminalKind.First, inv, args, inElem, retType, out terminal, out foldedStage);
            case "Last":
                return BuildPredicateTerminal(LinqTerminalKind.Last, inv, args, inElem, retType, out terminal, out foldedStage);
            case "FirstOrDefault":
                return BuildOrDefaultTerminal(LinqTerminalKind.FirstOrDefault, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "LastOrDefault":
                return BuildOrDefaultTerminal(LinqTerminalKind.LastOrDefault, inv, args, inElem, retType, model, out terminal, out foldedStage);
            case "Aggregate" when args.Length is 1 or 2 or 3:
                return BuildAggregateTerminal(inv, args, inElem, retType, out terminal);
            case "ToArray" when args.Length == 0:
                terminal = new LinqTerminal(LinqTerminalKind.ToArray, inv, inElem, retType, null, null, null, false);
                return true;
            case "ToList" when args.Length == 0:
                terminal = new LinqTerminal(LinqTerminalKind.ToList, inv, inElem, retType, null, null, null, false);
                return true;
            default:
                return false;
        }
    }

    private static bool BuildSelectorTerminal(
        LinqTerminalKind kind,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol retType,
        SemanticModel model,
        out LinqTerminal terminal,
        out LinqStage? foldedStage)
    {
        foldedStage = null;
        var termElem = inElem;
        if (args.Length == 1)
        {
            var selOut = InferLambdaReturnType(args[0], model) ?? retType;
            foldedStage = new LinqStage(LinqStageKind.Select, inv, inElem, selOut, args[0], null);
            termElem = selOut;
        }
        terminal = new LinqTerminal(kind, inv, termElem, retType, null, null, null, false);
        return true;
    }

    private static bool BuildPredicateTerminal(
        LinqTerminalKind kind,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol retType,
        out LinqTerminal terminal,
        out LinqStage? foldedStage)
    {
        foldedStage = args.Length == 1 ? new LinqStage(LinqStageKind.Where, inv, inElem, inElem, args[0], null) : null;
        terminal = new LinqTerminal(kind, inv, inElem, retType, null, null, null, args.Length == 1);
        return true;
    }

    private static bool BuildOrDefaultTerminal(
        LinqTerminalKind kind,
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol retType,
        SemanticModel model,
        out LinqTerminal terminal,
        out LinqStage? foldedStage)
    {
        foldedStage = null;
        ExpressionSyntax? defaultExpr = null;
        var hasPred = false;
        if (args.Length == 1)
        {
            if (IsDelegateArgument(args[0], model))
            {
                foldedStage = new LinqStage(LinqStageKind.Where, inv, inElem, inElem, args[0], null);
                hasPred = true;
            }
            else
            {
                defaultExpr = args[0];
            }
        }
        else if (args.Length == 2)
        {
            foldedStage = new LinqStage(LinqStageKind.Where, inv, inElem, inElem, args[0], null);
            defaultExpr = args[1];
            hasPred = true;
        }
        terminal = new LinqTerminal(kind, inv, inElem, retType, null, defaultExpr, null, hasPred);
        return true;
    }

    private static bool BuildAggregateTerminal(
        InvocationExpressionSyntax inv,
        ImmutableArray<ExpressionSyntax> args,
        ITypeSymbol inElem,
        ITypeSymbol retType,
        out LinqTerminal terminal)
    {
        if (args.Length == 1)
        {
            terminal = new LinqTerminal(LinqTerminalKind.Aggregate, inv, inElem, retType, args[0], null, null, false);
            return true;
        }
        var resSel = args.Length == 3 ? args[2] : null;
        terminal = new LinqTerminal(LinqTerminalKind.Aggregate, inv, inElem, retType, args[1], args[0], resSel, false);
        return true;
    }

    private static LinqLowerResult EmitFusedChain(
        LinqChainPlan plan,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var reverseSplit = FindNonDirectReverseIndex(plan);
        if (reverseSplit >= 0)
            return EmitSplitReverseChain(plan, reverseSplit, state, output, indent);

        var directReverse = plan.Stages.Length > 0 && plan.Stages[0].Kind == LinqStageKind.Reverse;
        var activeStages = directReverse ? plan.Stages.RemoveAt(0) : plan.Stages;
        var outerBindings = CopyBindings(state.Options.OuterBindings);
        var termVars = EmitTerminalInit(plan.Terminal, outerBindings, state, output, indent);
        var stageVars = EmitStagesInit(activeStages, outerBindings, state, output, indent);
        var exitSlot = new MarkedYieldInliner.LabelSlot(state.NextTemp("c2c_linq_end"));
        EmitSourceDriver(
            plan.Source,
            directReverse,
            outerBindings,
            state,
            exitSlot,
            output,
            indent,
            (elemVar, elemType, bindings, ctrl, sb, bodyIndent) =>
                EmitPipelineStages(activeStages, 0, stageVars, elemVar, elemType, bindings, state, ctrl, sb, bodyIndent,
                    (finalVar, finalBindings, finalCtrl, termSb, termIndent) =>
                        EmitTerminalStep(plan.Terminal, termVars, finalVar, finalBindings, state, finalCtrl, termSb, termIndent)));
        if (exitSlot.Used)
            output.Append(indent).Append(exitSlot.Name).Append(":;").Append(state.NewLine);
        EmitTerminalFinalize(plan.Terminal, termVars, outerBindings, state, output, indent);
        return BuildLowerResult(termVars, state);
    }

    private static LinqLowerResult EmitSplitReverseChain(
        LinqChainPlan plan,
        int reverseIndex,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var revStage = plan.Stages[reverseIndex];
        var upstreamStages = SliceStages(plan.Stages, 0, reverseIndex);
        var downstreamStages = SliceStages(plan.Stages, reverseIndex + 1, plan.Stages.Length - reverseIndex - 1);
        var listTerm = new LinqTerminal(LinqTerminalKind.ToList, revStage.Invocation, revStage.InputElementType, revStage.InputElementType, null, null, null, false);
        var mat = EmitFusedChain(new LinqChainPlan(plan.Source, upstreamStages, listTerm), state, output, indent);
        return EmitReverseBufferLoop(plan.Terminal, mat.ResultExpression, revStage.OutputElementType, downstreamStages, state, output, indent);
    }

    private static LinqLowerResult EmitReverseBufferLoop(
        LinqTerminal terminal,
        string listExpr,
        ITypeSymbol elemType,
        ImmutableArray<LinqStage> downstreamStages,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var outerBindings = CopyBindings(state.Options.OuterBindings);
        var termVars = EmitTerminalInit(terminal, outerBindings, state, output, indent);
        var stageVars = EmitStagesInit(downstreamStages, outerBindings, state, output, indent);
        var exitSlot = new MarkedYieldInliner.LabelSlot(state.NextTemp("c2c_linq_end"));
        var idx = state.NextTemp("c2c_rev_i");
        var elemVar = state.NextTemp("c2c_elem");
        var ctrl = new LoopControl(HasNestedDriver(downstreamStages), false, exitSlot, null);
        output.Append(indent).Append("for (int ").Append(idx).Append(" = ").Append(listExpr).Append(".count - 1; ").Append(idx).Append(" >= 0; ").Append(idx).Append("--)").Append(state.NewLine);
        output.Append(indent).Append('{').Append(state.NewLine);
        var bodyIndent = indent + "    ";
        output.Append(bodyIndent).Append(state.FormatType(elemType)).Append(' ').Append(elemVar).Append(" = ").Append(listExpr).Append(".data[").Append(idx).Append("];").Append(state.NewLine);
        EmitPipelineStages(downstreamStages, 0, stageVars, elemVar, elemType, outerBindings, state, ctrl, output, bodyIndent,
            (finalVar, finalBindings, finalCtrl, termSb, termIndent) =>
                EmitTerminalStep(terminal, termVars, finalVar, finalBindings, state, finalCtrl, termSb, termIndent));
        output.Append(indent).Append('}').Append(state.NewLine);
        if (exitSlot.Used)
            output.Append(indent).Append(exitSlot.Name).Append(":;").Append(state.NewLine);
        EmitTerminalFinalize(terminal, termVars, outerBindings, state, output, indent);
        return BuildLowerResult(termVars, state);
    }

    private static LinqLowerResult BuildLowerResult(TerminalVars termVars, LowerState state) =>
        new(
            termVars.ResultVar,
            termVars.LengthVar,
            state.UsesCheckedIntHelpers,
            state.UsesMemoryArena,
            state.UsesListHelper,
            state.UsesError,
            state.UsesExactFloatOrder);

    private static void EmitLinqForEachLoop(
        LinqChainPlan plan,
        ForEachStatementSyntax forEachStmt,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var directReverse = plan.Stages.Length > 0 && plan.Stages[0].Kind == LinqStageKind.Reverse &&
                            plan.Source.Kind is LinqSourceKind.Sequence or LinqSourceKind.Range;
        var activeStages = directReverse ? plan.Stages.RemoveAt(0) : plan.Stages;
        var outerBindings = CopyBindings(state.Options.OuterBindings);
        var stageVars = EmitStagesInit(activeStages, outerBindings, state, output, indent);
        var exitSlot = new MarkedYieldInliner.LabelSlot(state.NextTemp("c2c_linq_end"));
        var elemType = state.Model.GetTypeInfo(forEachStmt.Type).Type ?? plan.Terminal.InputElementType;
        var itemSym = state.Model.GetDeclaredSymbol(forEachStmt);
        EmitSourceDriver(
            plan.Source,
            directReverse,
            outerBindings,
            state,
            exitSlot,
            output,
            indent,
            (elemVar, currentType, bindings, ctrl, sb, bodyIndent) =>
                EmitPipelineStages(activeStages, 0, stageVars, elemVar, currentType, bindings, state, ctrl, sb, bodyIndent,
                    (finalVar, finalBindings, finalCtrl, bodySb, innerIndent) =>
                        EmitForEachElementAction(forEachStmt, elemType, itemSym, finalVar, finalBindings, finalCtrl, state, bodySb, innerIndent)));
        if (exitSlot.Used)
            output.Append(indent).Append(exitSlot.Name).Append(":;").Append(state.NewLine);
    }

    private static void EmitForEachElementAction(
        ForEachStatementSyntax forEachStmt,
        ITypeSymbol elemType,
        ILocalSymbol? itemSym,
        string finalVar,
        Dictionary<ISymbol, string> finalBindings,
        LoopControl finalCtrl,
        LowerState state,
        StringBuilder bodySb,
        string innerIndent)
    {
        var itemName = itemSym is not null ? state.NextTemp("c2c_fe_" + itemSym.Name) : forEachStmt.Identifier.ValueText;
        var itemBindings = CopyBindings(finalBindings);
        if (itemSym is not null)
            itemBindings[itemSym] = itemName;
        bodySb.Append(innerIndent).Append(state.FormatType(elemType)).Append(' ').Append(itemName)
            .Append(" = ").Append(finalVar).Append(';').Append(state.NewLine);
        var inlineOpts = new MarkedYieldInliner.InlineOptions
        {
            FormatType = state.FormatType,
            NextTemp = state.NextTemp,
            BuildErrorAction = state.BuildErrorAction,
            IsEntryPoint = state.Options.IsEntryPoint,
            NewLine = state.NewLine,
            OuterBindings = itemBindings
        };
        MarkedYieldInliner.EmitStandaloneConsumerBody(
            forEachStmt.Statement,
            state.CallerSymbol,
            state.Model,
            itemBindings,
            state.Context,
            finalCtrl.UseGotoForContinue ? finalCtrl.ContinueLabel : null,
            finalCtrl.ExitLabel,
            bodySb,
            innerIndent,
            inlineOpts);
    }

    private static ImmutableArray<LinqStage> SliceStages(ImmutableArray<LinqStage> stages, int start, int count)
    {
        if (count <= 0)
            return ImmutableArray<LinqStage>.Empty;
        var builder = ImmutableArray.CreateBuilder<LinqStage>(count);
        var idx = 0;
        foreach (var stage in stages)
        {
            if (idx >= start && idx < start + count)
                builder.Add(stage);
            idx++;
        }
        return builder.ToImmutable();
    }

    private static int FindNonDirectReverseIndex(LinqChainPlan plan)
    {
        var idx = 0;
        foreach (var stage in plan.Stages)
        {
            if (stage.Kind == LinqStageKind.Reverse)
            {
                if (idx > 0 || plan.Source.Kind == LinqSourceKind.YieldIterator)
                    return idx;
            }
            idx++;
        }
        return -1;
    }

    private static bool HasNestedDriver(ImmutableArray<LinqStage> stages)
    {
        foreach (var s in stages)
        {
            if (s.Kind == LinqStageKind.SelectMany)
                return true;
        }
        return false;
    }

    private static void EmitSourceDriver(
        LinqSource source,
        bool reverse,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        MarkedYieldInliner.LabelSlot exitSlot,
        StringBuilder output,
        string indent,
        Action<string, ITypeSymbol, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitBody)
    {
        if (source.Kind == LinqSourceKind.Range)
        {
            EmitRangeDriver(source, reverse, outerBindings, state, exitSlot, output, indent, emitBody);
            return;
        }
        if (source.Kind == LinqSourceKind.YieldIterator && source.YieldInfo is { } yieldInfo &&
            UnwrapParens(source.Syntax) is InvocationExpressionSyntax yieldCall)
        {
            EmitYieldSourceDriver(yieldCall, yieldInfo, source.ElementType, outerBindings, state, exitSlot, output, indent, emitBody);
            return;
        }
        EmitSequenceDriver(source, reverse, outerBindings, state, exitSlot, output, indent, emitBody);
    }

    private static void EmitYieldSourceDriver(
        InvocationExpressionSyntax yieldCall,
        MarkedYieldInliner.YieldIteratorInfo yieldInfo,
        ITypeSymbol elemType,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        MarkedYieldInliner.LabelSlot exitSlot,
        StringBuilder output,
        string indent,
        Action<string, ITypeSymbol, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitBody)
    {
        var inlineOpts = new MarkedYieldInliner.InlineOptions
        {
            FormatType = state.FormatType,
            NextTemp = state.NextTemp,
            BuildErrorAction = state.BuildErrorAction,
            IsEntryPoint = state.Options.IsEntryPoint,
            NewLine = state.NewLine,
            OuterBindings = outerBindings
        };
        MarkedYieldInliner.EmitInlinedYieldDriver(
            yieldCall,
            yieldInfo,
            state.CallerSymbol,
            state.Model,
            state.Context,
            output,
            indent,
            exitSlot,
            emitExitLabel: false,
            (yieldedExpr, stepContSlot, innerExit, sb, bodyIndent) =>
            {
                var elemVar = state.NextTemp("c2c_elem");
                sb.Append(bodyIndent).Append('{').Append(state.NewLine);
                var innerIndent = bodyIndent + "    ";
                sb.Append(innerIndent).Append(state.FormatType(elemType)).Append(' ').Append(elemVar)
                    .Append(" = ").Append(yieldedExpr).Append(';').Append(state.NewLine);
                var ctrl = new LoopControl(UseGotoForExit: true, UseGotoForContinue: true, innerExit, stepContSlot);
                emitBody(elemVar, elemType, outerBindings, ctrl, sb, innerIndent);
                sb.Append(bodyIndent).Append('}').Append(state.NewLine);
            },
            inlineOpts);
    }

    private static void EmitRangeDriver(
        LinqSource source,
        bool reverse,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        MarkedYieldInliner.LabelSlot exitSlot,
        StringBuilder output,
        string indent,
        Action<string, ITypeSymbol, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitBody)
    {
        if (source.RangeStart is not { } rangeStart || source.RangeCount is not { } rangeCount)
            return;
        var pre = new List<string>();
        var startExpr = LowerExpr(rangeStart, outerBindings, state, pre);
        var countExpr = LowerExpr(rangeCount, outerBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);

        var startVar = state.NextTemp("c2c_range_start");
        var countVar = state.NextTemp("c2c_range_count");
        var idxVar = state.NextTemp("c2c_i");
        var elemVar = state.NextTemp("c2c_elem");
        var line = source.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var rangeCode = state.Context.RegisterError("ArgumentOutOfRangeException", line, "Enumerable.Range count is out of range.");
        state.UsesError = true;

        output.Append(indent).Append("int ").Append(startVar).Append(" = ").Append(startExpr).Append(';').Append(state.NewLine);
        output.Append(indent).Append("int ").Append(countVar).Append(" = ").Append(countExpr).Append(';').Append(state.NewLine);
        output.Append(indent).Append("if (").Append(countVar).Append(" < 0 || ((long long)").Append(startVar)
            .Append(" + (long long)").Append(countVar).Append(" - 1LL) > 2147483647LL) ")
            .Append(state.BuildErrorAction(rangeCode)).Append(state.NewLine);

        if (reverse)
            output.Append(indent).Append("for (int ").Append(idxVar).Append(" = ").Append(countVar).Append(" - 1; ").Append(idxVar).Append(" >= 0; ").Append(idxVar).Append("--)").Append(state.NewLine);
        else
            output.Append(indent).Append("for (int ").Append(idxVar).Append(" = 0; ").Append(idxVar).Append(" < ").Append(countVar).Append("; ").Append(idxVar).Append("++)").Append(state.NewLine);

        output.Append(indent).Append('{').Append(state.NewLine);
        var bodyIndent = indent + "    ";
        output.Append(bodyIndent).Append("int ").Append(elemVar).Append(" = ").Append(startVar).Append(" + ").Append(idxVar).Append(';').Append(state.NewLine);
        var ctrl = new LoopControl(UseGotoForExit: false, UseGotoForContinue: false, exitSlot, null);
        emitBody(elemVar, source.ElementType, outerBindings, ctrl, output, bodyIndent);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static void EmitSequenceDriver(
        LinqSource source,
        bool reverse,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        MarkedYieldInliner.LabelSlot exitSlot,
        StringBuilder output,
        string indent,
        Action<string, ITypeSymbol, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitBody)
    {
        var (dataExpr, lenExpr, needsNullGuard) = ResolveSequenceAccess(source.Syntax, outerBindings, state, output, indent);
        if (needsNullGuard)
        {
            var line = source.Syntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var nullCode = state.Context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
            state.UsesError = true;
            output.Append(indent).Append("if (").Append(dataExpr).Append(" == nullptr) ")
                .Append(state.BuildErrorAction(nullCode)).Append(state.NewLine);
        }

        var idxVar = state.NextTemp("c2c_i");
        var elemVar = state.NextTemp("c2c_elem");
        if (reverse)
            output.Append(indent).Append("for (int ").Append(idxVar).Append(" = ").Append(lenExpr).Append(" - 1; ").Append(idxVar).Append(" >= 0; ").Append(idxVar).Append("--)").Append(state.NewLine);
        else
            output.Append(indent).Append("for (int ").Append(idxVar).Append(" = 0; ").Append(idxVar).Append(" < ").Append(lenExpr).Append("; ").Append(idxVar).Append("++)").Append(state.NewLine);

        output.Append(indent).Append('{').Append(state.NewLine);
        var bodyIndent = indent + "    ";
        output.Append(bodyIndent).Append(state.FormatType(source.ElementType)).Append(' ').Append(elemVar)
            .Append(" = ").Append(dataExpr).Append('[').Append(idxVar).Append("];").Append(state.NewLine);
        var ctrl = new LoopControl(UseGotoForExit: false, UseGotoForContinue: false, exitSlot, null);
        emitBody(elemVar, source.ElementType, outerBindings, ctrl, output, bodyIndent);
        output.Append(indent).Append('}').Append(state.NewLine);
    }

    private static (string DataExpr, string LenExpr, bool NeedsNullGuard) ResolveSequenceAccess(
        ExpressionSyntax expr,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var raw = LowerExpr(expr, bindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        var sym = state.Model.GetSymbolInfo(expr).Symbol;
        var type = state.Model.GetTypeInfo(expr).Type;
        var isValueSpan = IsSpanType(type);

        if (sym is not null && state.Options.LocalLists is { } locals && locals.Contains(sym))
            return (raw + ".data", raw + ".count", false);
        if (sym is not null && state.Options.LocalListRefs is { } listRefs && listRefs.Contains(sym))
            return (raw + "->data", raw + "->count", true);
        if (sym is not null && state.Options.WritableLists is { } wLists && wLists.Contains(sym))
            return (raw, "(*" + raw + "_count)", true);
        if (sym is not null && state.Options.LengthNames is { } lenMap && lenMap.TryGetValue(sym, out var mappedLen))
            return (raw, mappedLen, !isValueSpan);
        return (raw, raw + "_length", !isValueSpan);
    }

    private static StageRuntimeVars[] EmitStagesInit(
        ImmutableArray<LinqStage> stages,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var vars = new StageRuntimeVars[stages.Length];
        var i = 0;
        foreach (var stage in stages)
        {
            vars[i] = InitSingleStage(stage, outerBindings, state, output, indent);
            i++;
        }
        return vars;
    }

    private static StageRuntimeVars InitSingleStage(
        LinqStage stage,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var sv = new StageRuntimeVars();
        switch (stage.Kind)
        {
            case LinqStageKind.Where:
            case LinqStageKind.Select:
            case LinqStageKind.SelectMany:
                if (GetLambdaParameterCount(stage.PrimaryArg) == 2)
                {
                    sv.IndexVar = state.NextTemp("c2c_idx");
                    output.Append(indent).Append("int ").Append(sv.IndexVar).Append(" = 0;").Append(state.NewLine);
                }
                break;
            case LinqStageKind.Skip:
            case LinqStageKind.Take:
                if (stage.PrimaryArg is not { } limitArg)
                    break;
                var pre = new List<string>();
                var limitExpr = LowerExpr(limitArg, outerBindings, state, pre);
                EmitPreLines(pre, output, indent, state.NewLine);
                var pfx = stage.Kind == LinqStageKind.Skip ? "c2c_skip" : "c2c_take";
                sv.LimitVar = state.NextTemp(pfx + "_limit");
                sv.CounterVar = state.NextTemp(pfx + "_cnt");
                output.Append(indent).Append("int ").Append(sv.LimitVar).Append(" = ").Append(limitExpr).Append(';').Append(state.NewLine);
                output.Append(indent).Append("if (").Append(sv.LimitVar).Append(" < 0) ").Append(sv.LimitVar).Append(" = 0;").Append(state.NewLine);
                output.Append(indent).Append("int ").Append(sv.CounterVar).Append(" = 0;").Append(state.NewLine);
                break;
            case LinqStageKind.Zip:
                InitZipStage(stage, sv, outerBindings, state, output, indent);
                break;
        }
        return sv;
    }

    private static void InitZipStage(
        LinqStage stage,
        StageRuntimeVars sv,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        sv.CounterVar = state.NextTemp("c2c_zip_i");
        output.Append(indent).Append("int ").Append(sv.CounterVar).Append(" = 0;").Append(state.NewLine);
        if (stage.PrimaryArg is not { } secondExpr)
            return;
        if (UnwrapParens(secondExpr) is InvocationExpressionSyntax secInv &&
            TryExtractLinqCall(secInv, state.Model, out var secMethod, out _, out var secArgs) &&
            string.Equals(secMethod.Name, "Range", StringComparison.Ordinal) &&
            secArgs.Length == 2)
        {
            InitZipRangeStage(secInv, secArgs, sv, outerBindings, state, output, indent);
            return;
        }
        if (!IsDirectSequenceExpression(secondExpr) || !TryGetSequenceElementType(state.Model.GetTypeInfo(secondExpr).Type, out _))
        {
            state.Context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.NoTranslation,
                secondExpr.GetLocation(),
                secondExpr.ToString(),
                "nested LINQ query or non-direct sequence as Zip second argument is not supported",
                "Bind or materialize the second sequence before calling Zip, or use Enumerable.Range"));
            sv.ZipPtrExpr = "nullptr";
            sv.ZipLenExpr = "0";
            return;
        }
        var (dataExpr, lenExpr, needsNull) = ResolveSequenceAccess(secondExpr, outerBindings, state, output, indent);
        if (needsNull)
        {
            var line = secondExpr.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            var nullCode = state.Context.RegisterError("ArgumentNullException", line, "Value cannot be null.");
            state.UsesError = true;
            output.Append(indent).Append("if (").Append(dataExpr).Append(" == nullptr) ")
                .Append(state.BuildErrorAction(nullCode)).Append(state.NewLine);
        }
        sv.ZipPtrExpr = dataExpr;
        sv.ZipLenExpr = lenExpr;
    }

    private static void InitZipRangeStage(
        InvocationExpressionSyntax secInv,
        ImmutableArray<ExpressionSyntax> secArgs,
        StageRuntimeVars sv,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var pre = new List<string>();
        var sStart = LowerExpr(secArgs[0], outerBindings, state, pre);
        var sCount = LowerExpr(secArgs[1], outerBindings, state, pre);
        EmitPreLines(pre, output, indent, state.NewLine);
        sv.ZipIsRange = true;
        sv.ZipStartExpr = state.NextTemp("c2c_zip_start");
        sv.ZipLenExpr = state.NextTemp("c2c_zip_count");
        var line = secInv.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
        var rangeCode = state.Context.RegisterError("ArgumentOutOfRangeException", line, "Enumerable.Range count is out of range.");
        state.UsesError = true;
        output.Append(indent).Append("int ").Append(sv.ZipStartExpr).Append(" = ").Append(sStart).Append(';').Append(state.NewLine);
        output.Append(indent).Append("int ").Append(sv.ZipLenExpr).Append(" = ").Append(sCount).Append(';').Append(state.NewLine);
        output.Append(indent).Append("if (").Append(sv.ZipLenExpr).Append(" < 0 || ((long long)").Append(sv.ZipStartExpr)
            .Append(" + (long long)").Append(sv.ZipLenExpr).Append(" - 1LL) > 2147483647LL) ")
            .Append(state.BuildErrorAction(rangeCode)).Append(state.NewLine);
    }

    private static void EmitPipelineStages(
        ImmutableArray<LinqStage> stages,
        int index,
        StageRuntimeVars[] stageVars,
        string currentVar,
        ITypeSymbol currentType,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl ctrl,
        StringBuilder output,
        string indent,
        Action<string, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitTerminal)
    {
        if (index >= stages.Length)
        {
            emitTerminal(currentVar, bindings, ctrl, output, indent);
            return;
        }
        var stage = stages[index];
        var sv = stageVars[index];
        switch (stage.Kind)
        {
            case LinqStageKind.Where:
                EmitWhereStage(stage, sv, currentVar, bindings, state, ctrl, output, indent);
                EmitPipelineStages(stages, index + 1, stageVars, currentVar, currentType, bindings, state, ctrl, output, indent, emitTerminal);
                break;
            case LinqStageKind.Select:
                var nextVar = EmitSelectStage(stage, sv, currentVar, bindings, state, output, indent);
                EmitPipelineStages(stages, index + 1, stageVars, nextVar, stage.OutputElementType, bindings, state, ctrl, output, indent, emitTerminal);
                break;
            case LinqStageKind.Skip:
            case LinqStageKind.Take:
                EmitSkipOrTakeStage(stage.Kind == LinqStageKind.Skip, sv, ctrl, state.NewLine, output, indent);
                EmitPipelineStages(stages, index + 1, stageVars, currentVar, currentType, bindings, state, ctrl, output, indent, emitTerminal);
                break;
            case LinqStageKind.Zip:
                var zipVar = EmitZipStage(stage, sv, currentVar, bindings, state, ctrl, output, indent);
                EmitPipelineStages(stages, index + 1, stageVars, zipVar, stage.OutputElementType, bindings, state, ctrl, output, indent, emitTerminal);
                break;
            case LinqStageKind.SelectMany:
                EmitSelectManyStage(stages, index, stageVars, currentVar, bindings, state, ctrl, output, indent, emitTerminal);
                break;
        }
    }

    private static void EmitSkipOrTakeStage(
        bool isSkip,
        StageRuntimeVars sv,
        LoopControl ctrl,
        string nl,
        StringBuilder output,
        string indent)
    {
        if (isSkip)
        {
            output.Append(indent).Append("if (").Append(sv.CounterVar).Append(" < ").Append(sv.LimitVar)
                .Append(") { ").Append(sv.CounterVar).Append("++; ").Append(EmitContinueJump(ctrl)).Append(" }").Append(nl);
            return;
        }
        output.Append(indent).Append("if (").Append(sv.CounterVar).Append(" >= ").Append(sv.LimitVar)
            .Append(") ").Append(EmitExitJump(ctrl)).Append(nl);
        output.Append(indent).Append(sv.CounterVar).Append("++;").Append(nl);
    }

    private static void EmitWhereStage(
        LinqStage stage,
        StageRuntimeVars sv,
        string currentVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl ctrl,
        StringBuilder output,
        string indent)
    {
        if (stage.PrimaryArg is not { } predArg)
            return;
        var idxArg = EmitIndexedVar(sv, state, output, indent);
        var cond = EvalLambda(predArg, currentVar, idxArg, bindings, state, output, indent);
        output.Append(indent).Append("if (!(").Append(cond).Append(")) ").Append(EmitContinueJump(ctrl)).Append(state.NewLine);
    }

    private static string EmitSelectStage(
        LinqStage stage,
        StageRuntimeVars sv,
        string currentVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        if (stage.PrimaryArg is not { } selArg)
            return currentVar;
        var idxArg = EmitIndexedVar(sv, state, output, indent);
        var val = EvalLambda(selArg, currentVar, idxArg, bindings, state, output, indent);
        var nextVar = state.NextTemp("c2c_sel");
        output.Append(indent).Append(state.FormatType(stage.OutputElementType)).Append(' ').Append(nextVar)
            .Append(" = ").Append(val).Append(';').Append(state.NewLine);
        return nextVar;
    }

    private static string EmitZipStage(
        LinqStage stage,
        StageRuntimeVars sv,
        string currentVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl ctrl,
        StringBuilder output,
        string indent)
    {
        if (stage.PrimaryArg is not { } secondArg || stage.SecondaryArg is not { } selectorArg)
            return currentVar;
        output.Append(indent).Append("if (").Append(sv.CounterVar).Append(" >= ").Append(sv.ZipLenExpr)
            .Append(") ").Append(EmitExitJump(ctrl)).Append(state.NewLine);
        var secondType = state.Model.GetTypeInfo(secondArg).Type;
        TryGetSequenceElementType(secondType, out var secElemType);
        secElemType ??= state.Context.Compilation.GetSpecialType(SpecialType.System_Int32);
        var secondVar = state.NextTemp("c2c_zip_b");
        var secondAccess = sv.ZipIsRange
            ? "(" + sv.ZipStartExpr + " + " + sv.CounterVar + "++)"
            : sv.ZipPtrExpr + "[" + sv.CounterVar + "++]";
        output.Append(indent).Append(state.FormatType(secElemType)).Append(' ').Append(secondVar)
            .Append(" = ").Append(secondAccess).Append(';').Append(state.NewLine);
        var projected = EvalLambda(selectorArg, currentVar, secondVar, bindings, state, output, indent);
        var outVar = state.NextTemp("c2c_zip_out");
        output.Append(indent).Append(state.FormatType(stage.OutputElementType)).Append(' ').Append(outVar)
            .Append(" = ").Append(projected).Append(';').Append(state.NewLine);
        return outVar;
    }

    private static void EmitSelectManyStage(
        ImmutableArray<LinqStage> stages,
        int index,
        StageRuntimeVars[] stageVars,
        string currentVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl outerCtrl,
        StringBuilder output,
        string indent,
        Action<string, Dictionary<ISymbol, string>, LoopControl, StringBuilder, string> emitTerminal)
    {
        var stage = stages[index];
        var sv = stageVars[index];
        if (stage.PrimaryArg is not { } collSel)
            return;
        var idxArg = EmitIndexedVar(sv, state, output, indent);
        var innerBindings = BindLambdaParameters(collSel, currentVar, idxArg, bindings, state.Model);
        var innerExpr = ExtractLambdaExpression(collSel);
        if (innerExpr is null)
            return;

        if (!TryClassifyInnerCollection(innerExpr, state, out var innerSource))
            return;
        var innerExitSlot = new MarkedYieldInliner.LabelSlot(state.NextTemp("c2c_sm_inner_end"));
        EmitSourceDriver(
            innerSource,
            reverse: false,
            innerBindings,
            state,
            innerExitSlot,
            output,
            indent,
            (innerVar, innerType, _, nestedCtrl, sb, bodyIndent) =>
            {
                var nextVar = innerVar;
                var nextType = innerType;
                if (stage.SecondaryArg is { } resSel)
                {
                    var projected = EvalLambda(resSel, currentVar, innerVar, bindings, state, sb, bodyIndent);
                    nextVar = state.NextTemp("c2c_sm");
                    nextType = stage.OutputElementType;
                    sb.Append(bodyIndent).Append(state.FormatType(nextType)).Append(' ').Append(nextVar)
                        .Append(" = ").Append(projected).Append(';').Append(state.NewLine);
                }
                var mergedCtrl = new LoopControl(UseGotoForExit: true, nestedCtrl.UseGotoForContinue, outerCtrl.ExitLabel, nestedCtrl.ContinueLabel);
                EmitPipelineStages(stages, index + 1, stageVars, nextVar, nextType, bindings, state, mergedCtrl, sb, bodyIndent, emitTerminal);
            });
        if (innerExitSlot.Used)
            output.Append(indent).Append(innerExitSlot.Name).Append(":;").Append(state.NewLine);
    }

    private static bool TryClassifyInnerCollection(
        ExpressionSyntax innerExpr,
        LowerState state,
        [NotNullWhen(true)] out LinqSource? innerSource)
    {
        innerSource = null;
        if (UnwrapParens(innerExpr) is InvocationExpressionSyntax inv &&
            TryExtractLinqCall(inv, state.Model, out var method, out _, out var args) &&
            string.Equals(method.Name, "Range", StringComparison.Ordinal) &&
            args.Length == 2)
        {
            var intType = state.Context.Compilation.GetSpecialType(SpecialType.System_Int32);
            innerSource = new LinqSource(LinqSourceKind.Range, inv, intType, args[0], args[1], null);
            return true;
        }
        if (MarkedYieldInliner.TryResolveYieldIteratorCall(innerExpr, state.Model, state.Context, out var yieldInfo))
        {
            if (MarkedYieldInliner.IsRecursiveIterator(yieldInfo, state.Context))
            {
                state.Context.RefuseMethod(yieldInfo.Symbol, state.CallerSymbol, innerExpr.GetLocation(), "recursive yield iterator cannot be fused inside SelectMany", "Rewrite without recursion");
                return false;
            }
            innerSource = new LinqSource(LinqSourceKind.YieldIterator, innerExpr, yieldInfo.ElementType, null, null, yieldInfo);
            return true;
        }
        var t = state.Model.GetTypeInfo(innerExpr).Type;
        if (IsDirectSequenceExpression(innerExpr) && TryGetSequenceElementType(t, out var elemType))
        {
            innerSource = new LinqSource(LinqSourceKind.Sequence, innerExpr, elemType, null, null, null);
            return true;
        }
        state.Context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            innerExpr.GetLocation(),
            innerExpr.ToString(),
            "nested LINQ query or non-direct inner sequence in SelectMany is not supported",
            "Use a direct array/list/span, Enumerable.Range, or a non-recursive yield iterator inside SelectMany"));
        return false;
    }

    private static TerminalVars EmitTerminalInit(
        LinqTerminal terminal,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var tv = new TerminalVars();
        var line = terminal.Invocation?.GetLocation().GetLineSpan().StartLinePosition.Line + 1 ?? 1;
        switch (terminal.Kind)
        {
            case LinqTerminalKind.Sum:
                InitSumTerminal(terminal, tv, line, state, output, indent);
                break;
            case LinqTerminalKind.Average:
                InitAverageTerminal(terminal, tv, line, state, output, indent);
                break;
            case LinqTerminalKind.Count:
            case LinqTerminalKind.LongCount:
                InitCountTerminal(terminal, tv, line, state, output, indent);
                break;
            case LinqTerminalKind.Any:
            case LinqTerminalKind.All:
                tv.ResultVar = state.NextTemp(terminal.Kind == LinqTerminalKind.Any ? "c2c_any" : "c2c_all");
                output.Append(indent).Append("bool ").Append(tv.ResultVar)
                    .Append(terminal.Kind == LinqTerminalKind.Any ? " = false;" : " = true;").Append(state.NewLine);
                break;
            default:
                InitRemainingTerminal(terminal, tv, line, outerBindings, state, output, indent);
                break;
        }
        return tv;
    }

    private static void InitSumTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        tv.ResultVar = state.NextTemp("c2c_sum");
        var elem = terminal.InputElementType.SpecialType;
        if (elem == SpecialType.System_Int32)
        {
            state.UsesCheckedIntHelpers = true;
            state.UsesError = true;
            state.Context.UsesIntHelpers = true;
            tv.OverflowCode = state.Context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
            output.Append(indent).Append("int ").Append(tv.ResultVar).Append(" = 0;").Append(state.NewLine);
        }
        else if (elem == SpecialType.System_Int64)
        {
            state.UsesCheckedIntHelpers = true;
            state.UsesError = true;
            state.Context.UsesIntHelpers = true;
            tv.OverflowCode = state.Context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
            output.Append(indent).Append("long long ").Append(tv.ResultVar).Append(" = 0LL;").Append(state.NewLine);
        }
        else if (elem is SpecialType.System_Single or SpecialType.System_Double)
        {
            state.UsesExactFloatOrder = true;
            output.Append(indent).Append("double ").Append(tv.ResultVar).Append(" = 0.0;").Append(state.NewLine);
        }
        else
        {
            ReportUnsupportedElementType(terminal, "Sum", state);
        }
    }

    private static void InitAverageTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var elem = terminal.InputElementType.SpecialType;
        if (elem is not (SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_Single or SpecialType.System_Double))
        {
            ReportUnsupportedElementType(terminal, "Average", state);
            return;
        }
        tv.ResultVar = state.NextTemp("c2c_avg_sum");
        tv.CountVar = state.NextTemp("c2c_avg_cnt");
        state.UsesCheckedIntHelpers = true;
        state.UsesError = true;
        state.Context.UsesIntHelpers = true;
        tv.OverflowCode = state.Context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
        tv.EmptyCode = state.Context.RegisterError("InvalidOperationException", line, "Sequence contains no elements.");
        if (elem is SpecialType.System_Double or SpecialType.System_Single)
        {
            state.UsesExactFloatOrder = true;
            output.Append(indent).Append("double ").Append(tv.ResultVar).Append(" = 0.0;").Append(state.NewLine);
        }
        else
        {
            output.Append(indent).Append("long long ").Append(tv.ResultVar).Append(" = 0LL;").Append(state.NewLine);
        }
        output.Append(indent).Append("long long ").Append(tv.CountVar).Append(" = 0LL;").Append(state.NewLine);
    }

    private static void ReportUnsupportedElementType(LinqTerminal terminal, string opName, LowerState state)
    {
        var loc = terminal.Invocation?.GetLocation() ?? Location.None;
        state.Context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            loc,
            "Enumerable." + opName,
            "LINQ " + opName + " on element type '" + terminal.InputElementType.ToDisplayString() + "' is not supported yet",
            "Use int, long, float, or double elements, or write an explicit loop"));
    }

    private static void InitCountTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var isLong = terminal.Kind == LinqTerminalKind.LongCount;
        tv.ResultVar = state.NextTemp("c2c_cnt");
        state.UsesCheckedIntHelpers = true;
        state.UsesError = true;
        state.Context.UsesIntHelpers = true;
        tv.OverflowCode = state.Context.RegisterError("OverflowException", line, "Arithmetic operation resulted in an overflow.");
        output.Append(indent).Append(isLong ? "long long " : "int ").Append(tv.ResultVar)
            .Append(isLong ? " = 0LL;" : " = 0;").Append(state.NewLine);
    }

    private static void InitRemainingTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        switch (terminal.Kind)
        {
            case LinqTerminalKind.First:
            case LinqTerminalKind.Last:
            case LinqTerminalKind.Min:
            case LinqTerminalKind.Max:
                InitRequiredElementTerminal(terminal, tv, line, state, output, indent);
                break;
            case LinqTerminalKind.FirstOrDefault:
            case LinqTerminalKind.LastOrDefault:
                InitOrDefaultTerminal(terminal, tv, outerBindings, state, output, indent);
                break;
            case LinqTerminalKind.Aggregate:
                InitAggregateTerminal(terminal, tv, line, outerBindings, state, output, indent);
                break;
            case LinqTerminalKind.ToArray:
            case LinqTerminalKind.ToList:
                InitMaterializeTerminal(terminal, tv, line, state, output, indent);
                break;
        }
    }

    private static void InitRequiredElementTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        tv.HasVar = state.NextTemp("c2c_has");
        tv.ResultVar = state.NextTemp("c2c_res");
        state.UsesError = true;
        var emptyMsg = terminal.HasPredicate ? "Sequence contains no matching element." : "Sequence contains no elements.";
        tv.EmptyCode = state.Context.RegisterError("InvalidOperationException", line, emptyMsg);
        output.Append(indent).Append("bool ").Append(tv.HasVar).Append(" = false;").Append(state.NewLine);
        output.Append(indent).Append(state.FormatType(terminal.ResultType)).Append(' ').Append(tv.ResultVar).Append(" = {};").Append(state.NewLine);
    }

    private static void InitOrDefaultTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        tv.ResultVar = state.NextTemp("c2c_res");
        var defVal = "{}";
        if (terminal.SeedOrDefaultExpr is { } defExpr)
        {
            var pre = new List<string>();
            defVal = LowerExpr(defExpr, outerBindings, state, pre);
            EmitPreLines(pre, output, indent, state.NewLine);
        }
        output.Append(indent).Append(state.FormatType(terminal.ResultType)).Append(' ').Append(tv.ResultVar).Append(" = ").Append(defVal).Append(';').Append(state.NewLine);
    }

    private static void InitMaterializeTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        tv.ListVar = state.NextTemp("c2c_list");
        tv.ResultVar = tv.ListVar;
        state.UsesMemoryArena = true;
        state.UsesListHelper = true;
        state.UsesError = true;
        state.Context.UsesMemoryArena = true;
        state.Context.UsesListHelper = true;
        tv.OomCode = state.Context.RegisterError("OutOfMemoryException", line, "Not enough memory for LINQ materialization.");
        output.Append(indent).Append("csharp2cuda_list<").Append(state.FormatType(terminal.InputElementType))
            .Append("> ").Append(tv.ListVar).Append(" = {};").Append(state.NewLine);
    }

    private static void InitAggregateTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        int line,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        tv.ResultVar = state.NextTemp("c2c_agg");
        if (terminal.SeedOrDefaultExpr is { } seedExpr)
        {
            var pre = new List<string>();
            var seedVal = LowerExpr(seedExpr, outerBindings, state, pre);
            EmitPreLines(pre, output, indent, state.NewLine);
            var accType = state.Model.GetTypeInfo(seedExpr).Type ?? terminal.ResultType;
            output.Append(indent).Append(state.FormatType(accType)).Append(' ').Append(tv.ResultVar)
                .Append(" = ").Append(seedVal).Append(';').Append(state.NewLine);
            return;
        }
        tv.HasVar = state.NextTemp("c2c_has");
        state.UsesError = true;
        tv.EmptyCode = state.Context.RegisterError("InvalidOperationException", line, "Sequence contains no elements.");
        output.Append(indent).Append("bool ").Append(tv.HasVar).Append(" = false;").Append(state.NewLine);
        output.Append(indent).Append(state.FormatType(terminal.InputElementType)).Append(' ').Append(tv.ResultVar).Append(" = {};").Append(state.NewLine);
    }

    private static void EmitTerminalStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl ctrl,
        StringBuilder output,
        string indent)
    {
        switch (terminal.Kind)
        {
            case LinqTerminalKind.Sum:
                EmitSumStep(terminal, tv, elemVar, state, output, indent);
                break;
            case LinqTerminalKind.Average:
                EmitAverageStep(terminal, tv, elemVar, state, output, indent);
                break;
            case LinqTerminalKind.Count:
            case LinqTerminalKind.LongCount:
                EmitCountStep(terminal, tv, state, output, indent);
                break;
            case LinqTerminalKind.Any:
                output.Append(indent).Append(tv.ResultVar).Append(" = true; ").Append(EmitExitJump(ctrl)).Append(state.NewLine);
                break;
            case LinqTerminalKind.All:
                if (terminal.LambdaArg is not { } allPred)
                    break;
                var cond = EvalLambda(allPred, elemVar, null, bindings, state, output, indent);
                output.Append(indent).Append("if (!(").Append(cond).Append(")) { ").Append(tv.ResultVar).Append(" = false; ")
                    .Append(EmitExitJump(ctrl)).Append(" }").Append(state.NewLine);
                break;
            default:
                EmitElementOrMaterializeStep(terminal, tv, elemVar, bindings, state, ctrl, output, indent);
                break;
        }
    }

    private static void EmitSumStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var elem = terminal.InputElementType.SpecialType;
        if (elem == SpecialType.System_Int32)
        {
            output.Append(indent).Append(tv.ResultVar).Append(" = csharp2cuda_i32_add_checked(").Append(tv.ResultVar)
                .Append(", ").Append(elemVar).Append(", error, ").Append(tv.OverflowCode.ToString(CultureInfo.InvariantCulture))
                .Append(");").Append(state.NewLine);
            output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
        }
        else if (elem == SpecialType.System_Int64)
        {
            output.Append(indent).Append(tv.ResultVar).Append(" = csharp2cuda_i64_add_checked(").Append(tv.ResultVar)
                .Append(", ").Append(elemVar).Append(", error, ").Append(tv.OverflowCode.ToString(CultureInfo.InvariantCulture))
                .Append(");").Append(state.NewLine);
            output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
        }
        else if (elem == SpecialType.System_Single)
        {
            output.Append(indent).Append(tv.ResultVar).Append(" = __dadd_rn(").Append(tv.ResultVar)
                .Append(", (double)(").Append(elemVar).Append("));").Append(state.NewLine);
        }
        else
        {
            output.Append(indent).Append(tv.ResultVar).Append(" = __dadd_rn(").Append(tv.ResultVar)
                .Append(", ").Append(elemVar).Append(");").Append(state.NewLine);
        }
    }

    private static void EmitAverageStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var elem = terminal.InputElementType.SpecialType;
        var ov = tv.OverflowCode.ToString(CultureInfo.InvariantCulture);
        if (elem is SpecialType.System_Double or SpecialType.System_Single)
        {
            var castVal = elem == SpecialType.System_Single ? "(double)(" + elemVar + ")" : elemVar;
            output.Append(indent).Append(tv.ResultVar).Append(" = __dadd_rn(").Append(tv.ResultVar)
                .Append(", ").Append(castVal).Append(");").Append(state.NewLine);
        }
        else
        {
            output.Append(indent).Append(tv.ResultVar).Append(" = csharp2cuda_i64_add_checked(").Append(tv.ResultVar)
                .Append(", (long long)(").Append(elemVar).Append("), error, ").Append(ov).Append(");").Append(state.NewLine);
            output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
        }
        output.Append(indent).Append(tv.CountVar).Append(" = csharp2cuda_i64_add_checked(").Append(tv.CountVar)
            .Append(", 1LL, error, ").Append(ov).Append(");").Append(state.NewLine);
        output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
    }

    private static void EmitCountStep(
        LinqTerminal terminal,
        TerminalVars tv,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var isLong = terminal.Kind == LinqTerminalKind.LongCount;
        var fn = isLong ? "csharp2cuda_i64_add_checked" : "csharp2cuda_i32_add_checked";
        var one = isLong ? "1LL" : "1";
        output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(fn).Append('(').Append(tv.ResultVar)
            .Append(", ").Append(one).Append(", error, ").Append(tv.OverflowCode.ToString(CultureInfo.InvariantCulture))
            .Append(");").Append(state.NewLine);
        output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
    }

    private static void EmitElementOrMaterializeStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        LoopControl ctrl,
        StringBuilder output,
        string indent)
    {
        switch (terminal.Kind)
        {
            case LinqTerminalKind.First:
                output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; ")
                    .Append(tv.HasVar).Append(" = true; ").Append(EmitExitJump(ctrl)).Append(state.NewLine);
                break;
            case LinqTerminalKind.FirstOrDefault:
                output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; ")
                    .Append(EmitExitJump(ctrl)).Append(state.NewLine);
                break;
            case LinqTerminalKind.Last:
                output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; ")
                    .Append(tv.HasVar).Append(" = true;").Append(state.NewLine);
                break;
            case LinqTerminalKind.LastOrDefault:
                output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(elemVar).Append(';').Append(state.NewLine);
                break;
            case LinqTerminalKind.Min:
            case LinqTerminalKind.Max:
                EmitMinMaxStep(terminal, tv, elemVar, state, output, indent);
                break;
            case LinqTerminalKind.Aggregate:
                EmitAggregateStep(terminal, tv, elemVar, bindings, state, output, indent);
                break;
            case LinqTerminalKind.ToArray:
            case LinqTerminalKind.ToList:
                output.Append(indent).Append("csharp2cuda_add(&").Append(tv.ListVar).Append(", ").Append(elemVar)
                    .Append(", memory, memory_length, ").Append(state.MemUsedExpr).Append(", error, ")
                    .Append(tv.OomCode.ToString(CultureInfo.InvariantCulture)).Append(");").Append(state.NewLine);
                output.Append(indent).Append("if (error != nullptr && error->code != 0) ").Append(state.BuildErrorReturn()).Append(state.NewLine);
                break;
        }
    }

    private static void EmitMinMaxStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var isMin = terminal.Kind == LinqTerminalKind.Min;
        var isFloat = terminal.InputElementType.SpecialType is SpecialType.System_Double or SpecialType.System_Single;
        if (isFloat)
        {
            var cmp = isMin
                ? "(" + elemVar + " < " + tv.ResultVar + " || isnan(" + elemVar + "))"
                : "(" + elemVar + " > " + tv.ResultVar + " || isnan(" + tv.ResultVar + "))";
            output.Append(indent).Append("if (!").Append(tv.HasVar).Append(") { ").Append(tv.ResultVar)
                .Append(" = ").Append(elemVar).Append("; ").Append(tv.HasVar).Append(" = true; } else if ")
                .Append(cmp).Append(" { ").Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; }").Append(state.NewLine);
            return;
        }
        var op = isMin ? " < " : " > ";
        output.Append(indent).Append("if (!").Append(tv.HasVar).Append(" || ").Append(elemVar).Append(op).Append(tv.ResultVar)
            .Append(") { ").Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; ").Append(tv.HasVar).Append(" = true; }").Append(state.NewLine);
    }

    private static void EmitAggregateStep(
        LinqTerminal terminal,
        TerminalVars tv,
        string elemVar,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        if (terminal.LambdaArg is not { } aggFunc)
            return;
        if (tv.HasVar is not null)
        {
            output.Append(indent).Append("if (!").Append(tv.HasVar).Append(')').Append(state.NewLine);
            output.Append(indent).Append("{ ").Append(tv.ResultVar).Append(" = ").Append(elemVar).Append("; ")
                .Append(tv.HasVar).Append(" = true; }").Append(state.NewLine);
            output.Append(indent).Append("else").Append(state.NewLine);
            output.Append(indent).Append('{').Append(state.NewLine);
            var updated = EvalLambda(aggFunc, tv.ResultVar, elemVar, bindings, state, output, indent + "    ");
            output.Append(indent).Append("    ").Append(tv.ResultVar).Append(" = ").Append(updated).Append(';').Append(state.NewLine);
            output.Append(indent).Append('}').Append(state.NewLine);
            return;
        }
        var next = EvalLambda(aggFunc, tv.ResultVar, elemVar, bindings, state, output, indent);
        output.Append(indent).Append(tv.ResultVar).Append(" = ").Append(next).Append(';').Append(state.NewLine);
    }

    private static void EmitTerminalFinalize(
        LinqTerminal terminal,
        TerminalVars tv,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        switch (terminal.Kind)
        {
            case LinqTerminalKind.Sum when terminal.InputElementType.SpecialType == SpecialType.System_Single:
                var fSum = state.NextTemp("c2c_fsum");
                output.Append(indent).Append("float ").Append(fSum).Append(" = (float)").Append(tv.ResultVar).Append(';').Append(state.NewLine);
                tv.ResultVar = fSum;
                break;
            case LinqTerminalKind.Average:
                FinalizeAverageTerminal(terminal, tv, state, output, indent);
                break;
            case LinqTerminalKind.First:
            case LinqTerminalKind.Last:
            case LinqTerminalKind.Min:
            case LinqTerminalKind.Max:
                output.Append(indent).Append("if (!").Append(tv.HasVar).Append(") ")
                    .Append(state.BuildErrorAction(tv.EmptyCode)).Append(state.NewLine);
                break;
            case LinqTerminalKind.Aggregate:
                FinalizeAggregateTerminal(terminal, tv, outerBindings, state, output, indent);
                break;
            case LinqTerminalKind.ToList:
                tv.LengthVar = tv.ListVar + ".count";
                break;
            case LinqTerminalKind.ToArray:
                FinalizeToArrayTerminal(terminal, tv, state, output, indent);
                break;
        }
    }

    private static void FinalizeAverageTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        output.Append(indent).Append("if (").Append(tv.CountVar).Append(" == 0LL) ")
            .Append(state.BuildErrorAction(tv.EmptyCode)).Append(state.NewLine);
        var avgVar = state.NextTemp("c2c_avg");
        var isSingle = terminal.InputElementType.SpecialType == SpecialType.System_Single;
        var num = terminal.InputElementType.SpecialType is SpecialType.System_Double or SpecialType.System_Single
            ? tv.ResultVar
            : "(double)" + tv.ResultVar;
        var div = "__ddiv_rn(" + num + ", (double)" + tv.CountVar + ")";
        if (isSingle)
            output.Append(indent).Append("float ").Append(avgVar).Append(" = (float)").Append(div).Append(';').Append(state.NewLine);
        else
            output.Append(indent).Append("double ").Append(avgVar).Append(" = ").Append(div).Append(';').Append(state.NewLine);
        tv.ResultVar = avgVar;
    }

    private static void FinalizeAggregateTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        if (tv.HasVar is not null)
        {
            output.Append(indent).Append("if (!").Append(tv.HasVar).Append(") ")
                .Append(state.BuildErrorAction(tv.EmptyCode)).Append(state.NewLine);
        }
        if (terminal.ResultSelectorExpr is { } resSel)
        {
            var projected = EvalLambda(resSel, tv.ResultVar, null, outerBindings, state, output, indent);
            var finalVar = state.NextTemp("c2c_agg_res");
            output.Append(indent).Append(state.FormatType(terminal.ResultType)).Append(' ').Append(finalVar)
                .Append(" = ").Append(projected).Append(';').Append(state.NewLine);
            tv.ResultVar = finalVar;
        }
    }

    private static void FinalizeToArrayTerminal(
        LinqTerminal terminal,
        TerminalVars tv,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var elemType = state.FormatType(terminal.InputElementType);
        var arrVar = state.NextTemp("c2c_arr");
        var lenVar = arrVar + "_length";
        var copyIdx = state.NextTemp("c2c_copy_i");
        var oom = tv.OomCode.ToString(CultureInfo.InvariantCulture);
        output.Append(indent).Append("int ").Append(lenVar).Append(" = ").Append(tv.ListVar).Append(".count;").Append(state.NewLine);
        output.Append(indent).Append(elemType).Append("* ").Append(arrVar).Append(" = ").Append(lenVar)
            .Append(" > 0 ? csharp2cuda_new<").Append(elemType).Append(">(memory, memory_length, ").Append(state.MemUsedExpr)
            .Append(", ").Append(lenVar).Append(", error, ").Append(oom).Append(") : nullptr;").Append(state.NewLine);
        output.Append(indent).Append("if (").Append(lenVar).Append(" > 0 && ").Append(arrVar).Append(" == nullptr) ")
            .Append(state.BuildErrorAction(tv.OomCode)).Append(state.NewLine);
        output.Append(indent).Append("for (int ").Append(copyIdx).Append(" = 0; ").Append(copyIdx).Append(" < ").Append(lenVar)
            .Append("; ").Append(copyIdx).Append("++) ").Append(arrVar).Append('[').Append(copyIdx).Append("] = ")
            .Append(tv.ListVar).Append(".data[").Append(copyIdx).Append("];").Append(state.NewLine);
        tv.ResultVar = arrVar;
        tv.LengthVar = lenVar;
    }

    private static string? EmitIndexedVar(StageRuntimeVars sv, LowerState state, StringBuilder output, string indent)
    {
        if (sv.IndexVar is null)
            return null;
        var cur = state.NextTemp("c2c_cur_idx");
        output.Append(indent).Append("int ").Append(cur).Append(" = ").Append(sv.IndexVar).Append("++;").Append(state.NewLine);
        return cur;
    }

    private static string EmitExitJump(LoopControl ctrl)
    {
        if (!ctrl.UseGotoForExit)
            return "break;";
        ctrl.ExitLabel.Used = true;
        return "goto " + ctrl.ExitLabel.Name + ";";
    }

    private static string EmitContinueJump(LoopControl ctrl)
    {
        if (!ctrl.UseGotoForContinue || ctrl.ContinueLabel is null)
            return "continue;";
        ctrl.ContinueLabel.Used = true;
        return "goto " + ctrl.ContinueLabel.Name + ";";
    }

    private static string EvalLambda(
        ExpressionSyntax lambdaExpr,
        string arg0,
        string? arg1,
        Dictionary<ISymbol, string> outerBindings,
        LowerState state,
        StringBuilder output,
        string indent)
    {
        var unwrapped = UnwrapParens(lambdaExpr);
        if (unwrapped is LambdaExpressionSyntax lambda)
        {
            var lambdaBindings = BindLambdaParameters(lambda, arg0, arg1, outerBindings, state.Model);
            if (lambda.ExpressionBody is { } exprBody)
            {
                var pre = new List<string>();
                var rendered = LowerExpr(exprBody, lambdaBindings, state, pre);
                EmitPreLines(pre, output, indent, state.NewLine);
                return rendered;
            }
            if (lambda.Block is { Statements.Count: 1 } singleBlock &&
                singleBlock.Statements[0] is ReturnStatementSyntax { Expression: { } retExpr })
            {
                var pre = new List<string>();
                var rendered = LowerExpr(retExpr, lambdaBindings, state, pre);
                EmitPreLines(pre, output, indent, state.NewLine);
                return rendered;
            }
        }
        if (state.Model.GetSymbolInfo(unwrapped).Symbol is IMethodSymbol methodGroup)
        {
            var name = state.Context.Methods.TryGetValue(methodGroup, out var plan) ? plan.EmittedName : methodGroup.Name;
            return arg1 is null ? name + "(" + arg0 + ")" : name + "(" + arg0 + ", " + arg1 + ")";
        }
        state.Context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            lambdaExpr.GetLocation(),
            lambdaExpr.ToString(),
            "complex block lambda inside LINQ operator is not supported",
            "Use an expression-bodied lambda inside the LINQ operator"));
        return "0";
    }

    private static Dictionary<ISymbol, string> BindLambdaParameters(
        ExpressionSyntax lambdaExpr,
        string arg0,
        string? arg1,
        Dictionary<ISymbol, string> outerBindings,
        SemanticModel model)
    {
        var bindings = CopyBindings(outerBindings);
        var unwrapped = UnwrapParens(lambdaExpr);
        if (unwrapped is SimpleLambdaExpressionSyntax simple)
        {
            if (model.GetDeclaredSymbol(simple.Parameter) is { } p0)
                bindings[p0] = arg0;
        }
        else if (unwrapped is ParenthesizedLambdaExpressionSyntax paren)
        {
            var ps = paren.ParameterList.Parameters;
            if (ps.Count >= 1 && model.GetDeclaredSymbol(ps[0]) is { } p0)
                bindings[p0] = arg0;
            if (ps.Count >= 2 && arg1 is not null && model.GetDeclaredSymbol(ps[1]) is { } p1)
                bindings[p1] = arg1;
        }
        return bindings;
    }

    private static ExpressionSyntax? ExtractLambdaExpression(ExpressionSyntax lambdaExpr)
    {
        var unwrapped = UnwrapParens(lambdaExpr);
        if (unwrapped is LambdaExpressionSyntax lambda)
        {
            if (lambda.ExpressionBody is { } expr)
                return expr;
            if (lambda.Block is { Statements.Count: 1 } block &&
                block.Statements[0] is ReturnStatementSyntax { Expression: { } retExpr })
            {
                return retExpr;
            }
        }
        return null;
    }

    private static int GetLambdaParameterCount(ExpressionSyntax? expr)
    {
        if (expr is null)
            return 0;
        return UnwrapParens(expr) switch
        {
            SimpleLambdaExpressionSyntax => 1,
            ParenthesizedLambdaExpressionSyntax p => p.ParameterList.Parameters.Count,
            _ => 0
        };
    }

    private static string LowerExpr(
        ExpressionSyntax expr,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        if (state.Options.LowerExpression is { } custom)
            return custom(expr, bindings, pre);
        return LowerExprDefault(expr, bindings, state, pre);
    }

    private static string LowerExprDefault(
        ExpressionSyntax expr,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        return expr switch
        {
            ParenthesizedExpressionSyntax p => "(" + LowerExprDefault(p.Expression, bindings, state, pre) + ")",
            LiteralExpressionSyntax lit => LowerLiteral(lit, state.Model),
            IdentifierNameSyntax id => LowerIdentifier(id, bindings, state.Model),
            DefaultExpressionSyntax => "{}",
            BinaryExpressionSyntax bin => LowerBinary(bin, bindings, state, pre),
            PrefixUnaryExpressionSyntax pfx => LowerPrefix(pfx, bindings, state, pre),
            ConditionalExpressionSyntax cond => "((" + LowerExprDefault(cond.Condition, bindings, state, pre) + ") ? (" + LowerExprDefault(cond.WhenTrue, bindings, state, pre) + ") : (" + LowerExprDefault(cond.WhenFalse, bindings, state, pre) + "))",
            CastExpressionSyntax cast => LowerCast(cast, bindings, state, pre),
            ElementAccessExpressionSyntax elem => LowerExprDefault(elem.Expression, bindings, state, pre) + "[" + LowerExprDefault(elem.ArgumentList.Arguments[0].Expression, bindings, state, pre) + "]",
            MemberAccessExpressionSyntax ma => LowerMemberAccess(ma, bindings, state, pre),
            InvocationExpressionSyntax inv => LowerCall(inv, bindings, state, pre),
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

    private static string LowerIdentifier(IdentifierNameSyntax id, Dictionary<ISymbol, string> bindings, SemanticModel model)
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
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        var left = LowerExprDefault(bin.Left, bindings, state, pre);
        var right = LowerExprDefault(bin.Right, bindings, state, pre);
        var resType = state.Model.GetTypeInfo(bin).Type;
        var lType = state.Model.GetTypeInfo(bin.Left).Type;
        var rType = state.Model.GetTypeInfo(bin.Right).Type;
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
        LowerState state,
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
        LowerState state,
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
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        var constant = state.Model.GetConstantValue(pfx);
        if (constant.HasValue)
            return MarkedLiteralFormatter.Format(constant.Value, state.Model.GetTypeInfo(pfx).Type);
        var op = LowerExprDefault(pfx.Operand, bindings, state, pre);
        var type = state.Model.GetTypeInfo(pfx.Operand).Type;
        if (pfx.IsKind(SyntaxKind.UnaryMinusExpression) && type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            state.Context.UsesIntHelpers = true;
            return "csharp2cuda_" + (type.SpecialType == SpecialType.System_Int64 ? "i64" : "i32") + "_neg(" + op + ")";
        }
        return "(" + pfx.OperatorToken.Text + op + ")";
    }

    private static string LowerCast(
        CastExpressionSyntax cast,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        var target = state.Model.GetTypeInfo(cast.Type).Type;
        var operand = LowerExprDefault(cast.Expression, bindings, state, pre);
        if (target is null)
            return operand;
        return "((" + state.FormatType(target) + ")(" + operand + "))";
    }

    private static string LowerMemberAccess(
        MemberAccessExpressionSyntax ma,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        var sym = state.Model.GetSymbolInfo(ma).Symbol;
        if (sym is IFieldSymbol { IsStatic: true, HasConstantValue: true } field)
            return MarkedLiteralFormatter.Format(field.ConstantValue, field.Type);
        var target = LowerExprDefault(ma.Expression, bindings, state, pre);
        var name = ma.Name.Identifier.ValueText;
        var targetSym = state.Model.GetSymbolInfo(ma.Expression).Symbol;
        if (string.Equals(name, "Count", StringComparison.Ordinal))
        {
            if (targetSym is not null && state.Options.LocalLists is { } locals && locals.Contains(targetSym))
                return target + ".count";
            if (targetSym is not null && state.Options.LocalListRefs is { } listRefs && listRefs.Contains(targetSym))
                return target + "->count";
            if (targetSym is not null && state.Options.WritableLists is { } wLists && wLists.Contains(targetSym))
                return "(*" + target + "_count)";
            return target + "_length";
        }
        if (string.Equals(name, "Length", StringComparison.Ordinal))
        {
            if (targetSym is not null && state.Options.LengthNames is { } lenMap && lenMap.TryGetValue(targetSym, out var mapped))
                return mapped;
            return target + "_length";
        }
        return target + "." + name;
    }

    private static string LowerCall(
        InvocationExpressionSyntax inv,
        Dictionary<ISymbol, string> bindings,
        LowerState state,
        List<string> pre)
    {
        if (state.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol method)
            return inv.ToString();
        if (MarkedContext.IsNonExactMathMethod(method))
        {
            state.Context.RefuseMethod(method, state.CallerSymbol, inv.GetLocation(), "non-exact math function has no bit-exact CUDA equivalent", "Use Supprocom.CSharp2CUDA.Functions if CUDA rounding is intended");
            return "0";
        }
        var args = new StringBuilder();
        var first = true;
        foreach (var arg in inv.ArgumentList.Arguments)
        {
            if (!first)
                args.Append(", ");
            first = false;
            args.Append(LowerExprDefault(arg.Expression, bindings, state, pre));
        }
        var typeName = method.ContainingType?.ToDisplayString();
        if (typeName is "System.Math" or "System.MathF")
        {
            var isDouble = string.Equals(typeName, "System.Math", StringComparison.Ordinal);
            if (string.Equals(method.Name, "Sqrt", StringComparison.Ordinal))
                return (isDouble ? "__dsqrt_rn(" : "__fsqrt_rn(") + args + ")";
            if (string.Equals(method.Name, "Floor", StringComparison.Ordinal))
                return (isDouble ? "floor(" : "floorf(") + args + ")";
            if (string.Equals(method.Name, "Ceiling", StringComparison.Ordinal))
                return (isDouble ? "ceil(" : "ceilf(") + args + ")";
        }
        var fn = state.Context.Methods.TryGetValue(method, out var plan) ? plan.EmittedName : method.Name;
        return fn + "(" + args + ")";
    }

    private static bool TryExtractLinqCall(
        InvocationExpressionSyntax inv,
        SemanticModel model,
        [NotNullWhen(true)] out IMethodSymbol? method,
        out ExpressionSyntax? receiver,
        out ImmutableArray<ExpressionSyntax> extraArgs)
    {
        method = null;
        receiver = null;
        extraArgs = ImmutableArray<ExpressionSyntax>.Empty;
        if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym || !IsLinqEnumerableMethod(sym))
            return false;

        method = sym;
        var builder = ImmutableArray.CreateBuilder<ExpressionSyntax>();
        if (sym.ReducedFrom is not null && inv.Expression is MemberAccessExpressionSyntax ma)
        {
            receiver = ma.Expression;
            foreach (var arg in inv.ArgumentList.Arguments)
                builder.Add(arg.Expression);
        }
        else if (string.Equals(sym.Name, "Range", StringComparison.Ordinal))
        {
            foreach (var arg in inv.ArgumentList.Arguments)
                builder.Add(arg.Expression);
        }
        else if (inv.ArgumentList.Arguments.Count >= 1)
        {
            receiver = inv.ArgumentList.Arguments[0].Expression;
            for (var i = 1; i < inv.ArgumentList.Arguments.Count; i++)
                builder.Add(inv.ArgumentList.Arguments[i].Expression);
        }
        extraArgs = builder.ToImmutable();
        return true;
    }

    private static ITypeSymbol GetFirstSequenceElementType(IMethodSymbol method, SemanticModel model)
    {
        var orig = method.ReducedFrom ?? method;
        if (orig.Parameters.Length > 0 && TryGetSequenceElementType(orig.Parameters[0].Type, out var elem))
        {
            if (elem is ITypeParameterSymbol tp &&
                tp.Ordinal >= 0 &&
                tp.Ordinal < method.TypeArguments.Length &&
                tp.Ordinal < orig.TypeParameters.Length &&
                SymbolEqualityComparer.Default.Equals(orig.TypeParameters[tp.Ordinal], tp))
            {
                return method.TypeArguments[tp.Ordinal];
            }
            return elem;
        }
        if (method.TypeArguments.Length > 0)
            return method.TypeArguments[0];
        return model.Compilation.GetSpecialType(SpecialType.System_Int32);
    }

    private static ITypeSymbol GetResultSequenceElementType(IMethodSymbol method, ITypeSymbol fallback) =>
        TryGetSequenceElementType(method.ReturnType, out var elem) ? elem : fallback;

    private static ITypeSymbol? InferLambdaReturnType(ExpressionSyntax expr, SemanticModel model)
    {
        var unwrapped = UnwrapParens(expr);
        if (unwrapped is LambdaExpressionSyntax { ExpressionBody: { } body })
            return model.GetTypeInfo(body).Type ?? model.GetTypeInfo(body).ConvertedType;
        if (model.GetTypeInfo(expr).ConvertedType is INamedTypeSymbol { TypeArguments.Length: >= 2 } del)
            return del.TypeArguments[^1];
        return null;
    }

    private static bool IsDelegateArgument(ExpressionSyntax expr, SemanticModel model)
    {
        if (UnwrapParens(expr) is LambdaExpressionSyntax)
            return true;
        var converted = model.GetTypeInfo(expr).ConvertedType;
        return converted?.TypeKind == TypeKind.Delegate;
    }

    private static bool TryGetSequenceElementType(ITypeSymbol? type, [NotNullWhen(true)] out ITypeSymbol? elementType)
    {
        if (type is IArrayTypeSymbol { Rank: 1 } arr)
        {
            elementType = arr.ElementType;
            return true;
        }
        if (type?.SpecialType == SpecialType.System_String)
        {
            elementType = null;
            return false;
        }
        if (type is INamedTypeSymbol { TypeArguments.Length: 1 } named)
        {
            var ns = named.ContainingNamespace?.ToDisplayString();
            if ((string.Equals(ns, "System", StringComparison.Ordinal) && named.Name is "Span" or "ReadOnlySpan") ||
                (string.Equals(ns, "System.Collections.Generic", StringComparison.Ordinal) &&
                 named.Name is "List" or "IReadOnlyList" or "IList" or "IReadOnlyCollection" or "ICollection" or "IEnumerable"))
            {
                elementType = named.TypeArguments[0];
                return true;
            }
        }
        elementType = null;
        return false;
    }

    private static bool IsSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { TypeArguments.Length: 1 } named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System", StringComparison.Ordinal) &&
        named.Name is "Span" or "ReadOnlySpan";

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
}
