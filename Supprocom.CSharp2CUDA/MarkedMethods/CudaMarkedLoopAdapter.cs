using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Bridges <see cref="CudaLoopAnalyzer"/> (single source of truth for loop verdicts, nesting,
/// exception rounds, and <c>Cuda.AnyOrder()</c>/<c>Cuda.Unroll()</c> directives) into <c>MarkedMethods/</c>.
/// </summary>
internal static class CudaMarkedLoopAdapter
{
    private const string AnyOrderPlacementError = "Cuda.AnyOrder must stand directly before a loop, once";
    private const string UnrollPlacementError = "Cuda.Unroll must stand directly before a loop, once";
    private const string UnrollArgumentError = "Cuda.Unroll takes no argument or a constant of 1 or more";

    private sealed class PendingDirectives
    {
        public Location? AnyOrderLocation { get; set; }
        public bool HasUnroll { get; set; }
        public int? UnrollCount { get; set; }
        public Location? UnrollLocation { get; set; }
        public bool UnrollInvalidArg { get; set; }
    }

    public static bool IsCudaLoopDirectiveMethod(IMethodSymbol symbol) =>
        string.Equals(symbol.ContainingType?.Name, "Cuda", StringComparison.Ordinal) &&
        symbol.ContainingType?.ContainingNamespace is
        {
            Name: "CSharp2CUDA",
            ContainingNamespace: { Name: "Supprocom", ContainingNamespace.IsGlobalNamespace: true }
        } &&
        symbol.Name is "AnyOrder" or "Unroll";

    public static void Analyze(MarkedMethodPlan method, MarkedContext context)
    {
        if (method.Syntax.Body is null && method.Syntax.ExpressionBody is null)
            return;

        if (method.Syntax.Body is { } directiveBody)
            ScanAndValidateLoopDirectives(directiveBody, method, context, emitDiagnostics: method.SpecializationKey is null);

        var requests = BuildOrderRequests(method);
        var result = CudaLoopAnalyzer.AnalyzeMethod(method.Symbol, method.Model, requests);
        method.LoopAnalysis = result;

        foreach (var conflict in result.DuplicateVariableNameConflicts)
        {
            context.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                method.Syntax.Identifier.GetLocation(),
                $"multiple loops use variable '{conflict.VariableName}'"));
        }

        if (method.Syntax.Body is { } body)
            MapLoopsToSyntax(body, result, method);

        if (HasHeapMutationInAnyLoop(method, context))
            method.ForceSingleThread = true;

        foreach (var loop in result.AllLoops)
        {
            EmitLoopDiagnostic(loop, method, context);
            if (IsParallelMode(loop.ExecutionMode))
                method.HasParallelLoops = true;
        }

        PredictEmissionFlags(method, result, context);
    }

    private static List<CudaLoopOrderRequest> BuildOrderRequests(MarkedMethodPlan method)
    {
        var requests = new List<CudaLoopOrderRequest>(method.AnyOrderLoops.Count);
        foreach (var loopSyntax in method.AnyOrderLoops)
        {
            var line = loopSyntax.GetLocation().GetLineSpan().StartLinePosition.Line + 1;
            requests.Add(new CudaLoopOrderRequest(string.Empty, CudaLoopOrderKind.Any, line, loopSyntax));
        }
        return requests;
    }

    private static void ScanAndValidateLoopDirectives(
        BlockSyntax rootBody,
        MarkedMethodPlan method,
        MarkedContext context,
        bool emitDiagnostics)
    {
        ScanDirectiveStatementList(rootBody.Statements, method, context, emitDiagnostics);
        foreach (var node in rootBody.DescendantNodes())
        {
            if (node is BlockSyntax block)
                ScanDirectiveStatementList(block.Statements, method, context, emitDiagnostics);
            else if (node is SwitchSectionSyntax section)
                ScanDirectiveStatementList(section.Statements, method, context, emitDiagnostics);
            else if (node is ExpressionStatementSyntax exprStmt &&
                     exprStmt.Parent is not (BlockSyntax or SwitchSectionSyntax) &&
                     TryMatchCudaLoopDirective(exprStmt, method.Model, out _, out var isAnyOrder))
            {
                method.DirectiveStatements.Add(exprStmt);
                if (emitDiagnostics)
                    ReportDirectiveError(context, exprStmt.GetLocation(), isAnyOrder ? AnyOrderPlacementError : UnrollPlacementError);
            }
        }
    }

    private static void ScanDirectiveStatementList(
        SyntaxList<StatementSyntax> statements,
        MarkedMethodPlan method,
        MarkedContext context,
        bool emitDiagnostics)
    {
        var pending = new PendingDirectives();
        foreach (var statement in statements)
        {
            if (TryMatchCudaLoopDirective(statement, method.Model, out var inv, out var isAnyOrder))
            {
                method.DirectiveStatements.Add(statement);
                if (isAnyOrder)
                    HandleAnyOrderDirective(statement, inv, pending, context, emitDiagnostics);
                else
                    HandleUnrollDirective(statement, inv, method.Model, pending, context, emitDiagnostics);
                continue;
            }
            if (IsLoopStatement(statement))
                ConsumePendingForLoop(statement, pending, method);
            else
                FlushPendingDirectives(pending, context, emitDiagnostics);
        }
        FlushPendingDirectives(pending, context, emitDiagnostics);
    }

    private static void HandleAnyOrderDirective(
        StatementSyntax statement,
        InvocationExpressionSyntax invocation,
        PendingDirectives pending,
        MarkedContext context,
        bool emitDiagnostics)
    {
        if (pending.AnyOrderLocation is not null || invocation.ArgumentList.Arguments.Count != 0)
        {
            if (emitDiagnostics)
                ReportDirectiveError(context, statement.GetLocation(), AnyOrderPlacementError);
            return;
        }
        pending.AnyOrderLocation = statement.GetLocation();
    }

    private static void HandleUnrollDirective(
        StatementSyntax statement,
        InvocationExpressionSyntax invocation,
        SemanticModel model,
        PendingDirectives pending,
        MarkedContext context,
        bool emitDiagnostics)
    {
        if (pending.HasUnroll)
        {
            if (emitDiagnostics)
                ReportDirectiveError(context, statement.GetLocation(), UnrollPlacementError);
            return;
        }
        pending.HasUnroll = true;
        pending.UnrollLocation = statement.GetLocation();
        var argCount = invocation.ArgumentList.Arguments.Count;
        if (argCount == 0)
        {
            pending.UnrollCount = null;
            pending.UnrollInvalidArg = false;
            return;
        }
        if (argCount == 1 && TryGetConstantPositiveInt(invocation.ArgumentList.Arguments[0].Expression, model, out var count))
        {
            pending.UnrollCount = count;
            pending.UnrollInvalidArg = false;
            return;
        }
        pending.UnrollInvalidArg = true;
        if (emitDiagnostics)
            ReportDirectiveError(context, statement.GetLocation(), UnrollArgumentError);
    }

    private static void ConsumePendingForLoop(StatementSyntax loop, PendingDirectives pending, MarkedMethodPlan method)
    {
        if (pending.AnyOrderLocation is not null)
        {
            method.AnyOrderLoops.Add(loop);
            pending.AnyOrderLocation = null;
        }
        if (pending.HasUnroll)
        {
            if (!pending.UnrollInvalidArg)
                method.UnrollPragmas[loop] = pending.UnrollCount;
            pending.HasUnroll = false;
            pending.UnrollCount = null;
            pending.UnrollLocation = null;
            pending.UnrollInvalidArg = false;
        }
    }

    private static void FlushPendingDirectives(PendingDirectives pending, MarkedContext context, bool emitDiagnostics)
    {
        if (pending.AnyOrderLocation is { } anyLoc)
        {
            if (emitDiagnostics)
                ReportDirectiveError(context, anyLoc, AnyOrderPlacementError);
            pending.AnyOrderLocation = null;
        }
        if (pending.HasUnroll)
        {
            if (emitDiagnostics && !pending.UnrollInvalidArg && pending.UnrollLocation is { } unrollLoc)
                ReportDirectiveError(context, unrollLoc, UnrollPlacementError);
            pending.HasUnroll = false;
            pending.UnrollCount = null;
            pending.UnrollLocation = null;
            pending.UnrollInvalidArg = false;
        }
    }

    private static bool TryMatchCudaLoopDirective(
        StatementSyntax stmt,
        SemanticModel model,
        out InvocationExpressionSyntax invocation,
        out bool isAnyOrder)
    {
        invocation = null!;
        isAnyOrder = false;
        if (stmt is not ExpressionStatementSyntax { Expression: InvocationExpressionSyntax inv } ||
            model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym ||
            !IsCudaLoopDirectiveMethod(sym))
        {
            return false;
        }
        invocation = inv;
        isAnyOrder = string.Equals(sym.Name, "AnyOrder", StringComparison.Ordinal);
        return true;
    }

    private static bool IsLoopStatement(StatementSyntax stmt) =>
        stmt is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax;

    private static bool TryGetConstantPositiveInt(ExpressionSyntax expr, SemanticModel model, out int count)
    {
        count = 0;
        var constant = model.GetConstantValue(expr);
        if (!constant.HasValue || constant.Value is null)
            return false;
        long value;
        switch (constant.Value)
        {
            case sbyte v: value = v; break;
            case byte v: value = v; break;
            case short v: value = v; break;
            case ushort v: value = v; break;
            case int v: value = v; break;
            case uint v: value = v; break;
            case long v: value = v; break;
            case ulong v when v <= long.MaxValue: value = (long)v; break;
            default: return false;
        }
        if (value < 1 || value > int.MaxValue)
            return false;
        count = (int)value;
        return true;
    }

    private static void ReportDirectiveError(MarkedContext context, Location location, string message) =>
        context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.InvalidUnroll, location, message));

    public static void PropagateLoopFlagsFixpoint(MarkedContext context)
    {
        var changed = true;
        while (changed)
        {
            changed = ForceDivergentCalleesSingleThread(context);
            foreach (var method in context.Methods.Values)
            {
                if (PropagateMethodLoopFlags(method, context))
                    changed = true;
            }
            for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            {
                if (PropagateMethodLoopFlags(context.EmittedSpecializations[i], context))
                    changed = true;
            }
        }

        foreach (var method in context.Methods.Values)
            FinalizeLoopFlags(method, context);
        for (var i = 0; i < context.EmittedSpecializations.Count; i++)
            FinalizeLoopFlags(context.EmittedSpecializations[i], context);
    }

    private static bool PropagateMethodLoopFlags(MarkedMethodPlan method, MarkedContext context)
    {
        var changed = false;
        foreach (var calleeSymbol in method.Callees)
        {
            if (context.Methods.TryGetValue(calleeSymbol, out var callee) && PropagatePairLoopFlags(method, callee))
                changed = true;
        }
        var root = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
        if (root is not null)
        {
            foreach (var inv in root.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (context.CallTargets.TryGetValue((method.Symbol, method.SpecializationKey, inv), out var spec) && PropagatePairLoopFlags(method, spec))
                    changed = true;
            }
        }
        return changed;
    }

    private static bool PropagatePairLoopFlags(MarkedMethodPlan method, MarkedMethodPlan callee)
    {
        var changed = false;
        if (PropagateFlag(callee.UsesError, method.UsesError, v => method.UsesError = v))
            changed = true;
        if (PropagateFlag(callee.UsesMemoryArena, method.UsesMemoryArena, v => method.UsesMemoryArena = v))
            changed = true;
        if (PropagateFlag(callee.ForceSingleThread, method.ForceSingleThread, v => method.ForceSingleThread = v))
            changed = true;
        if (PropagateFlag(method.ForceSingleThread, callee.ForceSingleThread, v => callee.ForceSingleThread = v))
            changed = true;
        if (PropagateFlag(callee.UsesMinError, method.UsesMinError, v => method.UsesMinError = v))
            changed = true;
        if (PropagateFlag(callee.UsesWait, method.UsesWait, v => method.UsesWait = v))
            changed = true;
        if (PropagateFlag(callee.NeedsCooperativeKernel, method.NeedsCooperativeKernel, v => method.NeedsCooperativeKernel = v))
            changed = true;
        return changed;
    }

    private static void FinalizeLoopFlags(MarkedMethodPlan method, MarkedContext context)
    {
        if (method.ForceSingleThread)
        {
            method.HasParallelLoops = false;
            method.NeedsCooperativeKernel = false;
            method.UsesWait = false;
            method.UsesMinError = false;
            return;
        }
        if (method.UsesWait)
            context.UsesWait = true;
        if (method.UsesMinError)
            context.UsesMinError = true;
        if (method.NeedsCooperativeKernel)
            context.NeedsCooperativeKernel = true;
    }

    private static bool ForceDivergentCalleesSingleThread(MarkedContext context)
    {
        var changed = false;
        foreach (var method in context.Methods.Values)
        {
            var root = (SyntaxNode?)method.Syntax.Body ?? method.Syntax.ExpressionBody?.Expression;
            if (root is null)
                continue;
            foreach (var inv in root.DescendantNodesAndSelf().OfType<InvocationExpressionSyntax>())
            {
                if (!IsDivergentCallSite(inv, method.Syntax) ||
                    method.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol calleeSym ||
                    !context.Methods.TryGetValue(calleeSym, out var callee) ||
                    callee.ForceSingleThread)
                {
                    continue;
                }
                if (callee.NeedsCooperativeKernel || callee.UsesWait || callee.HasParallelLoops)
                {
                    callee.ForceSingleThread = true;
                    changed = true;
                }
            }
        }
        return changed;
    }

    private static bool IsDivergentCallSite(SyntaxNode inv, SyntaxNode stopAt)
    {
        if (HasConditionalAncestor(inv, stopAt))
            return true;
        var cur = inv.Parent;
        while (cur is not null && !ReferenceEquals(cur, stopAt))
        {
            if (cur is TryStatementSyntax)
                return true;
            cur = cur.Parent;
        }
        return false;
    }

    public static bool IsParallelMode(CudaLoopExecutionMode mode) =>
        mode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;

    public static bool IsCanonicalSimpleFor(ForStatementSyntax forStmt, CudaLoopInfo info, SemanticModel model)
    {
        if (!info.Induction.IsCanonical ||
            info.Induction.StepDirection != CudaLoopStepDirection.Ascending ||
            info.Induction.StepConstant is not { } stepConstant ||
            stepConstant <= 0)
        {
            return false;
        }
        if (forStmt.Declaration is not { Variables.Count: 1 } decl)
            return false;
        if (forStmt.Condition is not BinaryExpressionSyntax bin)
            return false;
        if (decl.Variables[0].Initializer?.Value is { } startExpr && BoundMayEmitPre(startExpr, model))
            return false;
        return !BoundMayEmitPre(bin.Right, model);
    }

    public static bool TryGetCollapsibleInnerFor(ForStatementSyntax outer, out ForStatementSyntax inner)
    {
        if (outer.Statement is ForStatementSyntax direct)
        {
            inner = direct;
            return true;
        }
        if (outer.Statement is BlockSyntax { Statements: { Count: > 0 } stmts } &&
            stmts[^1] is ForStatementSyntax nested &&
            AreLeadingLoopDirectiveStatements(stmts))
        {
            inner = nested;
            return true;
        }
        inner = null!;
        return false;
    }

    private static bool AreLeadingLoopDirectiveStatements(SyntaxList<StatementSyntax> statements)
    {
        var lastIndex = statements.Count - 1;
        var index = 0;
        foreach (var statement in statements)
        {
            if (index++ < lastIndex && !IsCudaLoopDirectiveStatementSyntax(statement))
                return false;
        }
        return true;
    }

    private static bool IsCudaLoopDirectiveStatementSyntax(StatementSyntax statement)
    {
        if (statement is not ExpressionStatementSyntax { Expression: InvocationExpressionSyntax inv })
            return false;
        string name;
        if (inv.Expression is MemberAccessExpressionSyntax { Name: IdentifierNameSyntax memberId } ma)
        {
            if (!IsCudaTypeNameSyntax(ma.Expression))
                return false;
            name = memberId.Identifier.ValueText;
        }
        else if (inv.Expression is IdentifierNameSyntax directId)
        {
            name = directId.Identifier.ValueText;
        }
        else
        {
            return false;
        }
        return name switch
        {
            "AnyOrder" => inv.ArgumentList.Arguments.Count == 0,
            "Unroll" => inv.ArgumentList.Arguments.Count is 0 or 1,
            _ => false
        };
    }

    private static bool IsCudaTypeNameSyntax(ExpressionSyntax expr) => expr switch
    {
        IdentifierNameSyntax { Identifier.ValueText: "Cuda" } => true,
        MemberAccessExpressionSyntax { Name.Identifier.ValueText: "Cuda" } => true,
        AliasQualifiedNameSyntax { Name.Identifier.ValueText: "Cuda" } => true,
        _ => false
    };

    public static bool BodyRequiresThreadZeroFallback(StatementSyntax body, MarkedMethodPlan method, MarkedContext context)
    {
        if (HasUnenclosedBreakOrContinue(body))
            return true;
        foreach (var node in body.DescendantNodes())
        {
            switch (node)
            {
                case ReturnStatementSyntax:
                case ArrayCreationExpressionSyntax:
                case ImplicitArrayCreationExpressionSyntax:
                case CollectionExpressionSyntax:
                    return true;
                case ObjectCreationExpressionSyntax obj when !IsNonArenaObjectCreation(obj, method.Model):
                    return true;
                case InvocationExpressionSyntax inv when IsEffectfulOrArenaInvocation(inv, method, context):
                    return true;
            }
        }
        return false;
    }

    public static bool BodyMayThrowOutsideUnitArrayBounds(StatementSyntax body, SemanticModel model)
    {
        foreach (var node in body.DescendantNodes())
        {
            switch (node)
            {
                case ThrowStatementSyntax:
                case TryStatementSyntax:
                case ReturnStatementSyntax:
                case BreakStatementSyntax:
                case ContinueStatementSyntax:
                case ObjectCreationExpressionSyntax:
                case ArrayCreationExpressionSyntax:
                case ImplicitArrayCreationExpressionSyntax:
                case CollectionExpressionSyntax:
                    return true;
                case BinaryExpressionSyntax bin
                    when bin.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression &&
                         CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(bin).Type):
                    return true;
                case AssignmentExpressionSyntax assign
                    when assign.Kind() is SyntaxKind.DivideAssignmentExpression or SyntaxKind.ModuloAssignmentExpression &&
                         CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(assign.Left).Type):
                    return true;
                case MemberAccessExpressionSyntax ma
                    when string.Equals(ma.Name.Identifier.ValueText, "Value", StringComparison.Ordinal) &&
                         CudaMarkedMethodTranspiler.IsNullableType(model.GetTypeInfo(ma.Expression).Type):
                    return true;
                case InvocationExpressionSyntax inv:
                    if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol invSym ||
                        !IsNonThrowingPureIntrinsic(invSym))
                    {
                        return true;
                    }
                    break;
            }
        }
        return false;
    }

    public static bool HasConditionalAncestor(SyntaxNode node, SyntaxNode stopAt)
    {
        var cur = node.Parent;
        while (cur is not null && !ReferenceEquals(cur, stopAt))
        {
            if (cur is IfStatementSyntax or ConditionalExpressionSyntax or ConditionalAccessExpressionSyntax or
                SwitchExpressionSyntax or SwitchStatementSyntax or ForStatementSyntax or
                ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax or
                CatchClauseSyntax or FinallyClauseSyntax)
            {
                return true;
            }
            if (cur is BinaryExpressionSyntax bin &&
                (bin.Kind() is SyntaxKind.LogicalAndExpression or SyntaxKind.LogicalOrExpression ||
                 bin.IsKind(SyntaxKind.CoalesceExpression)))
            {
                return true;
            }
            cur = cur.Parent;
        }
        return false;
    }

    public static bool IsInsideConditionalBranch(StatementSyntax stmt, BlockSyntax? body)
    {
        if (body is null)
            return false;
        var cur = stmt.Parent;
        while (cur is not null && !ReferenceEquals(cur, body))
        {
            if (cur is IfStatementSyntax or SwitchStatementSyntax or WhileStatementSyntax or
                CatchClauseSyntax or FinallyClauseSyntax)
            {
                return true;
            }
            cur = cur.Parent;
        }
        return false;
    }

    private static void PredictEmissionFlags(MarkedMethodPlan method, CudaLoopAnalysisResult result, MarkedContext context)
    {
        if (result.NeedsCooperativeKernel || (method.UsesMemoryArena && method.HasParallelLoops))
        {
            method.NeedsCooperativeKernel = true;
            method.UsesWait = true;
        }

        foreach (var (syntax, loopInfo) in method.LoopsBySyntax)
        {
            if (syntax is not ForStatementSyntax forStmt)
                continue;
            if (!loopInfo.Nesting.IsInsideParallelOuterLoop &&
                forStmt.Statement.DescendantNodes().OfType<ReturnStatementSyntax>().Any())
            {
                method.ForceSingleThread = true;
            }
            PredictSingleLoopFlags(forStmt, loopInfo, method, context);
        }
    }

    private static void PredictSingleLoopFlags(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, MarkedMethodPlan method, MarkedContext context)
    {
        if (CudaMarkedMethodEmitter.CanLowerLoopPattern(forStmt, loopInfo, method, out var patternSpec))
        {
            CudaMarkedMethodEmitter.ApplyPatternFlags(patternSpec, method, context);
            return;
        }
        if (!IsParallelMode(loopInfo.ExecutionMode))
        {
            if (method.HasParallelLoops && !loopInfo.Nesting.IsInsideParallelOuterLoop && !loopInfo.Nesting.RequiresCooperativeWait)
            {
                method.NeedsCooperativeKernel = true;
                method.UsesWait = true;
            }
            return;
        }
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.SequentialRequired ||
            !IsCanonicalSimpleFor(forStmt, loopInfo, method.Model))
        {
            method.NeedsCooperativeKernel = true;
            method.UsesWait = true;
            return;
        }
        var inCond = IsInsideConditionalBranch(forStmt, method.Syntax.Body);
        if (loopInfo.Nesting.CollapsibleChain.Length >= 2 &&
            TryGetCollapsibleInnerFor(forStmt, out var innerFor) &&
            method.LoopsBySyntax.TryGetValue(innerFor, out var innerInfo) &&
            IsCanonicalSimpleFor(innerFor, innerInfo, method.Model))
        {
            PredictCollapsedFlags(innerFor.Statement, loopInfo, innerInfo, inCond, method, context);
            return;
        }
        PredictNonCollapsedFlags(forStmt, loopInfo, inCond, method, context);
    }

    private static void PredictCollapsedFlags(
        StatementSyntax body,
        CudaLoopInfo outerInfo,
        CudaLoopInfo innerInfo,
        bool inCond,
        MarkedMethodPlan method,
        MarkedContext context)
    {
        var isTwoRound = outerInfo.ExceptionRound is CudaExceptionRoundKind.TwoRoundDataDependent or CudaExceptionRoundKind.LimitComputable ||
                         innerInfo.ExceptionRound is CudaExceptionRoundKind.TwoRoundDataDependent or CudaExceptionRoundKind.LimitComputable;
        var isOneRound = !isTwoRound &&
                         (outerInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites ||
                          innerInfo.ExceptionRound == CudaExceptionRoundKind.OneRoundNonEscapingWrites);
        if (!isTwoRound && !isOneRound)
            return;
        method.UsesError = true;
        method.NeedsCooperativeKernel = true;
        method.UsesWait = true;
        if (!inCond && !(isTwoRound && BodyRequiresThreadZeroFallback(body, method, context)))
            method.UsesMinError = true;
    }

    private static void PredictNonCollapsedFlags(
        ForStatementSyntax forStmt,
        CudaLoopInfo loopInfo,
        bool inCond,
        MarkedMethodPlan method,
        MarkedContext context)
    {
        var needsFallback = inCond || BodyRequiresThreadZeroFallback(forStmt.Statement, method, context);
        if (loopInfo.ExceptionRound is CudaExceptionRoundKind.OneRoundNonEscapingWrites or CudaExceptionRoundKind.TwoRoundDataDependent)
        {
            method.UsesError = true;
            method.NeedsCooperativeKernel = true;
            method.UsesWait = true;
            if (!needsFallback)
                method.UsesMinError = true;
            return;
        }
        if (loopInfo.ExceptionRound == CudaExceptionRoundKind.LimitComputable)
        {
            method.UsesError = true;
            if (inCond || !CanPredictLimitClamp(forStmt, loopInfo, method, context))
            {
                method.NeedsCooperativeKernel = true;
                method.UsesWait = true;
                if (!needsFallback)
                    method.UsesMinError = true;
            }
        }
    }

    private static bool CanPredictLimitClamp(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, MarkedMethodPlan method, MarkedContext context)
    {
        if (loopInfo.Induction.StepConstant != 1)
            return false;
        if (BodyMayThrowOutsideUnitArrayBounds(forStmt.Statement, method.Model))
            return false;
        if (forStmt.Declaration is not { Variables.Count: 1 } decl)
            return false;
        var loopSym = method.Model.GetDeclaredSymbol(decl.Variables[0]) as ILocalSymbol;
        var found = false;
        foreach (var access in forStmt.Statement.DescendantNodes().OfType<ElementAccessExpressionSyntax>())
        {
            if (HasConditionalAncestor(access, forStmt.Statement) || access.ArgumentList.Arguments.Count != 1)
                return false;
            var baseExpr = access.Expression;
            while (baseExpr is ParenthesizedExpressionSyntax bp)
                baseExpr = bp.Expression;
            if (baseExpr is not IdentifierNameSyntax id || method.Model.GetTypeInfo(id).Type is not IArrayTypeSymbol { Rank: 1 })
                return false;
            var idxExpr = access.ArgumentList.Arguments[0].Expression;
            while (idxExpr is ParenthesizedExpressionSyntax ip)
                idxExpr = ip.Expression;
            if (idxExpr is not IdentifierNameSyntax idxId ||
                loopSym is null ||
                !SymbolEqualityComparer.Default.Equals(method.Model.GetSymbolInfo(idxId).Symbol, loopSym) ||
                !CanResolveArrayLength(id, method, context))
            {
                return false;
            }
            found = true;
        }
        return found;
    }

    private static bool CanResolveArrayLength(IdentifierNameSyntax id, MarkedMethodPlan method, MarkedContext context)
    {
        var sym = method.Model.GetSymbolInfo(id).Symbol;
        if (sym is IParameterSymbol paramSym)
        {
            foreach (var p in method.Parameters)
            {
                if (SymbolEqualityComparer.Default.Equals(p.Symbol, paramSym) &&
                    p.Kind is MarkedParamKind.ReadOnlySequence or MarkedParamKind.WritableSequence)
                {
                    return true;
                }
            }
            return false;
        }
        if (sym is IFieldSymbol { IsStatic: true } field)
            return context.Statics.TryGetValue(field, out var staticEntry) && staticEntry.IsArray;
        return sym is ILocalSymbol local &&
            local.DeclaringSyntaxReferences.Length > 0 &&
            local.DeclaringSyntaxReferences[0].GetSyntax() is VariableDeclaratorSyntax
            {
                Initializer.Value: ArrayCreationExpressionSyntax { Type.RankSpecifiers.Count: 1 } ac
            } &&
            ac.Type.RankSpecifiers[0].Sizes.Count == 1;
    }

    private static bool BoundMayEmitPre(ExpressionSyntax expr, SemanticModel model)
    {
        foreach (var node in expr.DescendantNodesAndSelf())
        {
            if (node is InvocationExpressionSyntax or AssignmentExpressionSyntax or ConditionalExpressionSyntax)
                return true;
            if (node is BinaryExpressionSyntax bin &&
                bin.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression &&
                CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(bin).Type))
            {
                return true;
            }
            if (node is MemberAccessExpressionSyntax ma &&
                string.Equals(ma.Name.Identifier.ValueText, "Value", StringComparison.Ordinal) &&
                CudaMarkedMethodTranspiler.IsNullableType(model.GetTypeInfo(ma.Expression).Type))
            {
                return true;
            }
        }
        return false;
    }

    private static bool IsNonArenaObjectCreation(ObjectCreationExpressionSyntax obj, SemanticModel model)
    {
        if (obj.Parent is ThrowStatementSyntax or ThrowExpressionSyntax)
            return true;
        var type = model.GetTypeInfo(obj).Type;
        if (type is null)
            return false;
        if (CudaMarkedMethodTranspiler.IsNullableType(type))
            return true;
        return type is INamedTypeSymbol { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } &&
               !(type.ContainingNamespace?.ToDisplayString().StartsWith("System", StringComparison.Ordinal) ?? false);
    }

    private static bool HasUnenclosedBreakOrContinue(StatementSyntax body)
    {
        foreach (var node in body.DescendantNodes())
        {
            if (node is ContinueStatementSyntax cont && !IsEnclosedByLoop(cont, body))
                return true;
            if (node is BreakStatementSyntax brk && !IsEnclosedByLoopOrSwitch(brk, body))
                return true;
        }
        return false;
    }

    private static bool IsEnclosedByLoop(SyntaxNode node, SyntaxNode stopAt)
    {
        var cur = node.Parent;
        while (cur is not null && !ReferenceEquals(cur, stopAt))
        {
            if (cur is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax)
                return true;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool IsEnclosedByLoopOrSwitch(SyntaxNode node, SyntaxNode stopAt)
    {
        var cur = node.Parent;
        while (cur is not null && !ReferenceEquals(cur, stopAt))
        {
            if (cur is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax or SwitchStatementSyntax)
                return true;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool IsEffectfulOrArenaInvocation(InvocationExpressionSyntax inv, MarkedMethodPlan method, MarkedContext context)
    {
        if (method.Model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym)
            return false;
        if (string.Equals(sym.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal))
            return true;
        if (context.Methods.TryGetValue(sym, out var callee) &&
            (callee.WritesAnyStatic || callee.WrittenParamIndices.Count > 0 || callee.UsesMemoryArena || callee.UsesError))
        {
            return true;
        }
        return CudaMarkedMethodTranspiler.IsListType(sym.ContainingType) &&
               string.Equals(sym.Name, "Add", StringComparison.Ordinal) &&
               inv.Expression is MemberAccessExpressionSyntax ma &&
               method.Model.GetSymbolInfo(ma.Expression).Symbol is ILocalSymbol;
    }

    private static bool IsNonThrowingPureIntrinsic(IMethodSymbol method)
    {
        if (MarkedContext.IsExactMathMethod(method) || MarkedContext.IsExactMinMaxMethod(method))
            return true;
        return method.ContainingType?.SpecialType is SpecialType.System_Double or SpecialType.System_Single &&
               method.Name is "IsNaN" or "IsInfinity" or "IsFinite" or "IsPositiveInfinity" or
                   "IsNegativeInfinity" or "IsNegative" or "IsNormal" or "IsSubnormal";
    }

    private static bool HasHeapMutationInAnyLoop(MarkedMethodPlan method, MarkedContext context)
    {
        foreach (var syntax in method.LoopsBySyntax.Keys)
        {
            var loopBody = syntax switch
            {
                ForStatementSyntax f => f.Statement,
                ForEachStatementSyntax fe => fe.Statement,
                WhileStatementSyntax w => w.Statement,
                DoStatementSyntax d => d.Statement,
                _ => null
            };
            if (loopBody is not null && BodyMutatesHeapOrList(loopBody, method.Model, context))
                return true;
        }
        return false;
    }

    private static bool BodyMutatesHeapOrList(StatementSyntax body, SemanticModel model, MarkedContext context)
    {
        foreach (var node in body.DescendantNodes())
        {
            if (node is AssignmentExpressionSyntax assign && assign.Left is MemberAccessExpressionSyntax ma &&
                MarkedObjectLayout.IsHeapClass(model.GetTypeInfo(ma.Expression).Type, context))
            {
                return true;
            }
            if (node is InvocationExpressionSyntax inv &&
                model.GetSymbolInfo(inv).Symbol is IMethodSymbol sym &&
                (MarkedObjectLayout.IsHeapClass(sym.ContainingType, context) ||
                 (CudaMarkedMethodTranspiler.IsListType(sym.ContainingType) && sym.Name is "Add" or "Clear")))
            {
                return true;
            }
        }
        return false;
    }

    private static bool PropagateFlag(bool source, bool target, Action<bool> setTarget)
    {
        if (!source || target)
            return false;
        setTarget(true);
        return true;
    }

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
            if (stmt is not (ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax))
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
        var primary = FindPrimaryReason(loop.Reasons, loop.Verdict);
        var symbolName = primary is { SymbolNames.Length: > 0 } ? primary.SymbolNames[0] : primary?.Message ?? varName;
        var reasonText = primary?.Message ?? "the loop steps cannot be proven independent";
        var depLine = primary?.SourceLine > 0 ? primary.SourceLine : loop.SourceLine;

        switch (loop.DiagnosticKind)
        {
            case CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven:
                if (!IsWarningSuppressedAt(location, "CS2CUDA052"))
                    context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.LoopNotProvenIndependent, location, varName, reasonText));
                break;

            case CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency:
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.LoopCarriedDependency, location, varName, symbolName, depLine));
                break;

            case CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict:
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.LoopOrderAnyConflict, location, symbolName, depLine, varName));
                break;

            case CudaLoopDiagnosticKind.Cs2Cuda062FloatingPointSumOrder:
                if (!IsWarningSuppressedAt(location, "CS2CUDA062"))
                    context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.ExactOrderSumLoop, location, varName, FindSumTarget(loop.KnownPatterns, symbolName)));
                break;

            case CudaLoopDiagnosticKind.DuplicateLoopVariableConflict:
                context.Diagnostics.Add(Diagnostic.Create(CudaDiagnostics.UnsupportedSyntax, location, $"multiple loops use variable '{varName}'"));
                break;
        }
    }

    private static CudaLoopDependencyReason? FindPrimaryReason(ImmutableArray<CudaLoopDependencyReason> reasons, CudaLoopVerdict verdict)
    {
        foreach (var reason in reasons)
        {
            if (reason.VerdictContribution == verdict)
                return reason;
        }
        return reasons.Length > 0 ? reasons[0] : null;
    }

    private static string FindSumTarget(ImmutableArray<CudaKnownPatternMatch> patterns, string fallback)
    {
        foreach (var pattern in patterns)
        {
            if (pattern.ShouldEmitCs2Cuda062 && pattern.TargetName is not null)
                return pattern.TargetName;
        }
        return fallback;
    }

    private static bool IsWarningSuppressedAt(Location location, string diagnosticId)
    {
        var tree = location.SourceTree;
        if (tree is null)
            return false;
        var targetPos = location.SourceSpan.Start;
        var suppressed = false;
        foreach (var trivia in tree.GetRoot().DescendantTrivia(descendIntoTrivia: true))
        {
            if (trivia.SpanStart > targetPos)
                break;
            if (!trivia.IsKind(SyntaxKind.PragmaWarningDirectiveTrivia) ||
                trivia.GetStructure() is not PragmaWarningDirectiveTriviaSyntax { IsActive: true } pragma)
            {
                continue;
            }
            if (MatchesPragmaId(pragma, diagnosticId))
                suppressed = pragma.DisableOrRestoreKeyword.IsKind(SyntaxKind.DisableKeyword);
        }
        return suppressed;
    }

    private static bool MatchesPragmaId(PragmaWarningDirectiveTriviaSyntax pragma, string diagnosticId)
    {
        if (pragma.ErrorCodes.Count == 0)
            return true;
        foreach (var code in pragma.ErrorCodes)
        {
            if (string.Equals(code.ToString().Trim(), diagnosticId, StringComparison.OrdinalIgnoreCase))
                return true;
        }
        return false;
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
