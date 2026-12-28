using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal sealed partial class CudaMarkedMethodEmitter
{
    internal enum MarkedLoopPatternKind
    {
        None = 0,
        FloatSumExact = 1,
        FloatSumFreeOrder = 2,
        FloatDotProductExact = 3,
        FloatDotProductFreeOrder = 4,
        FloatPrefixSum = 5,
        IntCountOrUncheckedSum = 6,
        IntCheckedSum = 7,
        IntPrefixSumUnchecked = 8,
        IntPrefixSumChecked = 9,
        MinMaxReduction = 10,
        LoopFission = 11
    }

    internal sealed record MarkedLoopPatternSpec(
        MarkedLoopPatternKind Kind,
        ILocalSymbol? Accumulator,
        SpecialType ElementType,
        bool IsSubtract,
        bool IsChecked,
        bool IsMin,
        bool IsInclusive,
        bool UsesMathMinMax,
        ExpressionSyntax? Condition,
        ExpressionSyntax? ValueExpr,
        ExpressionSyntax? DotLeft,
        ExpressionSyntax? DotRight,
        ElementAccessExpressionSyntax? PrefixOutput,
        StatementSyntax? FissionArrayStmt,
        StatementSyntax? FissionScalarStmt);

    internal static bool CanLowerLoopPattern(
        ForStatementSyntax forStmt,
        CudaLoopInfo loopInfo,
        MarkedMethodPlan method,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (loopInfo.ChildLoops.Length > 0 ||
            loopInfo.Nesting.IsInsideParallelOuterLoop ||
            loopInfo.HasBreak || loopInfo.HasContinue || loopInfo.HasReturn ||
            loopInfo.HasGoto || loopInfo.HasThrow ||
            !CudaMarkedLoopAdapter.IsCanonicalSimpleFor(forStmt, loopInfo, method.Model) ||
            loopInfo.Induction.StepConstant != 1)
        {
            return false;
        }
        if (HasNestedLoopOrTry(forStmt.Statement))
            return false;
        if (HasDisqualifiedPattern(loopInfo))
            return false;
        if (TryMatchPrefixSum(forStmt.Statement, loopInfo, method.Model, out spec))
            return true;
        if (TryMatchMinMax(forStmt.Statement, method.Model, out spec))
            return true;
        if (TryMatchAccumulation(forStmt.Statement, loopInfo, method.Model, out spec))
            return true;
        return TryMatchFission(forStmt.Statement, loopInfo, method.Model, out spec);
    }

    internal static bool IsAllowedCheckedSumExpression(CheckedExpressionSyntax expr, SemanticModel model)
    {
        var inner = UnwrapParens(expr.Expression);
        if (inner is not BinaryExpressionSyntax bin ||
            bin.Kind() is not (SyntaxKind.AddExpression or SyntaxKind.SubtractExpression))
        {
            return false;
        }
        var type = model.GetTypeInfo(bin).Type?.SpecialType ?? SpecialType.None;
        if (type is not (SpecialType.System_Int32 or SpecialType.System_Int64))
            return false;
        var parent = expr.Parent;
        while (parent is ParenthesizedExpressionSyntax)
            parent = parent.Parent;
        if (parent is not AssignmentExpressionSyntax assign ||
            !assign.IsKind(SyntaxKind.SimpleAssignmentExpression) ||
            model.GetSymbolInfo(assign.Left).Symbol is not ILocalSymbol acc)
        {
            return false;
        }
        var lSym = model.GetSymbolInfo(UnwrapParens(bin.Left)).Symbol;
        var rSym = model.GetSymbolInfo(UnwrapParens(bin.Right)).Symbol;
        var matchesAcc = SymbolEqualityComparer.Default.Equals(lSym, acc) ||
                         (bin.IsKind(SyntaxKind.AddExpression) && SymbolEqualityComparer.Default.Equals(rSym, acc));
        return matchesAcc && TryFindValidCheckedFor(assign, model, out _);
    }

    internal static bool IsAllowedCheckedSumStatement(CheckedStatementSyntax stmt, SemanticModel model)
    {
        if (!stmt.IsKind(SyntaxKind.CheckedStatement))
            return false;
        var statements = stmt.Block.Statements;
        if (statements.Count == 1 && statements[0] is ForStatementSyntax forStmt)
            return IsCheckedLoopCandidate(forStmt, model);
        if (statements.Count == 1 && IsCheckedAccumulationStatement(statements[0], model))
            return TryFindValidCheckedFor(statements[0], model, out _);
        return false;
    }

    private static bool TryFindValidCheckedFor(SyntaxNode node, SemanticModel model, out ForStatementSyntax forStmt)
    {
        forStmt = null!;
        var cur = node.Parent;
        while (cur is not null)
        {
            if (cur is ForStatementSyntax candidate)
            {
                forStmt = candidate;
                return IsCheckedLoopCandidate(candidate, model);
            }
            if (cur is MethodDeclarationSyntax or LocalFunctionStatementSyntax)
                return false;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool IsCheckedLoopCandidate(ForStatementSyntax forStmt, SemanticModel model)
    {
        if (forStmt.Declaration is not { Variables.Count: 1 } ||
            forStmt.Condition is not BinaryExpressionSyntax condBin ||
            !condBin.IsKind(SyntaxKind.LessThanExpression) ||
            !IsUnitIncrementFor(forStmt) ||
            HasDisallowedOuterControlForChecked(forStmt) ||
            HasDisallowedInnerSyntaxForChecked(forStmt.Statement))
        {
            return false;
        }
        if (IsInsideCheckedContext(forStmt) &&
            (!IsOverflowFreeCheckedExpr(condBin.Left, model) ||
             !IsOverflowFreeCheckedExpr(condBin.Right, model) ||
             (forStmt.Declaration.Variables[0].Initializer?.Value is { } initExpr &&
              !IsOverflowFreeCheckedExpr(initExpr, model))))
        {
            return false;
        }
        if (!TryExtractStatements(forStmt.Statement, out var stmts))
            return false;
        if (stmts.Count == 1)
            return IsCheckedAccumWithPureRhs(stmts[0], model, forStmt, out _, out _, out _);
        if (stmts.Count == 2 &&
            IsCheckedAccumWithPureRhs(stmts[0], model, forStmt, out var acc, out var rhs, out var hasCond) &&
            !hasCond &&
            stmts[1] is ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax outAssign } &&
            outAssign.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
            outAssign.Left is ElementAccessExpressionSyntax outAccess &&
            SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(UnwrapParens(outAssign.Right)).Symbol, acc) &&
            IsPureElementAccess(outAccess, model) &&
            IsSingleLoopIndexAccess(outAccess, model.GetDeclaredSymbol(forStmt.Declaration.Variables[0]), model) &&
            !ReferencesLocal(outAccess, acc, model) &&
            HasNoConflictingPrefixRead(rhs, outAccess, model.GetDeclaredSymbol(forStmt.Declaration.Variables[0]), model))
        {
            return true;
        }
        return false;
    }

    private static bool IsUnitIncrementFor(ForStatementSyntax forStmt)
    {
        if (forStmt.Incrementors.Count != 1)
            return false;
        var inc = forStmt.Incrementors[0];
        if (inc is PostfixUnaryExpressionSyntax post && post.IsKind(SyntaxKind.PostIncrementExpression))
            return true;
        if (inc is PrefixUnaryExpressionSyntax pre && pre.IsKind(SyntaxKind.PreIncrementExpression))
            return true;
        if (inc is AssignmentExpressionSyntax assign && assign.IsKind(SyntaxKind.AddAssignmentExpression) &&
            assign.Right is LiteralExpressionSyntax lit && string.Equals(lit.Token.ValueText, "1", StringComparison.Ordinal))
        {
            return true;
        }
        return false;
    }

    private static bool HasDisallowedOuterControlForChecked(ForStatementSyntax forStmt)
    {
        var cur = forStmt.Parent;
        while (cur is not null)
        {
            if (cur is IfStatementSyntax or TryStatementSyntax or SwitchStatementSyntax or
                ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax)
            {
                return true;
            }
            if (cur is MethodDeclarationSyntax or LocalFunctionStatementSyntax)
                return false;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool HasDisallowedInnerSyntaxForChecked(StatementSyntax body) =>
        body.DescendantNodesAndSelf().Any(static n =>
            n is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or
                DoStatementSyntax or TryStatementSyntax or SwitchStatementSyntax or
                BreakStatementSyntax or ContinueStatementSyntax or ReturnStatementSyntax or
                GotoStatementSyntax or ThrowStatementSyntax);

    private static bool IsCheckedAccumWithPureRhs(StatementSyntax stmt, SemanticModel model, ForStatementSyntax forStmt, out ILocalSymbol acc, out ExpressionSyntax rhsOut, out bool hasCond)
    {
        acc = null!;
        rhsOut = null!;
        hasCond = false;
        if (!TryParseAccumStmt(stmt, model, out acc, out var isIncDec, out var rhs, out _, out var isChecked, out var cond) ||
            !isChecked || isIncDec ||
            acc.Type.SpecialType is not (SpecialType.System_Int32 or SpecialType.System_Int64))
        {
            return false;
        }
        hasCond = cond is not null;
        if (cond is not null && !IsPureReductionExpression(cond, model))
            return false;
        if (rhs is null || !IsPureReductionExpression(rhs, model) || ReferencesLocal(rhs, acc, model))
            return false;
        if (IsInsideCheckedContext(rhs) && !IsOverflowFreeCheckedExpr(rhs, model))
            return false;
        if (cond is not null && IsInsideCheckedContext(cond) && !IsOverflowFreeCheckedExpr(cond, model))
            return false;
        var decl = acc.DeclaringSyntaxReferences.Length > 0 ? acc.DeclaringSyntaxReferences[0].GetSyntax() : null;
        if (decl is not null && forStmt.Span.Contains(decl.Span))
            return false;
        rhsOut = rhs;
        return true;
    }

    private static bool IsInsideCheckedContext(SyntaxNode node)
    {
        var cur = node.Parent;
        while (cur is not null)
        {
            if (cur is CheckedExpressionSyntax ce)
                return ce.IsKind(SyntaxKind.CheckedExpression);
            if (cur is CheckedStatementSyntax cs)
                return cs.IsKind(SyntaxKind.CheckedStatement);
            if (cur is MethodDeclarationSyntax or LocalFunctionStatementSyntax)
                return false;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool IsOverflowFreeCheckedExpr(ExpressionSyntax expr, SemanticModel model)
    {
        foreach (var node in expr.DescendantNodesAndSelf())
        {
            if (IsInsideUncheckedWithin(node, expr))
                continue;
            switch (node)
            {
                case BinaryExpressionSyntax bin
                    when bin.Kind() is SyntaxKind.AddExpression or SyntaxKind.SubtractExpression or
                             SyntaxKind.MultiplyExpression or SyntaxKind.DivideExpression &&
                         CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(bin).Type):
                    return false;
                case PrefixUnaryExpressionSyntax pre
                    when pre.IsKind(SyntaxKind.UnaryMinusExpression) &&
                         CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(pre).Type):
                    return false;
                case CastExpressionSyntax cast
                    when model.GetTypeInfo(cast).Type is { } castType &&
                         CudaMarkedMethodTranspiler.IsIntegralType(castType) &&
                         !model.ClassifyConversion(cast.Expression, castType).IsImplicit:
                    return false;
            }
        }
        return true;
    }

    private static bool IsInsideUncheckedWithin(SyntaxNode node, SyntaxNode boundary)
    {
        var cur = node.Parent;
        while (cur is not null && boundary.Span.Contains(cur.Span))
        {
            if (cur is CheckedExpressionSyntax u && u.IsKind(SyntaxKind.UncheckedExpression))
                return true;
            cur = cur.Parent;
        }
        return false;
    }

    internal static void ApplyPatternFlags(MarkedLoopPatternSpec spec, MarkedMethodPlan method, MarkedContext context)
    {
        method.HasParallelLoops = true;
        method.NeedsCooperativeKernel = true;
        method.UsesWait = true;
        method.UsesMemoryArena = true;
        method.UsesError = true;
        context.UsesMemoryArena = true;
        context.UsesScratchAllocHelper = true;
        switch (spec.Kind)
        {
            case MarkedLoopPatternKind.FloatSumExact:
            case MarkedLoopPatternKind.FloatDotProductExact:
            case MarkedLoopPatternKind.FloatPrefixSum:
                if (spec.ElementType == SpecialType.System_Double)
                    context.UsesExactDoubleSum = true;
                else
                    context.UsesExactFloatSum = true;
                break;
            case MarkedLoopPatternKind.IntCheckedSum:
            case MarkedLoopPatternKind.IntPrefixSumChecked:
                context.UsesIntHelpers = true;
                if (spec.ElementType == SpecialType.System_Int32)
                {
                    context.UsesCheckedInt32Sum = true;
                }
                else
                {
                    context.UsesInt128Helper = true;
                    context.UsesCheckedInt64Sum = true;
                }
                break;
            case MarkedLoopPatternKind.MinMaxReduction:
                if (spec.UsesMathMinMax)
                    context.UsesFloatMinMaxHelpers = true;
                break;
            case MarkedLoopPatternKind.IntCountOrUncheckedSum:
            case MarkedLoopPatternKind.IntPrefixSumUnchecked:
                context.UsesIntHelpers = true;
                break;
        }
    }

    internal static bool TryMatchConditionalWriteRewrite(
        AssignmentExpressionSyntax assign,
        SemanticModel model,
        out ExpressionSyntax condition,
        out ExpressionSyntax assignedValue,
        out bool negateCondition)
    {
        condition = null!;
        assignedValue = null!;
        negateCondition = false;
        if (!assign.IsKind(SyntaxKind.SimpleAssignmentExpression) ||
            assign.Left is not ElementAccessExpressionSyntax targetAccess ||
            UnwrapParens(assign.Right) is not ConditionalExpressionSyntax ternary)
        {
            return false;
        }
        if (!IsPureElementAccess(targetAccess, model) || !IsPureReductionExpression(ternary.Condition, model))
            return false;
        var whenTrue = UnwrapParens(ternary.WhenTrue);
        var whenFalse = UnwrapParens(ternary.WhenFalse);
        if (AreEquivalentElementAccesses(targetAccess, whenFalse, model) && IsPureReductionExpression(whenTrue, model))
        {
            condition = ternary.Condition;
            assignedValue = whenTrue;
            negateCondition = false;
            return true;
        }
        if (AreEquivalentElementAccesses(targetAccess, whenTrue, model) && IsPureReductionExpression(whenFalse, model))
        {
            condition = ternary.Condition;
            assignedValue = whenFalse;
            negateCondition = true;
            return true;
        }
        return false;
    }

    private static bool HasDisqualifiedPattern(CudaLoopInfo loopInfo) =>
        loopInfo.KnownPatterns.Any(static p => p.Kind is
            CudaKnownPatternKind.FloatingPointProduct or
            CudaKnownPatternKind.Histogram or
            CudaKnownPatternKind.FilterToList or
            CudaKnownPatternKind.FirstMatchSearch or
            CudaKnownPatternKind.EarlyExitBreakWithWrites);

    private static bool HasNestedLoopOrTry(StatementSyntax body) =>
        body.DescendantNodesAndSelf().Any(static n =>
            n is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or
                DoStatementSyntax or TryStatementSyntax or SwitchStatementSyntax);

    private static bool IsCheckedAccumulationStatement(StatementSyntax stmt, SemanticModel model)
    {
        if (stmt is IfStatementSyntax { Else: null } ifStmt)
            stmt = UnwrapSingleBlock(ifStmt.Statement);
        if (stmt is not ExpressionStatementSyntax exprStmt ||
            exprStmt.Expression is not AssignmentExpressionSyntax assign ||
            model.GetSymbolInfo(assign.Left).Symbol is not ILocalSymbol acc)
        {
            return false;
        }
        var type = acc.Type.SpecialType;
        if (type is not (SpecialType.System_Int32 or SpecialType.System_Int64))
            return false;
        if (assign.Kind() is SyntaxKind.AddAssignmentExpression or SyntaxKind.SubtractAssignmentExpression)
            return true;
        if (assign.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
            UnwrapParens(assign.Right) is BinaryExpressionSyntax bin &&
            bin.Kind() is SyntaxKind.AddExpression or SyntaxKind.SubtractExpression)
        {
            var lSym = model.GetSymbolInfo(UnwrapParens(bin.Left)).Symbol;
            var rSym = model.GetSymbolInfo(UnwrapParens(bin.Right)).Symbol;
            return SymbolEqualityComparer.Default.Equals(lSym, acc) ||
                   (bin.IsKind(SyntaxKind.AddExpression) && SymbolEqualityComparer.Default.Equals(rSym, acc));
        }
        return false;
    }

    private static StatementSyntax UnwrapSingleBlock(StatementSyntax stmt) =>
        stmt is BlockSyntax { Statements.Count: 1 } block ? block.Statements[0] : stmt;

    private static bool TryExtractStatements(StatementSyntax body, out List<StatementSyntax> statements)
    {
        statements = body is BlockSyntax block ? [.. block.Statements] : [body];
        return statements.Count > 0;
    }

    private static bool TryMatchPrefixSum(
        StatementSyntax body,
        CudaLoopInfo loopInfo,
        SemanticModel model,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (!TryExtractStatements(body, out var stmts) || stmts.Count != 2)
            return false;
        if (!TryParseAccumStmt(stmts[0], model, out var acc, out _, out var rhs, out var isSub, out var isChecked, out var cond) ||
            cond is not null)
        {
            return false;
        }
        if (stmts[1] is not ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax outAssign } ||
            !outAssign.IsKind(SyntaxKind.SimpleAssignmentExpression) ||
            outAssign.Left is not ElementAccessExpressionSyntax outAccess ||
            !SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(UnwrapParens(outAssign.Right)).Symbol, acc) ||
            !IsPureElementAccess(outAccess, model) ||
            !IsSingleLoopIndexAccess(outAccess, loopInfo.Induction.VariableSymbol, model) ||
            rhs is null || !IsPureReductionExpression(rhs, model) || ReferencesLocal(rhs, acc, model) ||
            !HasNoConflictingPrefixRead(rhs, outAccess, loopInfo.Induction.VariableSymbol, model))
        {
            return false;
        }
        var elemType = acc.Type.SpecialType;
        if (elemType is SpecialType.System_Double or SpecialType.System_Single)
        {
            spec = new MarkedLoopPatternSpec(MarkedLoopPatternKind.FloatPrefixSum, acc, elemType, isSub, false, false, false, false, null, rhs, null, null, outAccess, null, null);
            return true;
        }
        if (elemType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            var kind = isChecked ? MarkedLoopPatternKind.IntPrefixSumChecked : MarkedLoopPatternKind.IntPrefixSumUnchecked;
            spec = new MarkedLoopPatternSpec(kind, acc, elemType, isSub, isChecked, false, false, false, null, rhs, null, null, outAccess, null, null);
            return true;
        }
        return false;
    }

    private static bool TryMatchAccumulation(
        StatementSyntax body,
        CudaLoopInfo loopInfo,
        SemanticModel model,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (!TryExtractStatements(body, out var stmts) || stmts.Count != 1)
            return false;
        if (!TryParseAccumStmt(stmts[0], model, out var acc, out var isIncDec, out var rhs, out var isSub, out var isChecked, out var cond))
            return false;
        if (cond is not null && !IsPureReductionExpression(cond, model))
            return false;
        var valExpr = isIncDec ? null : rhs;
        if (valExpr is not null && (!IsPureReductionExpression(valExpr, model) || ReferencesLocal(valExpr, acc, model)))
            return false;
        var elemType = acc.Type.SpecialType;
        if (elemType is SpecialType.System_Double or SpecialType.System_Single)
            return TryBuildFloatAccumSpec(acc, elemType, valExpr, isSub, cond, loopInfo, model, out spec);
        if (elemType is SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            var kind = isChecked ? MarkedLoopPatternKind.IntCheckedSum : MarkedLoopPatternKind.IntCountOrUncheckedSum;
            spec = new MarkedLoopPatternSpec(kind, acc, elemType, isSub, isChecked, false, false, false, cond, valExpr, null, null, null, null, null);
            return true;
        }
        return false;
    }

    private static bool TryBuildFloatAccumSpec(
        ILocalSymbol acc,
        SpecialType elemType,
        ExpressionSyntax? valExpr,
        bool isSub,
        ExpressionSyntax? cond,
        CudaLoopInfo loopInfo,
        SemanticModel model,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (valExpr is null)
            return false;
        var freeOrder = loopInfo.AllowsFreeOrderFloatingPointSum;
        if (cond is null && UnwrapParens(valExpr) is BinaryExpressionSyntax mul && mul.IsKind(SyntaxKind.MultiplyExpression) &&
            IsPureReductionExpression(mul.Left, model) && IsPureReductionExpression(mul.Right, model))
        {
            var dotKind = freeOrder ? MarkedLoopPatternKind.FloatDotProductFreeOrder : MarkedLoopPatternKind.FloatDotProductExact;
            spec = new MarkedLoopPatternSpec(dotKind, acc, elemType, isSub, false, false, false, false, null, valExpr, mul.Left, mul.Right, null, null, null);
            return true;
        }
        var sumKind = freeOrder ? MarkedLoopPatternKind.FloatSumFreeOrder : MarkedLoopPatternKind.FloatSumExact;
        spec = new MarkedLoopPatternSpec(sumKind, acc, elemType, isSub, false, false, false, false, cond, valExpr, null, null, null, null, null);
        return true;
    }

    private static bool TryMatchMinMax(StatementSyntax body, SemanticModel model, out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (!TryExtractStatements(body, out var stmts) || stmts.Count != 1)
            return false;
        if (stmts[0] is IfStatementSyntax { Else: null } ifStmt &&
            UnwrapSingleBlock(ifStmt.Statement) is ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax assign } &&
            assign.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
            model.GetSymbolInfo(assign.Left).Symbol is ILocalSymbol acc &&
            acc.Type.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_Single or SpecialType.System_Double &&
            UnwrapParens(ifStmt.Condition) is BinaryExpressionSyntax cmp &&
            IsPureReductionExpression(assign.Right, model) && !ReferencesLocal(assign.Right, acc, model))
        {
            return TryBuildBranchMinMaxSpec(acc, cmp, assign.Right, model, out spec);
        }
        if (stmts[0] is ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax callAssign } &&
            callAssign.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
            model.GetSymbolInfo(callAssign.Left).Symbol is ILocalSymbol callAcc &&
            callAcc.Type.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_Single or SpecialType.System_Double &&
            UnwrapParens(callAssign.Right) is InvocationExpressionSyntax inv &&
            model.GetSymbolInfo(inv).Symbol is IMethodSymbol invSym &&
            MarkedContext.IsExactMinMaxMethod(invSym))
        {
            var a0 = inv.ArgumentList.Arguments[0].Expression;
            var a1 = inv.ArgumentList.Arguments[1].Expression;
            var isMin = string.Equals(invSym.Name, "Min", StringComparison.Ordinal);
            if (SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(UnwrapParens(a0)).Symbol, callAcc) &&
                IsPureReductionExpression(a1, model) && !ReferencesLocal(a1, callAcc, model))
            {
                spec = new MarkedLoopPatternSpec(MarkedLoopPatternKind.MinMaxReduction, callAcc, callAcc.Type.SpecialType, false, false, isMin, false, true, null, a1, null, null, null, null, null);
                return true;
            }
            if (SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(UnwrapParens(a1)).Symbol, callAcc) &&
                IsPureReductionExpression(a0, model) && !ReferencesLocal(a0, callAcc, model))
            {
                spec = new MarkedLoopPatternSpec(MarkedLoopPatternKind.MinMaxReduction, callAcc, callAcc.Type.SpecialType, false, false, isMin, false, true, null, a0, null, null, null, null, null);
                return true;
            }
        }
        return false;
    }

    private static bool TryBuildBranchMinMaxSpec(
        ILocalSymbol acc,
        BinaryExpressionSyntax cmp,
        ExpressionSyntax rhsVal,
        SemanticModel model,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        var lSym = model.GetSymbolInfo(UnwrapParens(cmp.Left)).Symbol;
        var rSym = model.GetSymbolInfo(UnwrapParens(cmp.Right)).Symbol;
        bool valOnLeft;
        if (SymbolEqualityComparer.Default.Equals(rSym, acc) && AreEquivalentExpressions(cmp.Left, rhsVal, model))
            valOnLeft = true;
        else if (SymbolEqualityComparer.Default.Equals(lSym, acc) && AreEquivalentExpressions(cmp.Right, rhsVal, model))
            valOnLeft = false;
        else
            return false;

        var (valid, isMin, isInclusive) = (cmp.Kind(), valOnLeft) switch
        {
            (SyntaxKind.GreaterThanExpression, true) or (SyntaxKind.LessThanExpression, false) => (true, false, false),
            (SyntaxKind.GreaterThanOrEqualExpression, true) or (SyntaxKind.LessThanOrEqualExpression, false) => (true, false, true),
            (SyntaxKind.LessThanExpression, true) or (SyntaxKind.GreaterThanExpression, false) => (true, true, false),
            (SyntaxKind.LessThanOrEqualExpression, true) or (SyntaxKind.GreaterThanOrEqualExpression, false) => (true, true, true),
            _ => (false, false, false)
        };
        if (!valid)
            return false;
        spec = new MarkedLoopPatternSpec(MarkedLoopPatternKind.MinMaxReduction, acc, acc.Type.SpecialType, false, false, isMin, isInclusive, false, null, rhsVal, null, null, null, null, null);
        return true;
    }

    private static bool TryMatchFission(
        StatementSyntax body,
        CudaLoopInfo loopInfo,
        SemanticModel model,
        out MarkedLoopPatternSpec spec)
    {
        spec = null!;
        if (!loopInfo.Rewrites.Any(static r => r.Kind == CudaLoopRewriteKind.LoopFission))
            return false;
        if (!TryExtractStatements(body, out var stmts) || stmts.Count != 2)
            return false;
        if (stmts[0] is not ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax arrAssign } ||
            !arrAssign.IsKind(SyntaxKind.SimpleAssignmentExpression) ||
            arrAssign.Left is not ElementAccessExpressionSyntax arrAccess ||
            !IsPureElementAccess(arrAccess, model) ||
            !IsPureReductionExpression(arrAssign.Right, model))
        {
            return false;
        }
        if (!TryParseAccumStmt(stmts[1], model, out var acc, out _, out var rhs, out var isSub, out var isChecked, out var cond) ||
            isChecked || cond is not null || (rhs is not null && !IsPureReductionExpression(rhs, model)) ||
            ReferencesLocal(arrAssign.Right, acc, model) || ReferencesLocal(arrAccess, acc, model))
        {
            return false;
        }
        spec = new MarkedLoopPatternSpec(
            MarkedLoopPatternKind.LoopFission,
            acc,
            acc.Type.SpecialType,
            isSub,
            isChecked,
            false,
            false,
            false,
            null,
            rhs,
            null,
            null,
            arrAccess,
            stmts[0],
            stmts[1]);
        return true;
    }

    private static bool TryParseAccumStmt(
        StatementSyntax rawStmt,
        SemanticModel model,
        out ILocalSymbol acc,
        out bool isIncDec,
        out ExpressionSyntax? rhs,
        out bool isSub,
        out bool isChecked,
        out ExpressionSyntax? condition)
    {
        acc = null!;
        isIncDec = false;
        rhs = null;
        isSub = false;
        isChecked = IsInsideCheckedSyntax(rawStmt);
        condition = null;

        if (rawStmt is CheckedStatementSyntax cs && cs.IsKind(SyntaxKind.CheckedStatement))
        {
            isChecked = true;
            rawStmt = UnwrapSingleBlock(cs.Block);
        }
        if (rawStmt is IfStatementSyntax { Else: null } ifStmt)
        {
            condition = ifStmt.Condition;
            rawStmt = UnwrapSingleBlock(ifStmt.Statement);
            if (rawStmt is CheckedStatementSyntax innerCs && innerCs.IsKind(SyntaxKind.CheckedStatement))
            {
                isChecked = true;
                rawStmt = UnwrapSingleBlock(innerCs.Block);
            }
        }
        if (rawStmt is not ExpressionStatementSyntax exprStmt)
            return false;
        return TryParseAccumExpression(exprStmt.Expression, model, ref acc, ref isIncDec, ref rhs, ref isSub, ref isChecked);
    }

    private static bool TryParseAccumExpression(
        ExpressionSyntax expr,
        SemanticModel model,
        ref ILocalSymbol acc,
        ref bool isIncDec,
        ref ExpressionSyntax? rhs,
        ref bool isSub,
        ref bool isChecked)
    {
        if (TryParseIncDecExpression(expr, model, ref acc, ref isIncDec, ref isSub))
            return true;
        if (expr is not AssignmentExpressionSyntax assign ||
            model.GetSymbolInfo(assign.Left).Symbol is not ILocalSymbol local)
        {
            return false;
        }
        if (assign.Kind() is SyntaxKind.AddAssignmentExpression or SyntaxKind.SubtractAssignmentExpression)
        {
            acc = local;
            rhs = UnwrapCheckedExpr(assign.Right, ref isChecked);
            isSub = assign.IsKind(SyntaxKind.SubtractAssignmentExpression);
            return true;
        }
        if (!assign.IsKind(SyntaxKind.SimpleAssignmentExpression))
            return false;
        return TryParseSimpleAddSubAssignment(assign.Right, local, model, ref acc, ref rhs, ref isSub, ref isChecked);
    }

    private static bool TryParseIncDecExpression(
        ExpressionSyntax expr,
        SemanticModel model,
        ref ILocalSymbol acc,
        ref bool isIncDec,
        ref bool isSub)
    {
        if (expr is PostfixUnaryExpressionSyntax post && post.Kind() is SyntaxKind.PostIncrementExpression or SyntaxKind.PostDecrementExpression &&
            model.GetSymbolInfo(post.Operand).Symbol is ILocalSymbol postLocal)
        {
            acc = postLocal;
            isIncDec = true;
            isSub = post.IsKind(SyntaxKind.PostDecrementExpression);
            return true;
        }
        if (expr is PrefixUnaryExpressionSyntax pre && pre.Kind() is SyntaxKind.PreIncrementExpression or SyntaxKind.PreDecrementExpression &&
            model.GetSymbolInfo(pre.Operand).Symbol is ILocalSymbol preLocal)
        {
            acc = preLocal;
            isIncDec = true;
            isSub = pre.IsKind(SyntaxKind.PreDecrementExpression);
            return true;
        }
        return false;
    }

    private static bool TryParseSimpleAddSubAssignment(
        ExpressionSyntax right,
        ILocalSymbol local,
        SemanticModel model,
        ref ILocalSymbol acc,
        ref ExpressionSyntax? rhs,
        ref bool isSub,
        ref bool isChecked)
    {
        var val = UnwrapCheckedExpr(right, ref isChecked);
        if (val is not BinaryExpressionSyntax bin || bin.Kind() is not (SyntaxKind.AddExpression or SyntaxKind.SubtractExpression))
            return false;
        var lSym = model.GetSymbolInfo(UnwrapParens(bin.Left)).Symbol;
        var rSym = model.GetSymbolInfo(UnwrapParens(bin.Right)).Symbol;
        if (SymbolEqualityComparer.Default.Equals(lSym, local))
        {
            acc = local;
            rhs = bin.Right;
            isSub = bin.IsKind(SyntaxKind.SubtractExpression);
            return true;
        }
        if (bin.IsKind(SyntaxKind.AddExpression) && SymbolEqualityComparer.Default.Equals(rSym, local))
        {
            acc = local;
            rhs = bin.Left;
            isSub = false;
            return true;
        }
        return false;
    }

    private static ExpressionSyntax UnwrapCheckedExpr(ExpressionSyntax expr, ref bool isChecked)
    {
        var cur = UnwrapParens(expr);
        while (cur is CheckedExpressionSyntax ce)
        {
            if (ce.IsKind(SyntaxKind.CheckedExpression))
                isChecked = true;
            else if (ce.IsKind(SyntaxKind.UncheckedExpression))
                isChecked = false;
            cur = UnwrapParens(ce.Expression);
        }
        return cur;
    }

    private static bool IsInsideCheckedSyntax(SyntaxNode node)
    {
        var cur = node.Parent;
        while (cur is not null)
        {
            if (cur is CheckedStatementSyntax cs)
                return cs.IsKind(SyntaxKind.CheckedStatement);
            if (cur is MethodDeclarationSyntax or LocalFunctionStatementSyntax)
                return false;
            cur = cur.Parent;
        }
        return false;
    }

    private static bool IsPureElementAccess(ElementAccessExpressionSyntax access, SemanticModel model) =>
        access.ArgumentList.Arguments.Count == 1 &&
        model.GetTypeInfo(access.Expression).Type is IArrayTypeSymbol { Rank: 1 } &&
        IsPureReductionExpression(access.ArgumentList.Arguments[0].Expression, model);

    private static bool IsSingleLoopIndexAccess(ElementAccessExpressionSyntax access, ISymbol? loopVar, SemanticModel model)
    {
        if (loopVar is null || access.ArgumentList.Arguments.Count != 1)
            return false;
        var idxSym = model.GetSymbolInfo(UnwrapParens(access.ArgumentList.Arguments[0].Expression)).Symbol;
        return SymbolEqualityComparer.Default.Equals(idxSym, loopVar);
    }

    private static bool HasNoConflictingPrefixRead(
        ExpressionSyntax rhs,
        ElementAccessExpressionSyntax outAccess,
        ISymbol? loopVar,
        SemanticModel model)
    {
        var outBaseSym = model.GetSymbolInfo(UnwrapParens(outAccess.Expression)).Symbol;
        var outIsSimpleArray = outBaseSym is ILocalSymbol or IParameterSymbol or IFieldSymbol { IsStatic: true };
        if (!outIsSimpleArray || model.GetTypeInfo(outAccess.Expression).Type is not IArrayTypeSymbol { Rank: 1 } outArrType)
            return false;
        foreach (var ea in rhs.DescendantNodesAndSelf().OfType<ElementAccessExpressionSyntax>())
        {
            if (IsSingleLoopIndexAccess(ea, loopVar, model))
                continue;
            var readBaseSym = model.GetSymbolInfo(UnwrapParens(ea.Expression)).Symbol;
            if (SymbolEqualityComparer.Default.Equals(readBaseSym, outBaseSym))
                return false;
            var readType = model.GetTypeInfo(ea.Expression).Type;
            if (readType is IArrayTypeSymbol { Rank: 1 } readArrType &&
                SymbolEqualityComparer.Default.Equals(readArrType.ElementType, outArrType.ElementType))
            {
                return false;
            }
        }
        return true;
    }

    private static bool AreEquivalentElementAccesses(ElementAccessExpressionSyntax a, ExpressionSyntax bExpr, SemanticModel model) =>
        bExpr is ElementAccessExpressionSyntax b &&
        a.ArgumentList.Arguments.Count == b.ArgumentList.Arguments.Count &&
        AreEquivalentExpressions(a.Expression, b.Expression, model) &&
        AreEquivalentExpressions(a.ArgumentList.Arguments[0].Expression, b.ArgumentList.Arguments[0].Expression, model);

    private static bool AreEquivalentExpressions(ExpressionSyntax a, ExpressionSyntax b, SemanticModel model)
    {
        a = UnwrapParens(a);
        b = UnwrapParens(b);
        if (a is ElementAccessExpressionSyntax ea && b is ElementAccessExpressionSyntax eb)
            return AreEquivalentElementAccesses(ea, eb, model);
        if (a is MemberAccessExpressionSyntax ma && b is MemberAccessExpressionSyntax mb)
        {
            return AreEquivalentExpressions(ma.Expression, mb.Expression, model) &&
                   SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(ma).Symbol, model.GetSymbolInfo(mb).Symbol) &&
                   string.Equals(ma.Name.Identifier.ValueText, mb.Name.Identifier.ValueText, StringComparison.Ordinal);
        }
        if (a is LiteralExpressionSyntax la && b is LiteralExpressionSyntax lb)
            return la.Kind() == lb.Kind() && string.Equals(la.Token.ValueText, lb.Token.ValueText, StringComparison.Ordinal);
        if (a is BinaryExpressionSyntax ba && b is BinaryExpressionSyntax bb)
        {
            return ba.Kind() == bb.Kind() &&
                   AreEquivalentExpressions(ba.Left, bb.Left, model) &&
                   AreEquivalentExpressions(ba.Right, bb.Right, model);
        }
        var sa = model.GetSymbolInfo(a).Symbol;
        var sb = model.GetSymbolInfo(b).Symbol;
        if (sa is ILocalSymbol or IParameterSymbol or IFieldSymbol { IsStatic: true } &&
            sb is ILocalSymbol or IParameterSymbol or IFieldSymbol { IsStatic: true })
        {
            return SymbolEqualityComparer.Default.Equals(sa, sb);
        }
        return false;
    }

    private static bool ReferencesLocal(ExpressionSyntax expr, ILocalSymbol target, SemanticModel model) =>
        expr.DescendantNodesAndSelf().OfType<IdentifierNameSyntax>()
            .Any(id => SymbolEqualityComparer.Default.Equals(model.GetSymbolInfo(id).Symbol, target));

    private static bool IsPureReductionExpression(ExpressionSyntax expr, SemanticModel model)
    {
        foreach (var node in expr.DescendantNodesAndSelf())
        {
            switch (node)
            {
                case AssignmentExpressionSyntax:
                case PostfixUnaryExpressionSyntax:
                case PrefixUnaryExpressionSyntax p when p.Kind() is SyntaxKind.PreIncrementExpression or SyntaxKind.PreDecrementExpression:
                case ObjectCreationExpressionSyntax:
                case ArrayCreationExpressionSyntax:
                case ImplicitArrayCreationExpressionSyntax:
                case CollectionExpressionSyntax:
                case ThrowExpressionSyntax:
                    return false;
                case BinaryExpressionSyntax bin
                    when bin.Kind() is SyntaxKind.DivideExpression or SyntaxKind.ModuloExpression &&
                         CudaMarkedMethodTranspiler.IsIntegralType(model.GetTypeInfo(bin).Type):
                    return false;
                case ElementAccessExpressionSyntax ea
                    when ea.ArgumentList.Arguments.Count != 1 || model.GetTypeInfo(ea.Expression).Type is not IArrayTypeSymbol { Rank: 1 }:
                    return false;
                case InvocationExpressionSyntax inv:
                    if (model.GetSymbolInfo(inv).Symbol is not IMethodSymbol sym ||
                        (!MarkedContext.IsExactMathMethod(sym) && !MarkedContext.IsExactMinMaxMethod(sym)))
                    {
                        return false;
                    }
                    break;
                case MemberAccessExpressionSyntax ma
                    when string.Equals(ma.Name.Identifier.ValueText, "Value", StringComparison.Ordinal) &&
                         CudaMarkedMethodTranspiler.IsNullableType(model.GetTypeInfo(ma.Expression).Type):
                    return false;
            }
        }
        return true;
    }

    private bool TryEmitSequentialCheckedSum(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (!CanLowerLoopPattern(forStmt, loopInfo, state.Method, out var spec) ||
            spec.Kind is not (MarkedLoopPatternKind.IntCheckedSum or MarkedLoopPatternKind.IntPrefixSumChecked))
        {
            return false;
        }
        if (!TryExtractCanonicalBounds(forStmt, loopInfo, state, out var loopSym, out var varName, out var startExpr, out var endExpr, out _))
            return false;

        var is64 = spec.ElementType == SpecialType.System_Int64;
        var wideType = is64 ? "csharp2cuda_i128" : "long long";
        var accName = state.RegisterLocal(spec.Accumulator!);
        var emitVar = loopSym is not null ? state.RegisterLocal(loopSym) : varName;
        var idxVar = state.NextTemp("c2c_idx");
        var runVar = state.NextTemp("c2c_run");
        var ovCode = context.RegisterError("OverflowException", loopInfo.SourceLine, "Arithmetic operation resulted in an overflow.");
        state.Method.UsesError = true;
        context.UsesIntHelpers = true;
        if (is64)
            context.UsesInt128Helper = true;

        var initRun = is64 ? $"csharp2cuda_i128_from_i64({accName})" : $"(long long)({accName})";
        var stepOut = is64 ? $"csharp2cuda_i128_outside_i64({runVar})" : $"{runVar} < (-2147483647LL - 1LL) || {runVar} > 2147483647LL";
        var toTarget = is64 ? $"csharp2cuda_i128_to_i64({runVar})" : $"(int){runVar}";
        EmitSequentialCheckedSumLoop(spec, emitVar, startExpr, endExpr, idxVar, runVar, wideType, initRun, stepOut, toTarget, accName, is64, ovCode, state, indent);
        return true;
    }

    private void EmitSequentialCheckedSumLoop(
        MarkedLoopPatternSpec spec, string emitVar, string startExpr, string endExpr, string idxVar, string runVar,
        string wideType, string initRun, string stepOut, string toTarget, string accName, bool is64, int ovCode, EmitState state, string indent)
    {
        EmitPendingUnrollPragma(state, indent);
        state.Body.Append(indent).Append("for (long long ").Append(idxVar).Append(" = (long long)(").Append(startExpr).Append("); ").Append(idxVar).Append(" < (long long)(").Append(endExpr).Append("); ").Append(idxVar).Append("++)").Append(nl);
        state.Body.Append(indent).Append('{').Append(nl);
        state.Body.Append(indent).Append("    int ").Append(emitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var val = spec.ValueExpr is null ? "1" : LowerExpression(spec.ValueExpr, state, pre);
        var cond = spec.Condition is { } ce ? LowerExpression(ce, state, pre) : null;
        var outExpr = spec.PrefixOutput is { } po ? LowerExpression(po, state, pre) : null;
        EmitPre(pre, state, indent + "    ");
        var step = $"{wideType} {runVar} = {initRun}; {BuildWideCheckedUpdate(runVar, val, is64, spec.IsSubtract)} if ({stepOut}) {{ csharp2cuda_throw(error, {ovCode}, {idxVar}); {ErrorReturnStatement(state)} }} {accName} = {toTarget};";
        var body = outExpr is null ? step : $"{step} {outExpr} = {accName};";
        if (cond is not null)
            state.Body.Append(indent).Append("    if (").Append(cond).Append(") { ").Append(body).Append(" }").Append(nl);
        else
            state.Body.Append(indent).Append("    { ").Append(body).Append(" }").Append(nl);
        state.Body.Append(indent).Append('}').Append(nl);
    }

    private bool TryEmitLoopPatternOrRewrite(ForStatementSyntax forStmt, CudaLoopInfo loopInfo, EmitState state, string indent)
    {
        if (state.BranchDepth > 0 || state.ControlDepth > 0 || state.TryFrames.Count > 0 ||
            state.InsideThreadZeroFallback || state.InParallelBody || !state.Method.NeedsCooperativeKernel)
        {
            return false;
        }
        if (!CanLowerLoopPattern(forStmt, loopInfo, state.Method, out var spec))
            return false;
        if (!TryExtractCanonicalBounds(forStmt, loopInfo, state, out var loopSym, out var varName, out var startExpr, out var endExpr, out _))
            return false;

        var emitVar = loopSym is not null ? state.RegisterLocal(loopSym) : varName;
        var ctx = new PatternEmitCtx(spec, forStmt, loopInfo, loopSym, emitVar, startExpr, endExpr, state, indent);
        switch (spec.Kind)
        {
            case MarkedLoopPatternKind.FloatSumExact:
            case MarkedLoopPatternKind.FloatSumFreeOrder:
                EmitFloatSumPattern(ctx, isDotProduct: false);
                return true;
            case MarkedLoopPatternKind.FloatDotProductExact:
            case MarkedLoopPatternKind.FloatDotProductFreeOrder:
                EmitFloatSumPattern(ctx, isDotProduct: true);
                return true;
            case MarkedLoopPatternKind.FloatPrefixSum:
                EmitFloatPrefixSumPattern(ctx);
                return true;
            case MarkedLoopPatternKind.IntCountOrUncheckedSum:
                EmitIntUncheckedSumPattern(ctx);
                return true;
            case MarkedLoopPatternKind.IntCheckedSum:
                EmitIntCheckedSumPattern(ctx);
                return true;
            case MarkedLoopPatternKind.IntPrefixSumUnchecked:
                EmitIntPrefixSumUncheckedPattern(ctx);
                return true;
            case MarkedLoopPatternKind.IntPrefixSumChecked:
                EmitIntPrefixSumCheckedPattern(ctx);
                return true;
            case MarkedLoopPatternKind.MinMaxReduction:
                EmitMinMaxPattern(ctx);
                return true;
            case MarkedLoopPatternKind.LoopFission:
                EmitLoopFissionPattern(ctx);
                return true;
            default:
                return false;
        }
    }

    private sealed record PatternEmitCtx(
        MarkedLoopPatternSpec Spec,
        ForStatementSyntax ForStmt,
        CudaLoopInfo LoopInfo,
        ILocalSymbol? LoopSym,
        string EmitVar,
        string StartExpr,
        string EndExpr,
        EmitState State,
        string Indent);

    private string BeginPatternBlock(PatternEmitCtx ctx, out string startVar, out string endVar, out string piecesVar, out string savedVar, out string curVar, out string oomFlag)
    {
        var s = ctx.State;
        var ind = ctx.Indent;
        startVar = s.NextTemp("c2c_start");
        endVar = s.NextTemp("c2c_end");
        var countVar = s.NextTemp("c2c_count");
        piecesVar = s.NextTemp("c2c_pieces");
        savedVar = s.NextTemp("c2c_saved");
        curVar = s.NextTemp("c2c_cur");
        oomFlag = s.NextTemp("c2c_oom");
        var memUsed = s.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var pieceLit = MarkedExactSumHelpers.DefaultPieceSize.ToString(CultureInfo.InvariantCulture);

        s.Body.Append(ind).Append('{').Append(nl);
        var inner = ind + "    ";
        s.Body.Append(inner).Append("long long ").Append(startVar).Append(" = (long long)(").Append(ctx.StartExpr).Append(");").Append(nl);
        s.Body.Append(inner).Append("long long ").Append(endVar).Append(" = (long long)(").Append(ctx.EndExpr).Append(");").Append(nl);
        s.Body.Append(inner).Append("long long ").Append(countVar).Append(" = ").Append(endVar).Append(" > ").Append(startVar).Append(" ? (").Append(endVar).Append(" - ").Append(startVar).Append(") : 0LL;").Append(nl);
        s.Body.Append(inner).Append("long long ").Append(piecesVar).Append(" = ").Append(countVar).Append(" > 0LL ? (1LL + (").Append(countVar).Append(" - 1LL) / ").Append(pieceLit).Append("LL) : 0LL;").Append(nl);
        s.Body.Append(inner).Append("if (").Append(piecesVar).Append(" > 0LL)").Append(nl);
        s.Body.Append(inner).Append('{').Append(nl);
        var bodyInd = inner + "    ";
        s.Body.Append(bodyInd).Append("unsigned long long ").Append(savedVar).Append(" = (").Append(memUsed).Append(" != nullptr) ? *").Append(memUsed).Append(" : 0ull;").Append(nl);
        s.Body.Append(bodyInd).Append("unsigned long long ").Append(curVar).Append(" = ").Append(savedVar).Append(';').Append(nl);
        s.Body.Append(bodyInd).Append("bool ").Append(oomFlag).Append(" = false;").Append(nl);
        return bodyInd;
    }

    private void AppendScratchAlloc(EmitState state, string ind, string elemType, string ptrName, string countExpr, string curVar, string oomFlag)
    {
        var nextVar = state.NextTemp("c2c_next");
        state.Body.Append(ind).Append("unsigned long long ").Append(nextVar).Append(" = ").Append(curVar).Append(';').Append(nl);
        state.Body.Append(ind).Append(elemType).Append("* ").Append(ptrName).Append(" = (").Append(elemType).Append("*)csharp2cuda_scratch_ptr(memory, memory_length, ").Append(curVar).Append(", (unsigned long long)alignof(").Append(elemType).Append("), (unsigned long long)(").Append(countExpr).Append("), (unsigned long long)sizeof(").Append(elemType).Append("), &").Append(nextVar).Append(");").Append(nl);
        state.Body.Append(ind).Append("if (").Append(ptrName).Append(" == nullptr) ").Append(oomFlag).Append(" = true; else ").Append(curVar).Append(" = ").Append(nextVar).Append(';').Append(nl);
    }

    private void EmitScratchAllocBarrier(EmitState state, string ind, int line, string curVar, string oomFlag)
    {
        var memUsed = state.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        var oomCode = context.RegisterError("OutOfMemoryException", line, "Not enough memory for reduction scratch storage.");
        state.Body.Append(ind).Append("if (").Append(oomFlag).Append(')').Append(nl);
        state.Body.Append(ind).Append('{').Append(nl);
        state.Body.Append(ind).Append("    if (csharp2cuda_thread() == 0) csharp2cuda_throw(error, ").Append(oomCode).Append(");").Append(nl);
        state.Body.Append(ind).Append("    csharp2cuda_wait();").Append(nl);
        state.Body.Append(ind).Append("    ").Append(ErrorReturnStatement(state)).Append(nl);
        state.Body.Append(ind).Append('}').Append(nl);
        state.Body.Append(ind).Append("if (csharp2cuda_thread() == 0 && ").Append(memUsed).Append(" != nullptr) *").Append(memUsed).Append(" = ").Append(curVar).Append(';').Append(nl);
        state.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EndPatternBlock(PatternEmitCtx ctx, string bodyInd, string savedVar, bool checkErrorExit)
    {
        var s = ctx.State;
        var memUsed = s.Method.IsEntryPoint ? "c2c_mem_used" : "memory_used";
        s.Body.Append(bodyInd).Append("if (csharp2cuda_thread() == 0 && ").Append(memUsed).Append(" != nullptr) *").Append(memUsed).Append(" = ").Append(savedVar).Append(';').Append(nl);
        s.Body.Append(bodyInd).Append("csharp2cuda_wait();").Append(nl);
        if (checkErrorExit)
            s.Body.Append(bodyInd).Append("if (error != nullptr && error->code != 0) ").Append(ErrorReturnStatement(s)).Append(nl);
        s.Body.Append(ctx.Indent).Append("    }").Append(nl);
        s.Body.Append(ctx.Indent).Append('}').Append(nl);
    }

    private void EmitPieceRangeHeader(EmitState state, string ind, string pVar, string startVar, string endVar, out string firstVar, out string lastVar)
    {
        firstVar = state.NextTemp("c2c_first");
        lastVar = state.NextTemp("c2c_last");
        var pieceLit = MarkedExactSumHelpers.DefaultPieceSize.ToString(CultureInfo.InvariantCulture);
        state.Body.Append(ind).Append("long long ").Append(firstVar).Append(" = ").Append(startVar).Append(" + ").Append(pVar).Append(" * ").Append(pieceLit).Append("LL;").Append(nl);
        state.Body.Append(ind).Append("long long ").Append(lastVar).Append(" = (").Append(endVar).Append(" - ").Append(firstVar).Append(") < ").Append(pieceLit).Append("LL ? ").Append(endVar).Append(" : (").Append(firstVar).Append(" + ").Append(pieceLit).Append("LL);").Append(nl);
    }

    private void EmitFloatSumPattern(PatternEmitCtx ctx, bool isDotProduct)
    {
        var s = ctx.State;
        var isDouble = ctx.Spec.ElementType == SpecialType.System_Double;
        var cType = isDouble ? "double" : "float";
        var ruleType = isDouble ? "csharp2cuda_f64_rule" : "csharp2cuda_f32_rule";
        var pfx = isDouble ? "f64" : "f32";
        var addFn = isDouble ? "__dadd_rn" : "__fadd_rn";
        var subFn = isDouble ? "__dsub_rn" : "__fsub_rn";
        var mulFn = isDouble ? "__dmul_rn" : "__fmul_rn";
        var zeroLit = isDouble ? "0.0" : "0.0f";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var isFreeOrder = ctx.Spec.Kind is MarkedLoopPatternKind.FloatSumFreeOrder or MarkedLoopPatternKind.FloatDotProductFreeOrder;

        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var productsVar = isDotProduct ? s.NextTemp("c2c_products") : null;
        var approxVar = s.NextTemp("c2c_approx");
        var nearsVar = isFreeOrder ? null : s.NextTemp("c2c_nears");
        var rulesVar = isFreeOrder ? null : s.NextTemp("c2c_rules");
        var resVar = s.NextTemp("c2c_res");

        if (productsVar is not null)
            AppendScratchAlloc(s, ind, cType, productsVar, $"{endVar} - {startVar}", curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, approxVar, piecesVar, curVar, oomFlag);
        if (nearsVar is not null)
            AppendScratchAlloc(s, ind, cType, nearsVar, piecesVar, curVar, oomFlag);
        if (rulesVar is not null)
            AppendScratchAlloc(s, ind, ruleType, rulesVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        if (productsVar is not null)
            EmitDotProductsPass(ctx, ind, startVar, endVar, productsVar, mulFn);

        EmitFloatApproxPass(ctx, ind, startVar, endVar, piecesVar, approxVar, productsVar, cType, addFn, subFn, zeroLit);
        if (isFreeOrder)
        {
            EmitFloatFreeOrderCombine(ctx, ind, piecesVar, approxVar, resVar, accName, cType, addFn);
        }
        else
        {
            EmitFloatExactRulePasses(ctx, ind, startVar, endVar, piecesVar, approxVar, nearsVar!, rulesVar!, resVar, productsVar, accName, cType, ruleType, pfx, addFn, subFn);
        }
        s.Body.Append(ind).Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: false);
    }

    private void EmitDotProductsPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string productsVar, string mulFn)
    {
        var s = ctx.State;
        var idxVar = s.NextTemp("c2c_idx");
        s.Body.Append(ind).Append("for (long long ").Append(idxVar).Append(" = ").Append(startVar).Append(" + csharp2cuda_thread(); ").Append(idxVar).Append(" < ").Append(endVar).Append("; ").Append(idxVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var lhs = LowerExpression(ctx.Spec.DotLeft!, s, pre);
        var rhs = LowerExpression(ctx.Spec.DotRight!, s, pre);
        EmitPre(pre, s, ind + "    ");
        s.Body.Append(ind).Append("    ").Append(productsVar).Append('[').Append(idxVar).Append(" - ").Append(startVar).Append("] = ").Append(mulFn).Append('(').Append(lhs).Append(", ").Append(rhs).Append(");").Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatApproxPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string approxVar, string? productsVar, string cType, string addFn, string subFn, string zeroLit)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var localVar = s.NextTemp("c2c_local");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(localVar).Append(" = ").Append(zeroLit).Append(';').Append(nl);
        EmitPendingUnrollPragma(s, ind + "    ");
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitFloatStepUpdate(ctx, ind + "        ", idxVar, startVar, productsVar, localVar, addFn, subFn);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(approxVar).Append('[').Append(pVar).Append("] = ").Append(localVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatFreeOrderCombine(PatternEmitCtx ctx, string ind, string piecesVar, string approxVar, string resVar, string accName, string cType, string addFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var runVar = s.NextTemp("c2c_run");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append(';').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++) ").Append(runVar).Append(" = ").Append(addFn).Append('(').Append(runVar).Append(", ").Append(approxVar).Append('[').Append(pVar).Append("]);").Append(nl);
        s.Body.Append(ind).Append("    ").Append(resVar).Append("[0] = ").Append(runVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatExactRulePasses(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string approxVar, string nearsVar, string rulesVar, string resVar, string? productsVar, string accName, string cType, string ruleType, string pfx, string addFn, string subFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var runVar = s.NextTemp("c2c_near_run");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append(';').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++) { ").Append(nearsVar).Append('[').Append(pVar).Append("] = ").Append(runVar).Append("; ").Append(runVar).Append(" = ").Append(addFn).Append('(').Append(runVar).Append(", ").Append(approxVar).Append('[').Append(pVar).Append("]); }").Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);

        EmitFloatRuleBuildPass(ctx, ind, startVar, endVar, piecesVar, nearsVar, rulesVar, productsVar, ruleType, pfx);
        EmitFloatRuleJoinPass(ctx, ind, startVar, endVar, piecesVar, rulesVar, resVar, productsVar, accName, cType, pfx, addFn, subFn);
    }

    private void EmitFloatRuleBuildPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string nearsVar, string rulesVar, string? productsVar, string ruleType, string pfx)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var ruleVar = s.NextTemp("c2c_rule");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(ruleType).Append(' ').Append(ruleVar).Append(" = csharp2cuda_").Append(pfx).Append("_rule_create(").Append(nearsVar).Append('[').Append(pVar).Append("]);").Append(nl);
        s.Body.Append(ind).Append("    if (").Append(ruleVar).Append(".even_valid || ").Append(ruleVar).Append(".odd_valid)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("        {").Append(nl);
        s.Body.Append(ind).Append("            int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitFloatRuleThenCall(ctx, ind + "            ", idxVar, startVar, productsVar, ruleVar, pfx);
        s.Body.Append(ind).Append("            if (!(").Append(ruleVar).Append(".even_valid || ").Append(ruleVar).Append(".odd_valid)) break;").Append(nl);
        s.Body.Append(ind).Append("        }").Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(rulesVar).Append('[').Append(pVar).Append("] = ").Append(ruleVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatRuleJoinPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string rulesVar, string resVar, string? productsVar, string accName, string cType, string pfx, string addFn, string subFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var sumVar = s.NextTemp("c2c_sum");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(sumVar).Append(" = ").Append(accName).Append(';').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        if (!csharp2cuda_").Append(pfx).Append("_rule_apply(").Append(rulesVar).Append('[').Append(pVar).Append("], &").Append(sumVar).Append("))").Append(nl);
        s.Body.Append(ind).Append("        {").Append(nl);
        EmitPieceRangeHeader(s, ind + "            ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("            for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("            {").Append(nl);
        s.Body.Append(ind).Append("                int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitFloatStepUpdate(ctx, ind + "                ", idxVar, startVar, productsVar, sumVar, addFn, subFn);
        s.Body.Append(ind).Append("            }").Append(nl);
        s.Body.Append(ind).Append("        }").Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(resVar).Append("[0] = ").Append(sumVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatRuleThenCall(PatternEmitCtx ctx, string ind, string idxVar, string startVar, string? productsVar, string ruleVar, string pfx)
    {
        var s = ctx.State;
        var pre = new List<string>();
        var val = productsVar is not null
            ? $"{productsVar}[{idxVar} - {startVar}]"
            : LowerExpression(ctx.Spec.ValueExpr!, s, pre);
        var cType = ctx.Spec.ElementType == SpecialType.System_Double ? "double" : "float";
        var addend = ctx.Spec.IsSubtract ? $"-({cType})({val})" : val;
        if (ctx.Spec.Condition is { } condExpr)
        {
            var cond = LowerExpression(condExpr, s, pre);
            EmitPre(pre, s, ind);
            s.Body.Append(ind).Append("if (").Append(cond).Append(") ").Append(ruleVar).Append(" = csharp2cuda_").Append(pfx).Append("_rule_then(").Append(ruleVar).Append(", ").Append(addend).Append(");").Append(nl);
            return;
        }
        EmitPre(pre, s, ind);
        s.Body.Append(ind).Append(ruleVar).Append(" = csharp2cuda_").Append(pfx).Append("_rule_then(").Append(ruleVar).Append(", ").Append(addend).Append(");").Append(nl);
    }

    private void EmitFloatStepUpdate(PatternEmitCtx ctx, string ind, string idxVar, string startVar, string? productsVar, string targetVar, string addFn, string subFn)
    {
        var s = ctx.State;
        var pre = new List<string>();
        var val = productsVar is not null
            ? $"{productsVar}[{idxVar} - {startVar}]"
            : LowerExpression(ctx.Spec.ValueExpr!, s, pre);
        var fn = ctx.Spec.IsSubtract ? subFn : addFn;
        if (ctx.Spec.Condition is { } condExpr)
        {
            var cond = LowerExpression(condExpr, s, pre);
            EmitPre(pre, s, ind);
            s.Body.Append(ind).Append("if (").Append(cond).Append(") ").Append(targetVar).Append(" = ").Append(fn).Append('(').Append(targetVar).Append(", ").Append(val).Append(");").Append(nl);
            return;
        }
        EmitPre(pre, s, ind);
        s.Body.Append(ind).Append(targetVar).Append(" = ").Append(fn).Append('(').Append(targetVar).Append(", ").Append(val).Append(");").Append(nl);
    }

    private void EmitFloatPrefixSumPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var isDouble = ctx.Spec.ElementType == SpecialType.System_Double;
        var cType = isDouble ? "double" : "float";
        var ruleType = isDouble ? "csharp2cuda_f64_rule" : "csharp2cuda_f32_rule";
        var pfx = isDouble ? "f64" : "f32";
        var addFn = isDouble ? "__dadd_rn" : "__fadd_rn";
        var subFn = isDouble ? "__dsub_rn" : "__fsub_rn";
        var zeroLit = isDouble ? "0.0" : "0.0f";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);

        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var approxVar = s.NextTemp("c2c_approx");
        var nearsVar = s.NextTemp("c2c_nears");
        var rulesVar = s.NextTemp("c2c_rules");
        var startsVar = s.NextTemp("c2c_starts");
        var appliedVar = s.NextTemp("c2c_applied");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, cType, approxVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, nearsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, ruleType, rulesVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, startsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, "int", appliedVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        EmitFloatApproxPass(ctx, ind, startVar, endVar, piecesVar, approxVar, null, cType, addFn, subFn, zeroLit);
        var pVar = s.NextTemp("c2c_p");
        var runVar = s.NextTemp("c2c_near_run");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0) { ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append("; for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++) { ").Append(nearsVar).Append('[').Append(pVar).Append("] = ").Append(runVar).Append("; ").Append(runVar).Append(" = ").Append(addFn).Append('(').Append(runVar).Append(", ").Append(approxVar).Append('[').Append(pVar).Append("]); } }").Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
        EmitFloatRuleBuildPass(ctx, ind, startVar, endVar, piecesVar, nearsVar, rulesVar, null, ruleType, pfx);
        EmitFloatPrefixResolvePass(ctx, ind, startVar, endVar, piecesVar, rulesVar, startsVar, appliedVar, resVar, accName, cType, pfx, addFn, subFn);
        EmitFloatPrefixFillPass(ctx, ind, startVar, endVar, piecesVar, startsVar, appliedVar, cType, addFn, subFn);
        s.Body.Append(ind).Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: false);
    }

    private void EmitFloatPrefixResolvePass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string rulesVar, string startsVar, string appliedVar, string resVar, string accName, string cType, string pfx, string addFn, string subFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var sumVar = s.NextTemp("c2c_sum");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(sumVar).Append(" = ").Append(accName).Append(';').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        ").Append(startsVar).Append('[').Append(pVar).Append("] = ").Append(sumVar).Append(';').Append(nl);
        s.Body.Append(ind).Append("        if (csharp2cuda_").Append(pfx).Append("_rule_apply(").Append(rulesVar).Append('[').Append(pVar).Append("], &").Append(sumVar).Append(")) { ").Append(appliedVar).Append('[').Append(pVar).Append("] = 1; }").Append(nl);
        s.Body.Append(ind).Append("        else").Append(nl);
        s.Body.Append(ind).Append("        {").Append(nl);
        s.Body.Append(ind).Append("            ").Append(appliedVar).Append('[').Append(pVar).Append("] = 0;").Append(nl);
        EmitPieceRangeHeader(s, ind + "            ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("            for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("            {").Append(nl);
        s.Body.Append(ind).Append("                int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitFloatStepUpdate(ctx, ind + "                ", idxVar, startVar, null, sumVar, addFn, subFn);
        var pre = new List<string>();
        var outExpr = LowerExpression(ctx.Spec.PrefixOutput!, s, pre);
        EmitPre(pre, s, ind + "                ");
        s.Body.Append(ind).Append("                ").Append(outExpr).Append(" = ").Append(sumVar).Append(';').Append(nl);
        s.Body.Append(ind).Append("            }").Append(nl);
        s.Body.Append(ind).Append("        }").Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(resVar).Append("[0] = ").Append(sumVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitFloatPrefixFillPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string startsVar, string appliedVar, string cType, string addFn, string subFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var localVar = s.NextTemp("c2c_local");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    if (").Append(appliedVar).Append('[').Append(pVar).Append("] == 0) continue;").Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(localVar).Append(" = ").Append(startsVar).Append('[').Append(pVar).Append("];").Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitFloatStepUpdate(ctx, ind + "        ", idxVar, startVar, null, localVar, addFn, subFn);
        var pre = new List<string>();
        var outExpr = LowerExpression(ctx.Spec.PrefixOutput!, s, pre);
        EmitPre(pre, s, ind + "        ");
        s.Body.Append(ind).Append("        ").Append(outExpr).Append(" = ").Append(localVar).Append(';').Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitIntUncheckedSumPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var is64 = ctx.Spec.ElementType == SpecialType.System_Int64;
        var cType = is64 ? "long long" : "int";
        var pfx = is64 ? "i64" : "i32";
        var addFn = $"csharp2cuda_{pfx}_add";
        var subFn = $"csharp2cuda_{pfx}_sub";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var partialsVar = s.NextTemp("c2c_partials");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, cType, partialsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var localVar = s.NextTemp("c2c_local");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(localVar).Append(" = 0;").Append(nl);
        EmitPendingUnrollPragma(s, ind + "    ");
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitIntStepUpdate(ctx, ind + "        ", localVar, addFn, subFn);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(partialsVar).Append('[').Append(pVar).Append("] = ").Append(localVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);

        var runVar = s.NextTemp("c2c_run");
        var pVar2 = s.NextTemp("c2c_p");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0) { ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append("; for (long long ").Append(pVar2).Append(" = 0LL; ").Append(pVar2).Append(" < ").Append(piecesVar).Append("; ").Append(pVar2).Append("++) ").Append(runVar).Append(" = ").Append(addFn).Append('(').Append(runVar).Append(", ").Append(partialsVar).Append('[').Append(pVar2).Append("]); ").Append(resVar).Append("[0] = ").Append(runVar).Append("; }").Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
        s.Body.Append(ind).Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: false);
    }

    private void EmitIntStepUpdate(PatternEmitCtx ctx, string ind, string targetVar, string addFn, string subFn)
    {
        var s = ctx.State;
        var pre = new List<string>();
        var val = ctx.Spec.ValueExpr is null ? "1" : LowerExpression(ctx.Spec.ValueExpr, s, pre);
        var fn = ctx.Spec.IsSubtract ? subFn : addFn;
        if (ctx.Spec.Condition is { } condExpr)
        {
            var cond = LowerExpression(condExpr, s, pre);
            EmitPre(pre, s, ind);
            s.Body.Append(ind).Append("if (").Append(cond).Append(") ").Append(targetVar).Append(" = ").Append(fn).Append('(').Append(targetVar).Append(", ").Append(val).Append(");").Append(nl);
            return;
        }
        EmitPre(pre, s, ind);
        s.Body.Append(ind).Append(targetVar).Append(" = ").Append(fn).Append('(').Append(targetVar).Append(", ").Append(val).Append(");").Append(nl);
    }

    private void EmitIntCheckedSumPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var is64 = ctx.Spec.ElementType == SpecialType.System_Int64;
        var cType = is64 ? "long long" : "int";
        var summaryType = is64 ? "csharp2cuda_i64_piece_summary" : "csharp2cuda_i32_piece_summary";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var ovCode = context.RegisterError("OverflowException", ctx.LoopInfo.SourceLine, "Arithmetic operation resulted in an overflow.");
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var sumVar = s.NextTemp("c2c_summaries");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, summaryType, sumVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        EmitIntCheckedSummarizePass(ctx, ind, startVar, endVar, piecesVar, sumVar, is64);
        EmitIntCheckedJoinPass(ctx, ind, startVar, endVar, piecesVar, sumVar, resVar, accName, cType, is64, ovCode);
        s.Body.Append(ind).Append("if (error == nullptr || error->code == 0) ").Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: true);
    }

    private void EmitIntCheckedSummarizePass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string sumVar, bool is64)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var totVar = s.NextTemp("c2c_tot");
        var minVar = s.NextTemp("c2c_min");
        var maxVar = s.NextTemp("c2c_max");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        var wideType = is64 ? "csharp2cuda_i128" : "long long";
        var zero = is64 ? "csharp2cuda_i128_from_i64(0LL)" : "0LL";
        s.Body.Append(ind).Append("    ").Append(wideType).Append(' ').Append(totVar).Append(" = ").Append(zero).Append("; ").Append(wideType).Append(' ').Append(minVar).Append(" = ").Append(zero).Append("; ").Append(wideType).Append(' ').Append(maxVar).Append(" = ").Append(zero).Append(';').Append(nl);
        EmitPendingUnrollPragma(s, ind + "    ");
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var val = ctx.Spec.ValueExpr is null ? "1" : LowerExpression(ctx.Spec.ValueExpr, s, pre);
        var cond = ctx.Spec.Condition is { } ce ? LowerExpression(ce, s, pre) : null;
        EmitPre(pre, s, ind + "        ");
        var update = BuildWideCheckedUpdate(totVar, val, is64, ctx.Spec.IsSubtract);
        var minMaxUpdate = is64
            ? $"if (csharp2cuda_i128_lt({totVar}, {minVar})) {minVar} = {totVar}; if (csharp2cuda_i128_gt({totVar}, {maxVar})) {maxVar} = {totVar};"
            : $"if ({totVar} < {minVar}) {minVar} = {totVar}; if ({totVar} > {maxVar}) {maxVar} = {totVar};";
        if (cond is not null)
            s.Body.Append(ind).Append("        if (").Append(cond).Append(") { ").Append(update).Append(' ').Append(minMaxUpdate).Append(" }").Append(nl);
        else
            s.Body.Append(ind).Append("        ").Append(update).Append(' ').Append(minMaxUpdate).Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(sumVar).Append('[').Append(pVar).Append("].total = ").Append(totVar).Append("; ").Append(sumVar).Append('[').Append(pVar).Append("].min_prefix = ").Append(minVar).Append("; ").Append(sumVar).Append('[').Append(pVar).Append("].max_prefix = ").Append(maxVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitIntCheckedJoinPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string sumVar, string resVar, string accName, string cType, bool is64, int ovCode)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var runVar = s.NextTemp("c2c_run");
        var wideType = is64 ? "csharp2cuda_i128" : "long long";
        var initRun = is64 ? $"csharp2cuda_i128_from_i64({accName})" : $"(long long)({accName})";
        var checkRange = is64
            ? $"csharp2cuda_i128_outside_i64(csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].min_prefix)) || csharp2cuda_i128_outside_i64(csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].max_prefix))"
            : $"{runVar} + {sumVar}[{pVar}].min_prefix < (-2147483647LL - 1LL) || {runVar} + {sumVar}[{pVar}].max_prefix > 2147483647LL";
        var stepOut = is64
            ? $"csharp2cuda_i128_outside_i64({runVar})"
            : $"{runVar} < (-2147483647LL - 1LL) || {runVar} > 2147483647LL";
        var addPiece = is64
            ? $"{runVar} = csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].total);"
            : $"{runVar} += {sumVar}[{pVar}].total;";
        var finalCast = is64 ? $"csharp2cuda_i128_to_i64({runVar})" : $"({cType}){runVar}";

        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(wideType).Append(' ').Append(runVar).Append(" = ").Append(initRun).Append(';').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        if (").Append(checkRange).Append(')').Append(nl);
        s.Body.Append(ind).Append("        {").Append(nl);
        EmitPieceRangeHeader(s, ind + "            ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("            for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("            {").Append(nl);
        s.Body.Append(ind).Append("                int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var val = ctx.Spec.ValueExpr is null ? "1" : LowerExpression(ctx.Spec.ValueExpr, s, pre);
        var cond = ctx.Spec.Condition is { } ce ? LowerExpression(ce, s, pre) : null;
        EmitPre(pre, s, ind + "                ");
        var update = BuildWideCheckedUpdate(runVar, val, is64, ctx.Spec.IsSubtract);
        if (cond is not null)
            s.Body.Append(ind).Append("                if (").Append(cond).Append(") { ").Append(update).Append(" if (").Append(stepOut).Append(") { csharp2cuda_throw(error, ").Append(ovCode).Append(", ").Append(idxVar).Append("); break; } }").Append(nl);
        else
            s.Body.Append(ind).Append("                ").Append(update).Append(" if (").Append(stepOut).Append(") { csharp2cuda_throw(error, ").Append(ovCode).Append(", ").Append(idxVar).Append("); break; }").Append(nl);
        s.Body.Append(ind).Append("            }").Append(nl);
        s.Body.Append(ind).Append("            break;").Append(nl);
        s.Body.Append(ind).Append("        }").Append(nl);
        s.Body.Append(ind).Append("        ").Append(addPiece).Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    if (error == nullptr || error->code == 0) ").Append(resVar).Append("[0] = ").Append(finalCast).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private static string BuildWideCheckedUpdate(string wideVar, string val, bool is64, bool isSub)
    {
        if (is64)
        {
            var fn = isSub ? "csharp2cuda_i128_sub" : "csharp2cuda_i128_add";
            return $"{wideVar} = {fn}({wideVar}, csharp2cuda_i128_from_i64((long long)({val})));";
        }
        return isSub ? $"{wideVar} -= (long long)({val});" : $"{wideVar} += (long long)({val});";
    }

    private void EmitIntPrefixSumUncheckedPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var is64 = ctx.Spec.ElementType == SpecialType.System_Int64;
        var cType = is64 ? "long long" : "int";
        var pfx = is64 ? "i64" : "i32";
        var addFn = $"csharp2cuda_{pfx}_add";
        var subFn = $"csharp2cuda_{pfx}_sub";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var totalsVar = s.NextTemp("c2c_totals");
        var startsVar = s.NextTemp("c2c_starts");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, cType, totalsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, startsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var localVar = s.NextTemp("c2c_local");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(localVar).Append(" = 0;").Append(nl);
        EmitPendingUnrollPragma(s, ind + "    ");
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitIntStepUpdate(ctx, ind + "        ", localVar, addFn, subFn);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(totalsVar).Append('[').Append(pVar).Append("] = ").Append(localVar).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);

        var runVar = s.NextTemp("c2c_run");
        var pVar2 = s.NextTemp("c2c_p");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0) { ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append("; for (long long ").Append(pVar2).Append(" = 0LL; ").Append(pVar2).Append(" < ").Append(piecesVar).Append("; ").Append(pVar2).Append("++) { ").Append(startsVar).Append('[').Append(pVar2).Append("] = ").Append(runVar).Append("; ").Append(runVar).Append(" = ").Append(addFn).Append('(').Append(runVar).Append(", ").Append(totalsVar).Append('[').Append(pVar2).Append("]); } ").Append(resVar).Append("[0] = ").Append(runVar).Append("; }").Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
        EmitIntPrefixFillPass(ctx, ind, startVar, endVar, piecesVar, startsVar, cType, addFn, subFn);
        s.Body.Append(ind).Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: false);
    }

    private void EmitIntPrefixSumCheckedPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var is64 = ctx.Spec.ElementType == SpecialType.System_Int64;
        var cType = is64 ? "long long" : "int";
        var pfx = is64 ? "i64" : "i32";
        var addFn = $"csharp2cuda_{pfx}_add";
        var subFn = $"csharp2cuda_{pfx}_sub";
        var summaryType = is64 ? "csharp2cuda_i64_piece_summary" : "csharp2cuda_i32_piece_summary";
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var ovCode = context.RegisterError("OverflowException", ctx.LoopInfo.SourceLine, "Arithmetic operation resulted in an overflow.");
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var sumVar = s.NextTemp("c2c_summaries");
        var startsVar = s.NextTemp("c2c_starts");
        var validVar = s.NextTemp("c2c_valid");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, summaryType, sumVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, startsVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, "long long", validVar, "1", curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        EmitIntCheckedSummarizePass(ctx, ind, startVar, endVar, piecesVar, sumVar, is64);
        EmitIntPrefixCheckedResolvePass(ctx, ind, startVar, endVar, piecesVar, sumVar, startsVar, validVar, resVar, accName, cType, is64, ovCode);
        EmitIntPrefixFillPass(ctx, ind, startVar, endVar, $"{validVar}[0]", startsVar, cType, addFn, subFn);
        s.Body.Append(ind).Append("if (error == nullptr || error->code == 0) ").Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: true);
    }

    private void EmitIntPrefixCheckedResolvePass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string sumVar, string startsVar, string validVar, string resVar, string accName, string cType, bool is64, int ovCode)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var runVar = s.NextTemp("c2c_run");
        var wideType = is64 ? "csharp2cuda_i128" : "long long";
        var initRun = is64 ? $"csharp2cuda_i128_from_i64({accName})" : $"(long long)({accName})";
        var checkRange = is64
            ? $"csharp2cuda_i128_outside_i64(csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].min_prefix)) || csharp2cuda_i128_outside_i64(csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].max_prefix))"
            : $"{runVar} + {sumVar}[{pVar}].min_prefix < (-2147483647LL - 1LL) || {runVar} + {sumVar}[{pVar}].max_prefix > 2147483647LL";
        var stepOut = is64 ? $"csharp2cuda_i128_outside_i64({runVar})" : $"{runVar} < (-2147483647LL - 1LL) || {runVar} > 2147483647LL";
        var addPiece = is64 ? $"{runVar} = csharp2cuda_i128_add({runVar}, {sumVar}[{pVar}].total);" : $"{runVar} += {sumVar}[{pVar}].total;";
        var toTarget = is64 ? $"csharp2cuda_i128_to_i64({runVar})" : $"({cType}){runVar}";

        var vpVar = s.NextTemp("c2c_vp");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0)").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    ").Append(wideType).Append(' ').Append(runVar).Append(" = ").Append(initRun).Append("; long long ").Append(vpVar).Append(" = 0LL;").Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(pVar).Append(" = 0LL; ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        if (").Append(checkRange).Append(')').Append(nl);
        s.Body.Append(ind).Append("        {").Append(nl);
        EmitPieceRangeHeader(s, ind + "            ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("            for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("            {").Append(nl);
        s.Body.Append(ind).Append("                int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var val = ctx.Spec.ValueExpr is null ? "1" : LowerExpression(ctx.Spec.ValueExpr, s, pre);
        var outExpr = LowerExpression(ctx.Spec.PrefixOutput!, s, pre);
        EmitPre(pre, s, ind + "                ");
        s.Body.Append(ind).Append("                ").Append(BuildWideCheckedUpdate(runVar, val, is64, ctx.Spec.IsSubtract)).Append(nl);
        s.Body.Append(ind).Append("                if (").Append(stepOut).Append(") { csharp2cuda_throw(error, ").Append(ovCode).Append(", ").Append(idxVar).Append("); break; }").Append(nl);
        s.Body.Append(ind).Append("                ").Append(outExpr).Append(" = ").Append(toTarget).Append(';').Append(nl);
        s.Body.Append(ind).Append("            }").Append(nl);
        s.Body.Append(ind).Append("            break;").Append(nl);
        s.Body.Append(ind).Append("        }").Append(nl);
        s.Body.Append(ind).Append("        ").Append(startsVar).Append('[').Append(pVar).Append("] = ").Append(toTarget).Append("; ").Append(addPiece).Append(' ').Append(vpVar).Append("++;").Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(validVar).Append("[0] = ").Append(vpVar).Append("; if (error == nullptr || error->code == 0) ").Append(resVar).Append("[0] = ").Append(toTarget).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitIntPrefixFillPass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string validExpr, string startsVar, string cType, string addFn, string subFn)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var localVar = s.NextTemp("c2c_local");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(validExpr).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(localVar).Append(" = ").Append(startsVar).Append('[').Append(pVar).Append("];").Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitIntStepUpdate(ctx, ind + "        ", localVar, addFn, subFn);
        var pre = new List<string>();
        var outExpr = LowerExpression(ctx.Spec.PrefixOutput!, s, pre);
        EmitPre(pre, s, ind + "        ");
        s.Body.Append(ind).Append("        ").Append(outExpr).Append(" = ").Append(localVar).Append(';').Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private void EmitMinMaxPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var isFp = ctx.Spec.ElementType is SpecialType.System_Double or SpecialType.System_Single;
        var cType = FormatType(ctx.Spec.Accumulator!.Type);
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out var piecesVar, out var savedVar, out var curVar, out var oomFlag);
        var bestVar = s.NextTemp("c2c_best");
        var hasVar = s.NextTemp("c2c_has");
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, cType, bestVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, "int", hasVar, piecesVar, curVar, oomFlag);
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        var op = ctx.Spec.IsMin ? (ctx.Spec.IsInclusive ? "<=" : "<") : (ctx.Spec.IsInclusive ? ">=" : ">");
        var helperFn = BuildMinMaxHelperName(ctx.Spec.ElementType, ctx.Spec.IsMin);
        EmitMinMaxPiecePass(ctx, ind, startVar, endVar, piecesVar, bestVar, hasVar, cType, op, helperFn, isFp);

        var runVar = s.NextTemp("c2c_run");
        var pVar2 = s.NextTemp("c2c_p");
        var combine = ctx.Spec.UsesMathMinMax
            ? $"{runVar} = {helperFn}({runVar}, {bestVar}[{pVar2}]);"
            : $"if ({bestVar}[{pVar2}] {op} {runVar}) {runVar} = {bestVar}[{pVar2}];";
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0) { ").Append(cType).Append(' ').Append(runVar).Append(" = ").Append(accName).Append("; for (long long ").Append(pVar2).Append(" = 0LL; ").Append(pVar2).Append(" < ").Append(piecesVar).Append("; ").Append(pVar2).Append("++) if (").Append(hasVar).Append('[').Append(pVar2).Append("] != 0) ").Append(combine).Append(' ').Append(resVar).Append("[0] = ").Append(runVar).Append("; }").Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
        s.Body.Append(ind).Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: false);
    }

    private void EmitMinMaxPiecePass(PatternEmitCtx ctx, string ind, string startVar, string endVar, string piecesVar, string bestVar, string hasVar, string cType, string op, string helperFn, bool isFp)
    {
        var s = ctx.State;
        var pVar = s.NextTemp("c2c_p");
        var idxVar = s.NextTemp("c2c_idx");
        var locBest = s.NextTemp("c2c_local_best");
        var locHas = s.NextTemp("c2c_local_has");
        s.Body.Append(ind).Append("for (long long ").Append(pVar).Append(" = csharp2cuda_thread(); ").Append(pVar).Append(" < ").Append(piecesVar).Append("; ").Append(pVar).Append(" += csharp2cuda_threads())").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        EmitPieceRangeHeader(s, ind + "    ", pVar, startVar, endVar, out var firstVar, out var lastVar);
        s.Body.Append(ind).Append("    ").Append(cType).Append(' ').Append(locBest).Append(" = {}; int ").Append(locHas).Append(" = 0;").Append(nl);
        EmitPendingUnrollPragma(s, ind + "    ");
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(firstVar).Append("; ").Append(idxVar).Append(" < ").Append(lastVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        var pre = new List<string>();
        var val = LowerExpression(ctx.Spec.ValueExpr!, s, pre);
        EmitPre(pre, s, ind + "        ");
        if (ctx.Spec.UsesMathMinMax)
            s.Body.Append(ind).Append("        if (").Append(locHas).Append(" == 0) { ").Append(locBest).Append(" = ").Append(val).Append("; ").Append(locHas).Append(" = 1; } else { ").Append(locBest).Append(" = ").Append(helperFn).Append('(').Append(locBest).Append(", ").Append(val).Append("); }").Append(nl);
        else if (isFp)
            s.Body.Append(ind).Append("        if (!isnan(").Append(val).Append(") && (").Append(locHas).Append(" == 0 || (").Append(val).Append(' ').Append(op).Append(' ').Append(locBest).Append("))) { ").Append(locBest).Append(" = ").Append(val).Append("; ").Append(locHas).Append(" = 1; }").Append(nl);
        else
            s.Body.Append(ind).Append("        if (").Append(locHas).Append(" == 0 || (").Append(val).Append(' ').Append(op).Append(' ').Append(locBest).Append(")) { ").Append(locBest).Append(" = ").Append(val).Append("; ").Append(locHas).Append(" = 1; }").Append(nl);
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(bestVar).Append('[').Append(pVar).Append("] = ").Append(locBest).Append("; ").Append(hasVar).Append('[').Append(pVar).Append("] = ").Append(locHas).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
    }

    private static string BuildMinMaxHelperName(SpecialType elemType, bool isMin)
    {
        var pfx = elemType switch
        {
            SpecialType.System_Double => "f64",
            SpecialType.System_Single => "f32",
            SpecialType.System_Int64 => "i64",
            _ => "i32"
        };
        return $"csharp2cuda_{pfx}_{(isMin ? "min" : "max")}";
    }

    private void EmitLoopFissionPattern(PatternEmitCtx ctx)
    {
        var s = ctx.State;
        var accName = s.RegisterLocal(ctx.Spec.Accumulator!);
        var cType = FormatType(ctx.Spec.Accumulator!.Type);
        var ind = BeginPatternBlock(ctx, out var startVar, out var endVar, out _, out var savedVar, out var curVar, out var oomFlag);
        var resVar = s.NextTemp("c2c_res");
        AppendScratchAlloc(s, ind, cType, resVar, "1", curVar, oomFlag);
        EmitScratchAllocBarrier(s, ind, ctx.LoopInfo.SourceLine, curVar, oomFlag);

        EmitThreadStridedLoop(ctx.Spec.FissionArrayStmt!, ctx.LoopSym, ctx.EmitVar, s.NextTemp("c2c_step"), startVar, endVar, "1", s, ind);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);

        var idxVar = s.NextTemp("c2c_idx");
        s.Body.Append(ind).Append("if (csharp2cuda_thread() == 0 && (error == nullptr || error->code == 0))").Append(nl);
        s.Body.Append(ind).Append('{').Append(nl);
        s.Body.Append(ind).Append("    for (long long ").Append(idxVar).Append(" = ").Append(startVar).Append("; ").Append(idxVar).Append(" < ").Append(endVar).Append("; ").Append(idxVar).Append("++)").Append(nl);
        s.Body.Append(ind).Append("    {").Append(nl);
        s.Body.Append(ind).Append("        int ").Append(ctx.EmitVar).Append(" = (int)").Append(idxVar).Append(';').Append(nl);
        EmitStatement(ctx.Spec.FissionScalarStmt!, s, ind + "        ");
        s.Body.Append(ind).Append("    }").Append(nl);
        s.Body.Append(ind).Append("    ").Append(resVar).Append("[0] = ").Append(accName).Append(';').Append(nl);
        s.Body.Append(ind).Append('}').Append(nl);
        s.Body.Append(ind).Append("csharp2cuda_wait();").Append(nl);
        s.Body.Append(ind).Append("if (error == nullptr || error->code == 0) ").Append(accName).Append(" = ").Append(resVar).Append("[0];").Append(nl);
        EndPatternBlock(ctx, ind, savedVar, checkErrorExit: true);
    }
}
