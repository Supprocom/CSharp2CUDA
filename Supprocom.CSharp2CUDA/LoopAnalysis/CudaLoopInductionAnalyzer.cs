using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal static class CudaLoopInductionAnalyzer
{
    public static CudaLoopInductionInfo Analyze(
        ILoopOperation loop,
        IMethodSymbol containingMethod,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets,
        IReadOnlyDictionary<ISymbol, int> firstMutationLineBySymbol)
    {
        return loop switch
        {
            IForLoopOperation forLoop => AnalyzeFor(forLoop, mutatedSymbols, listMutatedTargets, firstMutationLineBySymbol),
            IForEachLoopOperation forEachLoop => AnalyzeForEach(forEachLoop, mutatedSymbols, listMutatedTargets, firstMutationLineBySymbol),
            IWhileLoopOperation whileLoop => NonCanonical(
                whileLoop.ConditionIsTop ? CudaLoopKind.While : CudaLoopKind.DoWhile,
                CudaLoopBodyCollector.GetLine(whileLoop)),
            _ => NonCanonical(CudaLoopKind.While, CudaLoopBodyCollector.GetLine(loop))
        };
    }

    public static CudaLoopInductionInfo TryAnalyzeForHeader(
        IForLoopOperation forLoop,
        IMethodSymbol containingMethod,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets) =>
        AnalyzeFor(
            forLoop,
            mutatedSymbols,
            listMutatedTargets,
            new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default));

    private static CudaLoopInductionInfo AnalyzeFor(
        IForLoopOperation forLoop,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets,
        IReadOnlyDictionary<ISymbol, int> firstMutationLineBySymbol)
    {
        var loopLine = CudaLoopBodyCollector.GetLine(forLoop);
        if (!TryExtractInitializer(forLoop, out var varSymbol, out var varLine, out var startOp) ||
            varSymbol is null ||
            !IsSupportedInductionType(GetSymbolType(varSymbol)))
        {
            return NonCanonical(CudaLoopKind.For, loopLine);
        }

        var (startConstant, startText) = ExtractStartInfo(startOp);
        var boundOk = TryExtractBound(forLoop.Condition, varSymbol, out var boundKind, out var boundOp);
        var stepOk = TryExtractStep(forLoop.AtLoopBottom, varSymbol, out var stepConstant, out var stepDirection, out var stepOp);
        var (boundConstant, boundSymbol, boundText) = ExtractBoundInfo(boundOp);

        var inductionMutated = mutatedSymbols.Contains(varSymbol);
        var hasInvariantBounds = boundOp is null || IsExpressionInvariant(boundOp, varSymbol, mutatedSymbols, listMutatedTargets);
        var hasInvariantStep = stepOp is null || IsExpressionInvariant(stepOp, varSymbol, mutatedSymbols, listMutatedTargets);
        var mutatesLimit = FindMutatedLimit(
            boundOp, mutatedSymbols, listMutatedTargets, firstMutationLineBySymbol, out var mutatedLimitName, out var mutatedLimitLine);

        var isCanonical = boundOk && stepOk && IsDirectionConsistent(boundKind, stepDirection) &&
            !inductionMutated && !mutatesLimit && hasInvariantBounds && hasInvariantStep;

        return new CudaLoopInductionInfo(
            CudaLoopKind.For, isCanonical, varSymbol, varSymbol.Name, varLine, GetSymbolType(varSymbol),
            boundKind, stepDirection, startConstant, boundConstant, boundSymbol, startText, boundText,
            stepConstant, HasUnitStep: stepConstant is 1 or -1, hasInvariantBounds, hasInvariantStep,
            mutatesLimit, mutatedLimitName, mutatedLimitLine, inductionMutated,
            CudaLoopCollectionKind.None, null, null, startOp, boundOp);
    }

    private static (long? Constant, string? Text) ExtractStartInfo(IOperation? startOp)
    {
        if (startOp is null)
            return (null, null);

        long? constant = CudaLoopIndexAnalysis.TryGetConstantInt64(startOp, out var s) ? s : null;
        return (constant, startOp.Syntax.ToString());
    }

    private static (long? Constant, ISymbol? Symbol, string? Text) ExtractBoundInfo(IOperation? boundOp)
    {
        if (boundOp is null)
            return (null, null, null);

        long? constant = CudaLoopIndexAnalysis.TryGetConstantInt64(boundOp, out var b) ? b : null;
        return (constant, ExtractBoundSourceSymbol(boundOp), boundOp.Syntax.ToString());
    }

    private static CudaLoopInductionInfo AnalyzeForEach(
        IForEachLoopOperation forEachLoop,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets,
        IReadOnlyDictionary<ISymbol, int> firstMutationLineBySymbol)
    {
        var loopLine = CudaLoopBodyCollector.GetLine(forEachLoop);
        var (varSymbol, varLine) = ExtractForEachVariable(forEachLoop, loopLine);
        var collection = CudaLoopIndexAnalysis.UnwrapConversion(forEachLoop.Collection);
        var collectionType = collection.Type;
        var collectionKind = ClassifyCollection(collectionType);
        var collectionSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(collection);

        var isMutatedCollection = collectionSymbol is not null &&
            (mutatedSymbols.Contains(collectionSymbol) ||
             listMutatedTargets.Contains(collectionSymbol, SymbolEqualityComparer.Default));
        int? mutatedLine = null;
        if (isMutatedCollection && collectionSymbol is not null &&
            firstMutationLineBySymbol.TryGetValue(collectionSymbol, out var foundLine))
        {
            mutatedLine = foundLine;
        }

        var isSupported = collectionKind is CudaLoopCollectionKind.Array or CudaLoopCollectionKind.Span or
            CudaLoopCollectionKind.ReadOnlySpan or CudaLoopCollectionKind.List or
            CudaLoopCollectionKind.ReadOnlyList or CudaLoopCollectionKind.IList or
            CudaLoopCollectionKind.String;
        var varMutated = varSymbol is not null && mutatedSymbols.Contains(varSymbol);

        return new CudaLoopInductionInfo(
            CudaLoopKind.ForEach,
            IsCanonical: isSupported && varSymbol is not null && !isMutatedCollection && !varMutated,
            varSymbol,
            varSymbol?.Name,
            varLine,
            GetSymbolType(varSymbol),
            CudaLoopBoundKind.LessThan,
            CudaLoopStepDirection.Ascending,
            StartConstant: 0,
            BoundConstant: null,
            BoundSymbol: collectionSymbol,
            StartText: "0",
            BoundText: collectionSymbol?.Name ?? collection.Syntax.ToString(),
            StepConstant: 1,
            HasUnitStep: true,
            HasInvariantBounds: !isMutatedCollection,
            HasInvariantStep: true,
            MutatesLimit: isMutatedCollection,
            MutatedLimitName: isMutatedCollection ? collectionSymbol?.Name : null,
            MutatedLimitLine: mutatedLine,
            IsInductionVariableMutated: varMutated,
            collectionKind,
            collectionSymbol,
            collectionSymbol?.Name ?? collection.Syntax.ToString());
    }

    private static bool TryExtractInitializer(
        IForLoopOperation forLoop,
        out ISymbol? varSymbol,
        out int varLine,
        out IOperation? startOp)
    {
        varSymbol = null;
        varLine = CudaLoopBodyCollector.GetLine(forLoop);
        startOp = null;

        if (forLoop.Before.Length != 1)
            return false;

        var init = forLoop.Before[0];
        if (init is IVariableDeclarationGroupOperation { Declarations: [{ Declarators: [var decl] }] })
        {
            varSymbol = decl.Symbol;
            varLine = CudaLoopBodyCollector.GetLine(decl);
            startOp = decl.Initializer?.Value;
            return true;
        }

        if (init is IExpressionStatementOperation { Operation: ISimpleAssignmentOperation assign })
        {
            varSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target);
            varLine = CudaLoopBodyCollector.GetLine(assign);
            startOp = assign.Value;
            return varSymbol is not null;
        }

        return false;
    }

    private static bool TryExtractBound(
        IOperation? condition,
        ISymbol varSymbol,
        out CudaLoopBoundKind boundKind,
        out IOperation? boundOp)
    {
        boundKind = CudaLoopBoundKind.None;
        boundOp = null;

        if (condition is not IBinaryOperation binary)
            return false;

        var leftSym = CudaLoopIndexAnalysis.TryGetRootSymbol(binary.LeftOperand);
        var rightSym = CudaLoopIndexAnalysis.TryGetRootSymbol(binary.RightOperand);
        if (SymbolEqualityComparer.Default.Equals(leftSym, varSymbol))
        {
            boundKind = binary.OperatorKind switch
            {
                BinaryOperatorKind.LessThan => CudaLoopBoundKind.LessThan,
                BinaryOperatorKind.LessThanOrEqual => CudaLoopBoundKind.LessThanOrEqual,
                BinaryOperatorKind.GreaterThan => CudaLoopBoundKind.GreaterThan,
                BinaryOperatorKind.GreaterThanOrEqual => CudaLoopBoundKind.GreaterThanOrEqual,
                _ => CudaLoopBoundKind.None
            };
            boundOp = binary.RightOperand;
            return boundKind != CudaLoopBoundKind.None;
        }

        if (SymbolEqualityComparer.Default.Equals(rightSym, varSymbol))
        {
            boundKind = binary.OperatorKind switch
            {
                BinaryOperatorKind.GreaterThan => CudaLoopBoundKind.LessThan,
                BinaryOperatorKind.GreaterThanOrEqual => CudaLoopBoundKind.LessThanOrEqual,
                BinaryOperatorKind.LessThan => CudaLoopBoundKind.GreaterThan,
                BinaryOperatorKind.LessThanOrEqual => CudaLoopBoundKind.GreaterThanOrEqual,
                _ => CudaLoopBoundKind.None
            };
            boundOp = binary.LeftOperand;
            return boundKind != CudaLoopBoundKind.None;
        }

        return false;
    }

    private static bool TryExtractStep(
        IReadOnlyList<IOperation> atLoopBottom,
        ISymbol varSymbol,
        out long? stepConstant,
        out CudaLoopStepDirection direction,
        out IOperation? stepOp)
    {
        stepConstant = null;
        direction = CudaLoopStepDirection.Unknown;
        stepOp = null;

        if (atLoopBottom.Count != 1)
            return false;

        var raw = atLoopBottom[0] is IExpressionStatementOperation stmt ? stmt.Operation : atLoopBottom[0];
        if (raw is IIncrementOrDecrementOperation incDec &&
            SymbolEqualityComparer.Default.Equals(CudaLoopIndexAnalysis.TryGetRootSymbol(incDec.Target), varSymbol))
        {
            var isInc = incDec.Kind == OperationKind.Increment;
            stepConstant = isInc ? 1 : -1;
            direction = isInc ? CudaLoopStepDirection.Ascending : CudaLoopStepDirection.Descending;
            return true;
        }

        if (raw is ICompoundAssignmentOperation compound &&
            SymbolEqualityComparer.Default.Equals(CudaLoopIndexAnalysis.TryGetRootSymbol(compound.Target), varSymbol) &&
            compound.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
        {
            return TryResolveStepValue(compound.Value, compound.OperatorKind == BinaryOperatorKind.Add ? 1 : -1, out stepConstant, out direction, out stepOp);
        }

        if (raw is ISimpleAssignmentOperation assign &&
            SymbolEqualityComparer.Default.Equals(CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target), varSymbol) &&
            CudaLoopIndexAnalysis.UnwrapConversion(assign.Value) is IBinaryOperation bin &&
            bin.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
        {
            var leftSym = CudaLoopIndexAnalysis.TryGetRootSymbol(bin.LeftOperand);
            var rightSym = CudaLoopIndexAnalysis.TryGetRootSymbol(bin.RightOperand);
            if (SymbolEqualityComparer.Default.Equals(leftSym, varSymbol))
                return TryResolveStepValue(bin.RightOperand, bin.OperatorKind == BinaryOperatorKind.Add ? 1 : -1, out stepConstant, out direction, out stepOp);
            if (bin.OperatorKind == BinaryOperatorKind.Add && SymbolEqualityComparer.Default.Equals(rightSym, varSymbol))
                return TryResolveStepValue(bin.LeftOperand, 1, out stepConstant, out direction, out stepOp);
        }

        return false;
    }

    private static bool TryResolveStepValue(
        IOperation rawValue,
        long sign,
        out long? stepConstant,
        out CudaLoopStepDirection direction,
        out IOperation? stepOp)
    {
        stepOp = rawValue;
        if (CudaLoopIndexAnalysis.TryGetConstantInt64(rawValue, out var value))
        {
            var signed = value * sign;
            if (signed == 0)
            {
                stepConstant = 0;
                direction = CudaLoopStepDirection.Unknown;
                return false;
            }

            stepConstant = signed;
            direction = signed > 0 ? CudaLoopStepDirection.Ascending : CudaLoopStepDirection.Descending;
            return true;
        }

        // Non-constant steps may be zero or negative, so direction cannot be proven.
        stepConstant = null;
        direction = CudaLoopStepDirection.Unknown;
        return true;
    }

    private static bool IsDirectionConsistent(CudaLoopBoundKind boundKind, CudaLoopStepDirection direction) =>
        (boundKind is CudaLoopBoundKind.LessThan or CudaLoopBoundKind.LessThanOrEqual &&
         direction == CudaLoopStepDirection.Ascending) ||
        (boundKind is CudaLoopBoundKind.GreaterThan or CudaLoopBoundKind.GreaterThanOrEqual &&
         direction == CudaLoopStepDirection.Descending);

    private static bool FindMutatedLimit(
        IOperation? boundOp,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets,
        IReadOnlyDictionary<ISymbol, int> firstMutationLineBySymbol,
        out string? name,
        out int? line)
    {
        name = null;
        line = null;
        if (boundOp is null)
            return false;

        foreach (var node in boundOp.DescendantsAndSelf())
        {
            var sym = CudaLoopIndexAnalysis.TryGetRootSymbol(node);
            if (sym is not null &&
                (mutatedSymbols.Contains(sym) || listMutatedTargets.Contains(sym, SymbolEqualityComparer.Default)))
            {
                name = sym.Name;
                if (firstMutationLineBySymbol.TryGetValue(sym, out var foundLine))
                    line = foundLine;
                return true;
            }

            if (node is IPropertyReferenceOperation prop &&
                (string.Equals(prop.Property.Name, "Length", StringComparison.Ordinal) ||
                 string.Equals(prop.Property.Name, "Count", StringComparison.Ordinal)))
            {
                var owner = CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance);
                if (owner is not null &&
                    (mutatedSymbols.Contains(owner) || listMutatedTargets.Contains(owner, SymbolEqualityComparer.Default)))
                {
                    name = prop.Syntax.ToString();
                    if (firstMutationLineBySymbol.TryGetValue(owner, out var foundLine))
                        line = foundLine;
                    return true;
                }
            }
        }

        return false;
    }

    private static bool IsExpressionInvariant(
        IOperation expr,
        ISymbol varSymbol,
        IReadOnlySet<ISymbol> mutatedSymbols,
        IReadOnlyList<ISymbol> listMutatedTargets)
    {
        foreach (var node in expr.DescendantsAndSelf())
        {
            if (node is IInvocationOperation inv && !CudaLoopBodyCollector.IsKnownPureMethod(inv.TargetMethod))
                return false;

            var sym = CudaLoopIndexAnalysis.TryGetRootSymbol(node);
            if (sym is null)
                continue;

            if (SymbolEqualityComparer.Default.Equals(sym, varSymbol) ||
                mutatedSymbols.Contains(sym) ||
                listMutatedTargets.Contains(sym, SymbolEqualityComparer.Default))
            {
                return false;
            }
        }

        return true;
    }

    private static ISymbol? ExtractBoundSourceSymbol(IOperation boundOp)
    {
        var unwrapped = CudaLoopIndexAnalysis.UnwrapConversion(boundOp);
        if (unwrapped is IPropertyReferenceOperation prop &&
            (string.Equals(prop.Property.Name, "Length", StringComparison.Ordinal) ||
             string.Equals(prop.Property.Name, "Count", StringComparison.Ordinal)))
        {
            return CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance);
        }

        return CudaLoopIndexAnalysis.TryGetRootSymbol(unwrapped);
    }

    private static (ISymbol? Symbol, int Line) ExtractForEachVariable(IForEachLoopOperation loop, int fallbackLine) =>
        loop.LoopControlVariable switch
        {
            IVariableDeclaratorOperation decl => (decl.Symbol, CudaLoopBodyCollector.GetLine(decl)),
            ILocalReferenceOperation local => (local.Local, CudaLoopBodyCollector.GetLine(local)),
            _ => (null, fallbackLine)
        };

    private static CudaLoopCollectionKind ClassifyCollection(ITypeSymbol? type)
    {
        if (type is null)
            return CudaLoopCollectionKind.Other;
        if (type is IArrayTypeSymbol)
            return CudaLoopCollectionKind.Array;
        if (type.SpecialType == SpecialType.System_String)
            return CudaLoopCollectionKind.String;
        if (type is INamedTypeSymbol named)
        {
            var ns = named.ContainingNamespace?.ToDisplayString();
            if (string.Equals(ns, "System", StringComparison.Ordinal))
            {
                if (string.Equals(named.Name, "Span", StringComparison.Ordinal))
                    return CudaLoopCollectionKind.Span;
                if (string.Equals(named.Name, "ReadOnlySpan", StringComparison.Ordinal))
                    return CudaLoopCollectionKind.ReadOnlySpan;
            }

            if (string.Equals(ns, "System.Collections.Generic", StringComparison.Ordinal))
            {
                if (string.Equals(named.Name, "List", StringComparison.Ordinal))
                    return CudaLoopCollectionKind.List;
                if (string.Equals(named.Name, "IReadOnlyList", StringComparison.Ordinal))
                    return CudaLoopCollectionKind.ReadOnlyList;
                if (string.Equals(named.Name, "IList", StringComparison.Ordinal))
                    return CudaLoopCollectionKind.IList;
            }
        }

        return CudaLoopCollectionKind.Other;
    }

    private static bool IsSupportedInductionType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_Int32 or SpecialType.System_Int64;

    private static ITypeSymbol? GetSymbolType(ISymbol? symbol) => symbol switch
    {
        ILocalSymbol local => local.Type,
        IParameterSymbol parameter => parameter.Type,
        IFieldSymbol field => field.Type,
        _ => null
    };

    private static CudaLoopInductionInfo NonCanonical(CudaLoopKind kind, int line) =>
        new(
            kind,
            IsCanonical: false,
            null,
            null,
            line,
            null,
            CudaLoopBoundKind.None,
            CudaLoopStepDirection.Unknown,
            null,
            null,
            null,
            null,
            null,
            null,
            HasUnitStep: false,
            HasInvariantBounds: false,
            HasInvariantStep: false,
            MutatesLimit: false,
            null,
            null,
            IsInductionVariableMutated: false,
            CudaLoopCollectionKind.None,
            null,
            null);
}
