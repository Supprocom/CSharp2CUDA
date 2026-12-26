using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal static class CudaLoopIndexAnalysis
{
    public static IOperation UnwrapConversion(IOperation operation)
    {
        var current = operation;
        while (current is IConversionOperation conversion)
            current = conversion.Operand;
        return current;
    }

    public static ISymbol? TryGetRootSymbol(IOperation? operation)
    {
        if (operation is null)
            return null;

        var current = UnwrapConversion(operation);
        return current switch
        {
            ILocalReferenceOperation local => local.Local,
            IParameterReferenceOperation parameter => parameter.Parameter,
            IFieldReferenceOperation field when field.Instance is null || field.Instance is IInstanceReferenceOperation => field.Field,
            IPropertyReferenceOperation prop when !prop.Property.IsIndexer &&
                (prop.Instance is null || prop.Instance is IInstanceReferenceOperation) => prop.Property,
            IInstanceReferenceOperation => null,
            _ => null
        };
    }

    public static bool TryGetConstantInt64(IOperation operation, out long value)
    {
        var unwrapped = UnwrapConversion(operation);
        if (unwrapped.ConstantValue.HasValue && unwrapped.ConstantValue.Value is { } constant)
        {
            switch (constant)
            {
                case sbyte v:
                    value = v;
                    return true;
                case byte v:
                    value = v;
                    return true;
                case short v:
                    value = v;
                    return true;
                case ushort v:
                    value = v;
                    return true;
                case int v:
                    value = v;
                    return true;
                case uint v:
                    value = v;
                    return true;
                case long v:
                    value = v;
                    return true;
                case ulong v when v <= long.MaxValue:
                    value = (long)v;
                    return true;
            }
        }

        value = 0;
        return false;
    }

    public static CudaLoopIndexExpression Classify(
        IOperation rawIndex,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlySet<ISymbol> mutatedInLoop)
    {
        var index = UnwrapConversion(rawIndex);
        var text = index.Syntax.ToString();

        if (TryGetConstantInt64(index, out var constant))
        {
            return new CudaLoopIndexExpression(
                CudaLoopIndexKind.Constant, null, 0, constant, null, null, constant, text, [], text);
        }

        if (TryClassifyRowMajor(index, currentInductionVar, outerInductionVars, out var rowMajor))
            return rowMajor;

        if (TryClassifyAffine(index, currentInductionVar, outerInductionVars, out var affine))
            return affine;

        var indirectSources = CollectIndirectSources(index, currentInductionVar, outerInductionVars, mutatedInLoop);
        if (!indirectSources.IsEmpty)
        {
            return new CudaLoopIndexExpression(
                CudaLoopIndexKind.Indirect, null, 0, 0, null, null, null, null, indirectSources, text);
        }

        if (IsInvariantExpression(index, currentInductionVar, outerInductionVars, mutatedInLoop))
        {
            var invSymbol = TryGetRootSymbol(index);
            return new CudaLoopIndexExpression(
                CudaLoopIndexKind.Invariant, invSymbol, 0, 0, null, null, null, invSymbol?.Name, [], text);
        }

        return new CudaLoopIndexExpression(
            CudaLoopIndexKind.Unknown, null, 0, 0, null, null, null, null, [], text);
    }

    public static bool AreProvablyIdentical(
        ImmutableArray<CudaLoopIndexExpression> left,
        ImmutableArray<CudaLoopIndexExpression> right)
    {
        if (left.Length != right.Length || left.Length == 0)
            return false;

        for (var i = 0; i < left.Length; i++)
        {
            if (!AreSingleIdentical(left[i], right[i]))
                return false;
        }

        return true;
    }

    public static bool IsWriteInjective(
        ImmutableArray<CudaLoopIndexExpression> indices,
        ISymbol? inductionVar,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar)
    {
        if (inductionVar is null || indices.Length == 0)
            return false;

        foreach (var index in indices)
        {
            if (index.Kind == CudaLoopIndexKind.Affine &&
                index.Multiplier != 0 &&
                SymbolEqualityComparer.Default.Equals(index.InductionVariable, inductionVar))
            {
                return true;
            }

            if (index.Kind == CudaLoopIndexKind.RowMajor &&
                IsRowMajorInjective(index, inductionVar, loopRangesByVar))
            {
                return true;
            }
        }

        return false;
    }

    public static bool IsPivotSliceRead(
        ImmutableArray<CudaLoopIndexExpression> writeIndices,
        ImmutableArray<CudaLoopIndexExpression> readIndices,
        ISymbol? inductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars)
    {
        if (inductionVar is null || writeIndices.Length < 2 || readIndices.Length != writeIndices.Length)
            return false;

        if (!writeIndices.Any(w => w.ReferencesVariable(inductionVar)))
            return false;

        var matchedSharedDim = false;
        var hasPivotDim = false;

        for (var d = 0; d < writeIndices.Length; d++)
        {
            var write = writeIndices[d];
            var read = readIndices[d];

            if (AreSingleIdentical(write, read))
            {
                matchedSharedDim = true;
                continue;
            }

            if (read.IsInvariantIn(inductionVar) && IsOuterOrInvariant(read, outerInductionVars))
            {
                hasPivotDim = true;
                continue;
            }

            return false;
        }

        return matchedSharedDim && hasPivotDim;
    }

    public static bool ReadsLaterStep(
        ImmutableArray<CudaLoopIndexExpression> firstWriteIndices,
        ImmutableArray<CudaLoopIndexExpression> secondReadIndices,
        ISymbol firstVar,
        ISymbol secondVar,
        CudaLoopStepDirection direction)
    {
        if (firstWriteIndices.Length != secondReadIndices.Length || firstWriteIndices.Length == 0)
            return true;

        var strictForward = false;
        for (var d = 0; d < firstWriteIndices.Length; d++)
        {
            var w = firstWriteIndices[d];
            var r = secondReadIndices[d];
            if (w.Kind != CudaLoopIndexKind.Affine || r.Kind != CudaLoopIndexKind.Affine ||
                !SymbolEqualityComparer.Default.Equals(w.InductionVariable, firstVar) ||
                !SymbolEqualityComparer.Default.Equals(r.InductionVariable, secondVar) ||
                w.Multiplier != r.Multiplier || w.Multiplier == 0)
            {
                return true;
            }

            var delta = r.Offset - w.Offset;
            if (delta == 0)
                continue;

            var readsAhead = direction == CudaLoopStepDirection.Descending
                ? delta * w.Multiplier < 0
                : delta * w.Multiplier > 0;
            if (readsAhead)
                strictForward = true;
        }

        return strictForward;
    }

    public static bool ReadsEarlierStep(
        ImmutableArray<CudaLoopIndexExpression> firstReadIndices,
        ImmutableArray<CudaLoopIndexExpression> secondWriteIndices,
        ISymbol firstVar,
        ISymbol secondVar,
        CudaLoopStepDirection direction)
    {
        if (firstReadIndices.Length != secondWriteIndices.Length || firstReadIndices.Length == 0)
            return true;

        var strictBackward = false;
        for (var d = 0; d < firstReadIndices.Length; d++)
        {
            var r = firstReadIndices[d];
            var w = secondWriteIndices[d];
            if (w.Kind != CudaLoopIndexKind.Affine || r.Kind != CudaLoopIndexKind.Affine ||
                !SymbolEqualityComparer.Default.Equals(r.InductionVariable, firstVar) ||
                !SymbolEqualityComparer.Default.Equals(w.InductionVariable, secondVar) ||
                w.Multiplier != r.Multiplier || w.Multiplier == 0)
            {
                return true;
            }

            var delta = r.Offset - w.Offset;
            if (delta == 0)
                continue;

            var readsBehind = direction == CudaLoopStepDirection.Descending
                ? delta * w.Multiplier > 0
                : delta * w.Multiplier < 0;
            if (readsBehind)
                strictBackward = true;
        }

        return strictBackward;
    }

    public static bool HasDifferentFusionOffset(
        ImmutableArray<CudaLoopIndexExpression> firstWriteIndices,
        ImmutableArray<CudaLoopIndexExpression> secondWriteIndices,
        ISymbol firstVar,
        ISymbol secondVar)
    {
        if (firstWriteIndices.Length != secondWriteIndices.Length || firstWriteIndices.Length == 0)
            return true;

        for (var d = 0; d < firstWriteIndices.Length; d++)
        {
            var w1 = firstWriteIndices[d];
            var w2 = secondWriteIndices[d];
            if (w1.Kind != CudaLoopIndexKind.Affine || w2.Kind != CudaLoopIndexKind.Affine ||
                !SymbolEqualityComparer.Default.Equals(w1.InductionVariable, firstVar) ||
                !SymbolEqualityComparer.Default.Equals(w2.InductionVariable, secondVar) ||
                w1.Multiplier != w2.Multiplier || w1.Multiplier == 0 ||
                w1.Offset != w2.Offset)
            {
                return true;
            }
        }

        return false;
    }

    private static bool AreSingleIdentical(CudaLoopIndexExpression a, CudaLoopIndexExpression b)
    {
        if (a.Kind != b.Kind)
            return false;

        return a.Kind switch
        {
            CudaLoopIndexKind.Constant => a.ConstantValue == b.ConstantValue,
            CudaLoopIndexKind.Invariant => a.InvariantKey is not null &&
                string.Equals(a.InvariantKey, b.InvariantKey, StringComparison.Ordinal) &&
                (a.InductionVariable is null || SymbolEqualityComparer.Default.Equals(a.InductionVariable, b.InductionVariable)),
            CudaLoopIndexKind.Affine => SymbolEqualityComparer.Default.Equals(a.InductionVariable, b.InductionVariable) &&
                a.Multiplier == b.Multiplier &&
                a.Offset == b.Offset,
            CudaLoopIndexKind.RowMajor => SymbolEqualityComparer.Default.Equals(a.InductionVariable, b.InductionVariable) &&
                SymbolEqualityComparer.Default.Equals(a.SecondaryVariable, b.SecondaryVariable) &&
                SymbolEqualityComparer.Default.Equals(a.StrideSymbol, b.StrideSymbol) &&
                a.Offset == b.Offset,
            _ => false
        };
    }

    private static bool IsRowMajorInjective(
        CudaLoopIndexExpression index,
        ISymbol inductionVar,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar)
    {
        if (index.InductionVariable is null || index.SecondaryVariable is null || index.StrideSymbol is null)
            return false;

        if (!loopRangesByVar.TryGetValue(index.InductionVariable, out var outerRange) ||
            !loopRangesByVar.TryGetValue(index.SecondaryVariable, out var innerRange))
        {
            return false;
        }

        if (!IsZeroBasedExclusiveUnitRange(outerRange) || !IsZeroBasedExclusiveUnitRange(innerRange))
            return false;

        if (!SymbolEqualityComparer.Default.Equals(innerRange.BoundSymbol, index.StrideSymbol))
            return false;

        var overflowSafe = index.IsWide64Bit ||
            SymbolEqualityComparer.Default.Equals(outerRange.BoundSymbol, index.StrideSymbol);
        if (!overflowSafe)
            return false;

        return SymbolEqualityComparer.Default.Equals(index.SecondaryVariable, inductionVar) ||
            SymbolEqualityComparer.Default.Equals(index.InductionVariable, inductionVar);
    }

    private static bool IsZeroBasedExclusiveUnitRange(CudaLoopRangeInfo range) =>
        range.StartConstant == 0 &&
        range.BoundKind == CudaLoopBoundKind.LessThan &&
        range.StepConstant == 1;

    private static bool IsOuterOrInvariant(
        CudaLoopIndexExpression read,
        IReadOnlyCollection<ISymbol> outerInductionVars) =>
        read.Kind is CudaLoopIndexKind.Constant or CudaLoopIndexKind.Invariant ||
        (read.Kind == CudaLoopIndexKind.Affine &&
         read.InductionVariable is not null &&
         outerInductionVars.Contains(read.InductionVariable, SymbolEqualityComparer.Default));

    private static bool TryClassifyRowMajor(
        IOperation index,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        out CudaLoopIndexExpression result)
    {
        result = null!;
        if (index is not IBinaryOperation { OperatorKind: BinaryOperatorKind.Add } add)
            return false;

        var left = UnwrapConversion(add.LeftOperand);
        var right = UnwrapConversion(add.RightOperand);
        if (TryMatchRowMajorOrder(left, right, index.Syntax.ToString(), currentInductionVar, outerInductionVars, out result))
            return true;
        return TryMatchRowMajorOrder(right, left, index.Syntax.ToString(), currentInductionVar, outerInductionVars, out result);
    }

    private static bool TryMatchRowMajorOrder(
        IOperation mulCandidate,
        IOperation addendCandidate,
        string text,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        out CudaLoopIndexExpression result)
    {
        result = null!;
        if (mulCandidate is not IBinaryOperation { OperatorKind: BinaryOperatorKind.Multiply } mul)
            return false;

        var addendSymbol = TryGetRootSymbol(addendCandidate);
        if (addendSymbol is null || !IsKnownInductionVar(addendSymbol, currentInductionVar, outerInductionVars))
            return false;

        var mLeft = TryGetRootSymbol(mul.LeftOperand);
        var mRight = TryGetRootSymbol(mul.RightOperand);
        if (mLeft is null || mRight is null)
            return false;

        ISymbol? rowVar = null;
        ISymbol? stride = null;
        if (IsKnownInductionVar(mLeft, currentInductionVar, outerInductionVars) && !IsKnownInductionVar(mRight, currentInductionVar, outerInductionVars))
        {
            rowVar = mLeft;
            stride = mRight;
        }
        else if (IsKnownInductionVar(mRight, currentInductionVar, outerInductionVars) && !IsKnownInductionVar(mLeft, currentInductionVar, outerInductionVars))
        {
            rowVar = mRight;
            stride = mLeft;
        }

        if (rowVar is null || stride is null || SymbolEqualityComparer.Default.Equals(rowVar, addendSymbol))
            return false;

        var isWide64 = mul.Type?.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64;
        result = new CudaLoopIndexExpression(
            CudaLoopIndexKind.RowMajor, rowVar, 1, 0, addendSymbol, stride, null, null, [], text, isWide64);
        return true;
    }

    private static bool TryClassifyAffine(
        IOperation index,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        out CudaLoopIndexExpression result)
    {
        result = null!;
        var symbol = TryGetRootSymbol(index);
        if (symbol is not null && IsKnownInductionVar(symbol, currentInductionVar, outerInductionVars))
        {
            result = new CudaLoopIndexExpression(
                CudaLoopIndexKind.Affine, symbol, 1, 0, null, null, null, null, [], index.Syntax.ToString());
            return true;
        }

        if (index is not IBinaryOperation binary)
            return false;

        return binary.OperatorKind switch
        {
            BinaryOperatorKind.Add => TryAffineAddSub(binary, 1, currentInductionVar, outerInductionVars, out result),
            BinaryOperatorKind.Subtract => TryAffineAddSub(binary, -1, currentInductionVar, outerInductionVars, out result),
            BinaryOperatorKind.Multiply => TryAffineMul(binary, currentInductionVar, outerInductionVars, out result),
            _ => false
        };
    }

    private static bool TryAffineAddSub(
        IBinaryOperation binary,
        long rightSign,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        out CudaLoopIndexExpression result)
    {
        result = null!;
        if (TryGetConstantInt64(binary.RightOperand, out var rightConst) &&
            TryClassifyAffine(UnwrapConversion(binary.LeftOperand), currentInductionVar, outerInductionVars, out var leftAffine))
        {
            var offset = leftAffine.Offset + (rightSign * rightConst);
            result = leftAffine with { Offset = offset, Text = binary.Syntax.ToString() };
            return true;
        }

        if (rightSign == 1 &&
            TryGetConstantInt64(binary.LeftOperand, out var leftConst) &&
            TryClassifyAffine(UnwrapConversion(binary.RightOperand), currentInductionVar, outerInductionVars, out var rightAffine))
        {
            var offset = rightAffine.Offset + leftConst;
            result = rightAffine with { Offset = offset, Text = binary.Syntax.ToString() };
            return true;
        }

        return false;
    }

    private static bool TryAffineMul(
        IBinaryOperation binary,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        out CudaLoopIndexExpression result)
    {
        result = null!;
        if (TryGetConstantInt64(binary.RightOperand, out var rightConst) &&
            TryClassifyAffine(UnwrapConversion(binary.LeftOperand), currentInductionVar, outerInductionVars, out var leftAffine))
        {
            result = leftAffine with
            {
                Multiplier = leftAffine.Multiplier * rightConst,
                Offset = leftAffine.Offset * rightConst,
                Text = binary.Syntax.ToString()
            };
            return true;
        }

        if (TryGetConstantInt64(binary.LeftOperand, out var leftConst) &&
            TryClassifyAffine(UnwrapConversion(binary.RightOperand), currentInductionVar, outerInductionVars, out var rightAffine))
        {
            result = rightAffine with
            {
                Multiplier = rightAffine.Multiplier * leftConst,
                Offset = rightAffine.Offset * leftConst,
                Text = binary.Syntax.ToString()
            };
            return true;
        }

        return false;
    }

    private static bool IsKnownInductionVar(
        ISymbol symbol,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars) =>
        SymbolEqualityComparer.Default.Equals(symbol, currentInductionVar) ||
        outerInductionVars.Contains(symbol, SymbolEqualityComparer.Default);

    private static ImmutableArray<ISymbol> CollectIndirectSources(
        IOperation root,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlySet<ISymbol> mutatedInLoop)
    {
        var sources = ImmutableArray.CreateBuilder<ISymbol>();
        foreach (var node in root.DescendantsAndSelf())
        {
            ISymbol? source = node switch
            {
                IArrayElementReferenceOperation arr => TryGetRootSymbol(arr.ArrayReference),
                IPropertyReferenceOperation prop when prop.Property.IsIndexer => TryGetRootSymbol(prop.Instance),
                IInvocationOperation inv when !IsPureIndexMethod(inv.TargetMethod) => inv.TargetMethod,
                _ => null
            };
            if (source is not null)
            {
                AddUnique(sources, source);
                continue;
            }

            if (node is ILocalReferenceOperation or IParameterReferenceOperation)
            {
                var sym = TryGetRootSymbol(node);
                if (sym is not null &&
                    !IsKnownInductionVar(sym, currentInductionVar, outerInductionVars) &&
                    mutatedInLoop.Contains(sym))
                {
                    AddUnique(sources, sym);
                }
            }
        }

        return sources.ToImmutable();
    }

    private static bool IsInvariantExpression(
        IOperation root,
        ISymbol? currentInductionVar,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlySet<ISymbol> mutatedInLoop)
    {
        foreach (var node in root.DescendantsAndSelf())
        {
            if (node is IInvocationOperation inv && !IsPureIndexMethod(inv.TargetMethod))
                return false;

            if (node is IArrayElementReferenceOperation)
                return false;

            if (node is IPropertyReferenceOperation prop && prop.Property.IsIndexer)
                return false;

            var symbol = TryGetRootSymbol(node);
            if (symbol is null)
                continue;

            if (IsKnownInductionVar(symbol, currentInductionVar, outerInductionVars))
                return false;

            if (mutatedInLoop.Contains(symbol))
                return false;
        }

        return true;
    }

    private static bool IsPureIndexMethod(IMethodSymbol method) =>
        method.ContainingType?.SpecialType == SpecialType.System_Array &&
        string.Equals(method.Name, "GetLength", StringComparison.Ordinal);

    private static void AddUnique(ImmutableArray<ISymbol>.Builder builder, ISymbol symbol)
    {
        foreach (var existing in builder)
        {
            if (SymbolEqualityComparer.Default.Equals(existing, symbol))
                return;
        }

        builder.Add(symbol);
    }
}
