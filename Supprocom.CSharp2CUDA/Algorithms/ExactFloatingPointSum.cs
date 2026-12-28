using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Algorithms;

/// <summary>
/// Self-contained, exact sequential IEEE 754 floating-point reduction algorithms for
/// <see cref="double"/> (53-bit significand) and <see cref="float"/> (24-bit significand).
/// </summary>
/// <remarks>
/// <para>
/// Every parallel piece summarizes its effect on a running sum inside one fixed binary
/// exponent binade <c>[2^e, 2^(e+1))</c> (or <c>[2^(-1074), 2^(-1021))</c> for <see cref="double"/>
/// and <c>[2^(-149), 2^(-125))</c> for <see cref="float"/> at the minimum normal exponent, where
/// the spacing does not halve below the smallest normal value).
/// </para>
/// <para>
/// Proof of exactness (IEEE 754 binary round-to-nearest, ties-to-even):
/// </para>
/// <list type="number">
/// <item>
/// For fixed sign <c>sigma in {+1, -1}</c> and exponent <c>e</c>, let
/// <c>u = 2^(e - (p - 1))</c> (<c>p = 53</c> for <see cref="double"/>, <c>p = 24</c> for
/// <see cref="float"/>). Every representable value in the binade is <c>sigma * k * u</c> for an
/// integer <c>k in [L, H]</c>, where <c>H = 2^p - 1</c> and <c>L = 2^(p - 1)</c> for
/// <c>e &gt; e_min</c> (or <c>L = 1</c> for <c>e == e_min</c>). The significand LSB is
/// <c>k &amp; 1</c>.
/// </item>
/// <item>
/// For any finite addend <c>x</c> with <c>0 &lt; |x| &lt; 2^e</c>, let
/// <c>a = |x| / u = |x| * 2^(p - 1 - e)</c>. Because <c>2^(p - 1 - e)</c> is an exact power of
/// two (computed as two exact normal power-of-two multiplies when <c>p - 1 - e &gt; e_max</c>),
/// <c>a</c> is exact for all <c>a &gt;= 0.5</c> and preserves ordering relative to <c>0.5</c>
/// when <c>a &lt; 0.5</c>. With <c>a &gt;= 0</c>, <c>q = Floor(a)</c> is an exact integer in
/// <c>[0, 2^(p - 1) - 1]</c>, and <c>f = a - q</c> in <c>[0, 1)</c> is exact (trivially for
/// <c>a &lt; 1</c>, and by Sterbenz's Lemma for <c>a &gt;= 1</c>). Negative <c>t - Floor(t)</c>
/// is never evaluated because negative values near zero round when subtracting <c>-1</c>.
/// </item>
/// <item>
/// Let <c>t = (sigma * x) / u</c>. For <c>m = k + d</c> in <c>[L, H]</c>, the unrounded value
/// <c>m + t</c> stays strictly below <c>H + 0.5</c> (so rounding cannot reach <c>2^(e+1)</c> or
/// infinity) iff <c>m + upNeed &lt;= H</c> where <c>upNeed = (f &gt;= 0.5) ? q + 1 : q</c> for
/// <c>t &gt; 0</c>, and stays at or above <c>L</c> (so rounding never drops into the lower binade
/// with spacing <c>u / 2</c> or reaches zero) if <c>m - downNeed &gt;= L</c> (a sufficient
/// condition; values slightly below <c>L</c> within rounding distance fall back safely) where
/// <c>downNeed = (f &gt; 0) ? q + 1 : q</c> for <c>t &lt; 0</c>.
/// </item>
/// <item>
/// When those bounds hold at every step, the rounded integer step depends only on
/// <c>m &amp; 1</c> (since <c>m + q</c> and <c>m - q</c> have the same parity):
/// move magnitude by <c>q + 1</c> when <c>f &gt; 0.5</c> or when <c>f == 0.5</c> and
/// <c>(m + q)</c> is odd; otherwise move magnitude by <c>q</c>; then reapply the sign of
/// <c>t</c>. Because <c>H - L &lt; 2^p</c> and <c>upNeed, downNeed &lt;= 2^(p - 1)</c>,
/// signed deltas fit in <see cref="long"/> (<see cref="double"/>, headroom &gt; 2^9) and
/// <see cref="int"/> (<see cref="float"/>, headroom &gt; 2^6) with no possibility of overflow.
/// Any non-finite value or <c>|x| &gt;= 2^e</c> immediately marks the piece invalid for scalar
/// fallback without adding it to any total.
/// </item>
/// <item>
/// Zero addends (<c>+0.0</c>, <c>-0.0</c>) leave any nonzero <c>s</c> unchanged with its sign
/// preserved. Rules reject zero, infinite, and NaN starting sums so signed-zero, infinity, and
/// NaN semantics always match sequential IEEE 754 addition.
/// </item>
/// </list>
/// </remarks>
internal static class ExactFloatingPointSum
{
    internal const int DefaultPieceSize = 1024;
    internal const int DefaultMinSubPieceSize = 16;

    private const int DoublePrecision = 53;
    private const int DoubleExponentBias = 1023;
    private const int DoubleMinExponent = -1022;
    private const int DoubleMaxExponent = 1023;
    private const int DoubleScaleShift = DoublePrecision - 1; // 52
    private const int DoubleSingleStepMinExponent = DoubleScaleShift - DoubleMaxExponent; // -971
    private const long DoubleImplicitBit = 1L << DoubleScaleShift;
    private const long DoubleMaxSignificand = (1L << DoublePrecision) - 1L;
    private const ulong DoubleSignMask = 0x8000_0000_0000_0000UL;
    private const ulong DoubleInfinityBits = 0x7FF0_0000_0000_0000UL;
    private const ulong DoubleFractionMask = 0x000F_FFFF_FFFF_FFFFUL;

    private const int SinglePrecision = 24;
    private const int SingleExponentBias = 127;
    private const int SingleMinExponent = -126;
    private const int SingleMaxExponent = 127;
    private const int SingleScaleShift = SinglePrecision - 1; // 23
    private const int SingleSingleStepMinExponent = SingleScaleShift - SingleMaxExponent; // -104
    private const int SingleImplicitBit = 1 << SingleScaleShift;
    private const int SingleMaxSignificand = (1 << SinglePrecision) - 1;
    private const uint SingleSignMask = 0x8000_0000U;
    private const uint SingleInfinityBits = 0x7F80_0000U;
    private const uint SingleFractionMask = 0x007F_FFFFU;

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct DoubleRule(
        bool Negative,
        int Exponent,
        bool EvenValid,
        long EvenDelta,
        long EvenMinDelta,
        long EvenMaxDelta,
        bool OddValid,
        long OddDelta,
        long OddMinDelta,
        long OddMaxDelta)
    {
        internal bool HasAnyValidTrack => EvenValid || OddValid;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct SingleRule(
        bool Negative,
        int Exponent,
        bool EvenValid,
        int EvenDelta,
        int EvenMinDelta,
        int EvenMaxDelta,
        bool OddValid,
        int OddDelta,
        int OddMinDelta,
        int OddMaxDelta)
    {
        internal bool HasAnyValidTrack => EvenValid || OddValid;
    }

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct DoubleSumResult(
        double Value,
        int PieceCount,
        int AppliedSubPieceCount,
        int FallbackSubPieceCount,
        int RuleAppliedElementCount,
        int ScalarFallbackElementCount);

    [StructLayout(LayoutKind.Sequential)]
    internal readonly record struct SingleSumResult(
        float Value,
        int PieceCount,
        int AppliedSubPieceCount,
        int FallbackSubPieceCount,
        int RuleAppliedElementCount,
        int ScalarFallbackElementCount);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct DoubleSubPiece(int Start, int End, DoubleRule Rule);

    [StructLayout(LayoutKind.Sequential)]
    private readonly record struct SingleSubPiece(int Start, int End, SingleRule Rule);

    internal static DoubleRule CreateDoubleRule(double near) =>
        TryGetBinadeDouble(near, out bool negative, out int exponent)
            ? CreateDoubleRuleForBinade(negative, exponent)
            : default;

    private static DoubleRule CreateDoubleRuleForBinade(bool negative, int exponent) =>
        new(
            negative,
            exponent,
            EvenValid: true,
            EvenDelta: 0L,
            EvenMinDelta: 0L,
            EvenMaxDelta: 0L,
            OddValid: true,
            OddDelta: 0L,
            OddMinDelta: 0L,
            OddMaxDelta: 0L);

    internal static DoubleRule ThenDouble(DoubleRule rule, double value)
    {
        if (!rule.HasAnyValidTrack)
        {
            return rule;
        }

        double absValue = Math.Abs(value);
        if (!double.IsFinite(absValue))
        {
            return InvalidDoubleRule(rule);
        }

        if (absValue == 0.0)
        {
            return rule;
        }

        if (absValue >= PowerOfTwoDouble(rule.Exponent))
        {
            return InvalidDoubleRule(rule);
        }

        bool increaseMagnitude = rule.Negative ? value < 0.0 : value > 0.0;
        ComputeDoubleStep(absValue, rule.Exponent, increaseMagnitude, out long dEven, out long dOdd, out long upNeed, out long downNeed);
        return ApplyDoubleStep(rule, increaseMagnitude, dEven, dOdd, upNeed, downNeed);
    }

    private static DoubleRule ApplyDoubleStep(
        DoubleRule rule,
        bool increaseMagnitude,
        long dEven,
        long dOdd,
        long upNeed,
        long downNeed)
    {
        long minSignificand = GetMinSignificandDouble(rule.Exponent);
        bool evenValid = UpdateDoubleTrack(
            rule.EvenValid,
            rule.EvenDelta,
            rule.EvenMinDelta,
            rule.EvenMaxDelta,
            parity: 0L,
            increaseMagnitude,
            dEven,
            dOdd,
            upNeed,
            downNeed,
            minSignificand,
            out long evenDelta,
            out long evenMin,
            out long evenMax);
        bool oddValid = UpdateDoubleTrack(
            rule.OddValid,
            rule.OddDelta,
            rule.OddMinDelta,
            rule.OddMaxDelta,
            parity: 1L,
            increaseMagnitude,
            dEven,
            dOdd,
            upNeed,
            downNeed,
            minSignificand,
            out long oddDelta,
            out long oddMin,
            out long oddMax);
        return new DoubleRule(
            rule.Negative,
            rule.Exponent,
            evenValid,
            evenDelta,
            evenMin,
            evenMax,
            oddValid,
            oddDelta,
            oddMin,
            oddMax);
    }

    internal static DoubleRule CombineDouble(DoubleRule first, DoubleRule second)
    {
        if (!first.HasAnyValidTrack ||
            !second.HasAnyValidTrack ||
            first.Negative != second.Negative ||
            first.Exponent != second.Exponent)
        {
            return InvalidDoubleRule(first);
        }

        long minSignificand = GetMinSignificandDouble(first.Exponent);
        bool evenValid = TryCombineDoubleTrack(
            first.EvenValid,
            first.EvenDelta,
            first.EvenMinDelta,
            first.EvenMaxDelta,
            parity: 0L,
            second,
            minSignificand,
            out long evenDelta,
            out long evenMin,
            out long evenMax);
        bool oddValid = TryCombineDoubleTrack(
            first.OddValid,
            first.OddDelta,
            first.OddMinDelta,
            first.OddMaxDelta,
            parity: 1L,
            second,
            minSignificand,
            out long oddDelta,
            out long oddMin,
            out long oddMax);

        return new DoubleRule(
            first.Negative,
            first.Exponent,
            evenValid,
            evenDelta,
            evenMin,
            evenMax,
            oddValid,
            oddDelta,
            oddMin,
            oddMax);
    }

    internal static bool TryApplyDouble(DoubleRule rule, ref double sum)
    {
        if (!rule.HasAnyValidTrack ||
            !TryGetBinadeDouble(sum, out bool negative, out int exponent) ||
            negative != rule.Negative ||
            exponent != rule.Exponent)
        {
            return false;
        }

        long significand = ExtractSignificandDouble(sum);
        bool isOdd = (significand & 1L) != 0;
        bool trackValid = isOdd ? rule.OddValid : rule.EvenValid;
        if (!trackValid)
        {
            return false;
        }

        long delta = isOdd ? rule.OddDelta : rule.EvenDelta;
        long minDelta = isOdd ? rule.OddMinDelta : rule.EvenMinDelta;
        long maxDelta = isOdd ? rule.OddMaxDelta : rule.EvenMaxDelta;
        long minSignificand = GetMinSignificandDouble(exponent);
        if (minDelta < minSignificand - significand || maxDelta > DoubleMaxSignificand - significand)
        {
            return false;
        }

        sum = ReconstructDouble(negative, exponent, significand + delta);
        return true;
    }

    internal static SingleRule CreateSingleRule(float near) =>
        TryGetBinadeSingle(near, out bool negative, out int exponent)
            ? CreateSingleRuleForBinade(negative, exponent)
            : default;

    private static SingleRule CreateSingleRuleForBinade(bool negative, int exponent) =>
        new(
            negative,
            exponent,
            EvenValid: true,
            EvenDelta: 0,
            EvenMinDelta: 0,
            EvenMaxDelta: 0,
            OddValid: true,
            OddDelta: 0,
            OddMinDelta: 0,
            OddMaxDelta: 0);

    internal static SingleRule ThenSingle(SingleRule rule, float value)
    {
        if (!rule.HasAnyValidTrack)
        {
            return rule;
        }

        float absValue = MathF.Abs(value);
        if (!float.IsFinite(absValue))
        {
            return InvalidSingleRule(rule);
        }

        if (absValue == 0.0f)
        {
            return rule;
        }

        if (absValue >= PowerOfTwoSingle(rule.Exponent))
        {
            return InvalidSingleRule(rule);
        }

        bool increaseMagnitude = rule.Negative ? value < 0.0f : value > 0.0f;
        ComputeSingleStep(absValue, rule.Exponent, increaseMagnitude, out int dEven, out int dOdd, out int upNeed, out int downNeed);
        return ApplySingleStep(rule, increaseMagnitude, dEven, dOdd, upNeed, downNeed);
    }

    private static SingleRule ApplySingleStep(
        SingleRule rule,
        bool increaseMagnitude,
        int dEven,
        int dOdd,
        int upNeed,
        int downNeed)
    {
        int minSignificand = GetMinSignificandSingle(rule.Exponent);
        bool evenValid = UpdateSingleTrack(
            rule.EvenValid,
            rule.EvenDelta,
            rule.EvenMinDelta,
            rule.EvenMaxDelta,
            parity: 0,
            increaseMagnitude,
            dEven,
            dOdd,
            upNeed,
            downNeed,
            minSignificand,
            out int evenDelta,
            out int evenMin,
            out int evenMax);
        bool oddValid = UpdateSingleTrack(
            rule.OddValid,
            rule.OddDelta,
            rule.OddMinDelta,
            rule.OddMaxDelta,
            parity: 1,
            increaseMagnitude,
            dEven,
            dOdd,
            upNeed,
            downNeed,
            minSignificand,
            out int oddDelta,
            out int oddMin,
            out int oddMax);
        return new SingleRule(
            rule.Negative,
            rule.Exponent,
            evenValid,
            evenDelta,
            evenMin,
            evenMax,
            oddValid,
            oddDelta,
            oddMin,
            oddMax);
    }

    internal static SingleRule CombineSingle(SingleRule first, SingleRule second)
    {
        if (!first.HasAnyValidTrack ||
            !second.HasAnyValidTrack ||
            first.Negative != second.Negative ||
            first.Exponent != second.Exponent)
        {
            return InvalidSingleRule(first);
        }

        int minSignificand = GetMinSignificandSingle(first.Exponent);
        bool evenValid = TryCombineSingleTrack(
            first.EvenValid,
            first.EvenDelta,
            first.EvenMinDelta,
            first.EvenMaxDelta,
            parity: 0,
            second,
            minSignificand,
            out int evenDelta,
            out int evenMin,
            out int evenMax);
        bool oddValid = TryCombineSingleTrack(
            first.OddValid,
            first.OddDelta,
            first.OddMinDelta,
            first.OddMaxDelta,
            parity: 1,
            second,
            minSignificand,
            out int oddDelta,
            out int oddMin,
            out int oddMax);

        return new SingleRule(
            first.Negative,
            first.Exponent,
            evenValid,
            evenDelta,
            evenMin,
            evenMax,
            oddValid,
            oddDelta,
            oddMin,
            oddMax);
    }

    internal static bool TryApplySingle(SingleRule rule, ref float sum)
    {
        if (!rule.HasAnyValidTrack ||
            !TryGetBinadeSingle(sum, out bool negative, out int exponent) ||
            negative != rule.Negative ||
            exponent != rule.Exponent)
        {
            return false;
        }

        int significand = ExtractSignificandSingle(sum);
        bool isOdd = (significand & 1) != 0;
        bool trackValid = isOdd ? rule.OddValid : rule.EvenValid;
        if (!trackValid)
        {
            return false;
        }

        int delta = isOdd ? rule.OddDelta : rule.EvenDelta;
        int minDelta = isOdd ? rule.OddMinDelta : rule.EvenMinDelta;
        int maxDelta = isOdd ? rule.OddMaxDelta : rule.EvenMaxDelta;
        int minSignificand = GetMinSignificandSingle(exponent);
        if (minDelta < minSignificand - significand || maxDelta > SingleMaxSignificand - significand)
        {
            return false;
        }

        sum = ReconstructSingle(negative, exponent, significand + delta);
        return true;
    }

    internal static DoubleSumResult SumDouble(
        ReadOnlySpan<double> values,
        double initialSum = 0.0,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        ValidatePieceParameters(pieceSize, minSubPieceSize);
        if (values.IsEmpty)
        {
            return new DoubleSumResult(initialSum, 0, 0, 0, 0, 0);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        DoubleSubPiece[] subPieces = BuildDoubleSubPiecePlan(
            values,
            initialSum,
            pieceSize,
            pieceCount,
            adaptiveSubPieces,
            minSubPieceSize,
            out int subPieceCount);

        double sum = initialSum;
        int appliedSubPieces = 0;
        int fallbackSubPieces = 0;
        int appliedElements = 0;
        int fallbackElements = 0;
        foreach (ref DoubleSubPiece subPiece in subPieces.AsSpan(0, subPieceCount))
        {
            int length = subPiece.End - subPiece.Start;
            if (TryApplyDouble(subPiece.Rule, ref sum))
            {
                appliedSubPieces++;
                appliedElements += length;
            }
            else
            {
                foreach (ref readonly double value in values[subPiece.Start..subPiece.End])
                {
                    sum += value;
                }

                fallbackSubPieces++;
                fallbackElements += length;
            }
        }

        return new DoubleSumResult(
            sum,
            pieceCount,
            appliedSubPieces,
            fallbackSubPieces,
            appliedElements,
            fallbackElements);
    }

    internal static SingleSumResult SumFloat(
        ReadOnlySpan<float> values,
        float initialSum = 0.0f,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        ValidatePieceParameters(pieceSize, minSubPieceSize);
        if (values.IsEmpty)
        {
            return new SingleSumResult(initialSum, 0, 0, 0, 0, 0);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        SingleSubPiece[] subPieces = BuildSingleSubPiecePlan(
            values,
            initialSum,
            pieceSize,
            pieceCount,
            adaptiveSubPieces,
            minSubPieceSize,
            out int subPieceCount);

        float sum = initialSum;
        int appliedSubPieces = 0;
        int fallbackSubPieces = 0;
        int appliedElements = 0;
        int fallbackElements = 0;
        foreach (ref SingleSubPiece subPiece in subPieces.AsSpan(0, subPieceCount))
        {
            int length = subPiece.End - subPiece.Start;
            if (TryApplySingle(subPiece.Rule, ref sum))
            {
                appliedSubPieces++;
                appliedElements += length;
            }
            else
            {
                foreach (ref readonly float value in values[subPiece.Start..subPiece.End])
                {
                    sum += value;
                }

                fallbackSubPieces++;
                fallbackElements += length;
            }
        }

        return new SingleSumResult(
            sum,
            pieceCount,
            appliedSubPieces,
            fallbackSubPieces,
            appliedElements,
            fallbackElements);
    }

    internal static DoubleSumResult PrefixSumDouble(
        ReadOnlySpan<double> values,
        Span<double> output,
        double initialSum = 0.0,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        ValidatePieceParameters(pieceSize, minSubPieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return new DoubleSumResult(initialSum, 0, 0, 0, 0, 0);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        DoubleSubPiece[] subPieces = BuildDoubleSubPiecePlan(
            values,
            initialSum,
            pieceSize,
            pieceCount,
            adaptiveSubPieces,
            minSubPieceSize,
            out int subPieceCount);

        // Phase 2: resolve exact starting sum for each sub-piece in C#'s order.
        double[] subPieceStarts = new double[subPieceCount];
        bool[] subPieceApplied = new bool[subPieceCount];
        DoubleSumResult result = ResolveDoublePrefixStarts(
            values,
            output,
            subPieces,
            subPieceCount,
            pieceCount,
            initialSum,
            subPieceStarts,
            subPieceApplied);

        // Phase 3: all accepted sub-pieces emit their running totals independently from their exact starts.
        FillAppliedDoublePrefixPieces(values, output, subPieces, subPieceCount, subPieceStarts, subPieceApplied);
        return result;
    }

    internal static SingleSumResult PrefixSumFloat(
        ReadOnlySpan<float> values,
        Span<float> output,
        float initialSum = 0.0f,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        ValidatePieceParameters(pieceSize, minSubPieceSize);
        if (output.Length != values.Length)
        {
            throw new ArgumentException("Output span length must match input span length.", nameof(output));
        }

        if (values.Overlaps(output, out int overlapOffset) && overlapOffset != 0)
        {
            throw new ArgumentException("Output span must not partially overlap input span.", nameof(output));
        }

        if (values.IsEmpty)
        {
            return new SingleSumResult(initialSum, 0, 0, 0, 0, 0);
        }

        int pieceCount = 1 + ((values.Length - 1) / pieceSize);
        SingleSubPiece[] subPieces = BuildSingleSubPiecePlan(
            values,
            initialSum,
            pieceSize,
            pieceCount,
            adaptiveSubPieces,
            minSubPieceSize,
            out int subPieceCount);

        // Phase 2: resolve exact starting sum for each sub-piece in C#'s order.
        float[] subPieceStarts = new float[subPieceCount];
        bool[] subPieceApplied = new bool[subPieceCount];
        SingleSumResult result = ResolveSinglePrefixStarts(
            values,
            output,
            subPieces,
            subPieceCount,
            pieceCount,
            initialSum,
            subPieceStarts,
            subPieceApplied);

        // Phase 3: all accepted sub-pieces emit their running totals independently from their exact starts.
        FillAppliedSinglePrefixPieces(values, output, subPieces, subPieceCount, subPieceStarts, subPieceApplied);
        return result;
    }

    internal static DoubleSumResult AverageDouble(
        ReadOnlySpan<double> values,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        DoubleSumResult sumResult = SumDouble(values, 0.0, pieceSize, adaptiveSubPieces, minSubPieceSize);
        return sumResult with { Value = sumResult.Value / (double)values.Length };
    }

    internal static SingleSumResult AverageFloat(
        ReadOnlySpan<float> values,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        SingleSumResult sumResult = SumFloat(values, 0.0f, pieceSize, adaptiveSubPieces, minSubPieceSize);
        return sumResult with { Value = sumResult.Value / (float)values.Length };
    }

    internal static DoubleSumResult DotProductDouble(
        ReadOnlySpan<double> left,
        ReadOnlySpan<double> right,
        double initialSum = 0.0,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Input span lengths must match.", nameof(right));
        }

        double[] products = new double[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            products[i] = left[i] * right[i];
        }

        return SumDouble(products, initialSum, pieceSize, adaptiveSubPieces, minSubPieceSize);
    }

    internal static SingleSumResult DotProductFloat(
        ReadOnlySpan<float> left,
        ReadOnlySpan<float> right,
        float initialSum = 0.0f,
        int pieceSize = DefaultPieceSize,
        bool adaptiveSubPieces = true,
        int minSubPieceSize = DefaultMinSubPieceSize)
    {
        if (left.Length != right.Length)
        {
            throw new ArgumentException("Input span lengths must match.", nameof(right));
        }

        float[] products = new float[left.Length];
        for (int i = 0; i < left.Length; i++)
        {
            products[i] = left[i] * right[i];
        }

        return SumFloat(products, initialSum, pieceSize, adaptiveSubPieces, minSubPieceSize);
    }

    internal static bool TryGetBinadeDouble(double value, out bool negative, out int exponent)
    {
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(value);
        negative = (bits & DoubleSignMask) != 0;
        ulong absBits = bits & ~DoubleSignMask;
        if (absBits == 0UL || absBits >= DoubleInfinityBits)
        {
            exponent = 0;
            return false;
        }

        int rawExp = (int)(absBits >> DoubleScaleShift);
        exponent = rawExp == 0 ? DoubleMinExponent : rawExp - DoubleExponentBias;
        return true;
    }

    internal static bool TryGetBinadeSingle(float value, out bool negative, out int exponent)
    {
        uint bits = (uint)BitConverter.SingleToInt32Bits(value);
        negative = (bits & SingleSignMask) != 0;
        uint absBits = bits & ~SingleSignMask;
        if (absBits == 0U || absBits >= SingleInfinityBits)
        {
            exponent = 0;
            return false;
        }

        int rawExp = (int)(absBits >> SingleScaleShift);
        exponent = rawExp == 0 ? SingleMinExponent : rawExp - SingleExponentBias;
        return true;
    }

    private static void ValidatePieceParameters(int pieceSize, int minSubPieceSize)
    {
        if (pieceSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(pieceSize), pieceSize, "Piece size must be positive.");
        }

        if (minSubPieceSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(minSubPieceSize), minSubPieceSize, "Minimum sub-piece size must be positive.");
        }
    }

    private static int GetMaxSubPieceCount(int valueCount, int pieceSize, int pieceCount, bool adaptiveSubPieces, int minSubPieceSize)
    {
        if (!adaptiveSubPieces || pieceSize <= minSubPieceSize)
        {
            return pieceCount;
        }

        int minLeaf = (minSubPieceSize + 1) / 2;
        int maxPerPiece = Math.Max(1, pieceSize / minLeaf);
        long total = (long)pieceCount * maxPerPiece;
        return total > valueCount ? valueCount : (int)total;
    }

    private static DoubleSumResult ResolveDoublePrefixStarts(
        ReadOnlySpan<double> values,
        Span<double> output,
        ReadOnlySpan<DoubleSubPiece> subPieces,
        int subPieceCount,
        int pieceCount,
        double initialSum,
        Span<double> subPieceStarts,
        Span<bool> subPieceApplied)
    {
        double sum = initialSum;
        int appliedSubPieces = 0;
        int fallbackSubPieces = 0;
        int appliedElements = 0;
        int fallbackElements = 0;
        for (int p = 0; p < subPieceCount; p++)
        {
            DoubleSubPiece subPiece = subPieces[p];
            int length = subPiece.End - subPiece.Start;
            subPieceStarts[p] = sum;
            if (TryApplyDouble(subPiece.Rule, ref sum))
            {
                subPieceApplied[p] = true;
                appliedSubPieces++;
                appliedElements += length;
            }
            else
            {
                for (int i = subPiece.Start; i < subPiece.End; i++)
                {
                    sum += values[i];
                    output[i] = sum;
                }

                fallbackSubPieces++;
                fallbackElements += length;
            }
        }

        return new DoubleSumResult(
            sum,
            pieceCount,
            appliedSubPieces,
            fallbackSubPieces,
            appliedElements,
            fallbackElements);
    }

    private static void FillAppliedDoublePrefixPieces(
        ReadOnlySpan<double> values,
        Span<double> output,
        ReadOnlySpan<DoubleSubPiece> subPieces,
        int subPieceCount,
        ReadOnlySpan<double> subPieceStarts,
        ReadOnlySpan<bool> subPieceApplied)
    {
        for (int p = 0; p < subPieceCount; p++)
        {
            if (!subPieceApplied[p])
            {
                continue;
            }

            DoubleSubPiece subPiece = subPieces[p];
            double localSum = subPieceStarts[p];
            for (int i = subPiece.Start; i < subPiece.End; i++)
            {
                localSum += values[i];
                output[i] = localSum;
            }
        }
    }

    private static SingleSumResult ResolveSinglePrefixStarts(
        ReadOnlySpan<float> values,
        Span<float> output,
        ReadOnlySpan<SingleSubPiece> subPieces,
        int subPieceCount,
        int pieceCount,
        float initialSum,
        Span<float> subPieceStarts,
        Span<bool> subPieceApplied)
    {
        float sum = initialSum;
        int appliedSubPieces = 0;
        int fallbackSubPieces = 0;
        int appliedElements = 0;
        int fallbackElements = 0;
        for (int p = 0; p < subPieceCount; p++)
        {
            SingleSubPiece subPiece = subPieces[p];
            int length = subPiece.End - subPiece.Start;
            subPieceStarts[p] = sum;
            if (TryApplySingle(subPiece.Rule, ref sum))
            {
                subPieceApplied[p] = true;
                appliedSubPieces++;
                appliedElements += length;
            }
            else
            {
                for (int i = subPiece.Start; i < subPiece.End; i++)
                {
                    sum += values[i];
                    output[i] = sum;
                }

                fallbackSubPieces++;
                fallbackElements += length;
            }
        }

        return new SingleSumResult(
            sum,
            pieceCount,
            appliedSubPieces,
            fallbackSubPieces,
            appliedElements,
            fallbackElements);
    }

    private static void FillAppliedSinglePrefixPieces(
        ReadOnlySpan<float> values,
        Span<float> output,
        ReadOnlySpan<SingleSubPiece> subPieces,
        int subPieceCount,
        ReadOnlySpan<float> subPieceStarts,
        ReadOnlySpan<bool> subPieceApplied)
    {
        for (int p = 0; p < subPieceCount; p++)
        {
            if (!subPieceApplied[p])
            {
                continue;
            }

            SingleSubPiece subPiece = subPieces[p];
            float localSum = subPieceStarts[p];
            for (int i = subPiece.Start; i < subPiece.End; i++)
            {
                localSum += values[i];
                output[i] = localSum;
            }
        }
    }

    private static DoubleSubPiece[] BuildDoubleSubPiecePlan(
        ReadOnlySpan<double> values,
        double initialSum,
        int pieceSize,
        int pieceCount,
        bool adaptiveSubPieces,
        int minSubPieceSize,
        out int subPieceCount)
    {
        double[] nearValues = ComputeDoublePieceNears(values, initialSum, pieceSize, pieceCount);
        DoubleSubPiece[] subPieces = new DoubleSubPiece[GetMaxSubPieceCount(values.Length, pieceSize, pieceCount, adaptiveSubPieces, minSubPieceSize)];
        subPieceCount = 0;
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            BuildDoubleSubPieces(values, start, end, nearValues[p], adaptiveSubPieces, minSubPieceSize, subPieces, ref subPieceCount);
        }

        return subPieces;
    }

    private static double[] ComputeDoublePieceNears(
        ReadOnlySpan<double> values,
        double initialSum,
        int pieceSize,
        int pieceCount)
    {
        double[] pieceApprox = new double[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            double local = 0.0;
            foreach (ref readonly double value in values[start..end])
            {
                local += value;
            }

            pieceApprox[p] = local;
        }

        double[] nears = new double[pieceCount];
        double running = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            nears[p] = running;
            running += pieceApprox[p];
        }

        return nears;
    }

    private static void BuildDoubleSubPieces(
        ReadOnlySpan<double> values,
        int start,
        int end,
        double near,
        bool adaptiveSubPieces,
        int minSubPieceSize,
        DoubleSubPiece[] output,
        ref int outputCount)
    {
        if (!double.IsFinite(near))
        {
            output[outputCount++] = new DoubleSubPiece(start, end, default);
            return;
        }

        DoubleRule rule = CreateDoubleRule(near);
        if (rule.HasAnyValidTrack)
        {
            foreach (ref readonly double value in values[start..end])
            {
                rule = ThenDouble(rule, value);
                if (!rule.HasAnyValidTrack)
                {
                    break;
                }
            }
        }

        double probe = near;
        bool staysNear = rule.HasAnyValidTrack && TryApplyDouble(rule, ref probe);
        int length = end - start;
        if (staysNear || !adaptiveSubPieces || length <= minSubPieceSize)
        {
            output[outputCount++] = new DoubleSubPiece(start, end, rule);
            return;
        }

        int mid = start + (length / 2);
        BuildDoubleSubPieces(values, start, mid, near, adaptiveSubPieces, minSubPieceSize, output, ref outputCount);

        double midNear = near;
        foreach (ref readonly double value in values[start..mid])
        {
            midNear += value;
        }

        BuildDoubleSubPieces(values, mid, end, midNear, adaptiveSubPieces, minSubPieceSize, output, ref outputCount);
    }

    private static SingleSubPiece[] BuildSingleSubPiecePlan(
        ReadOnlySpan<float> values,
        float initialSum,
        int pieceSize,
        int pieceCount,
        bool adaptiveSubPieces,
        int minSubPieceSize,
        out int subPieceCount)
    {
        float[] nearValues = ComputeSinglePieceNears(values, initialSum, pieceSize, pieceCount);
        SingleSubPiece[] subPieces = new SingleSubPiece[GetMaxSubPieceCount(values.Length, pieceSize, pieceCount, adaptiveSubPieces, minSubPieceSize)];
        subPieceCount = 0;
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            BuildSingleSubPieces(values, start, end, nearValues[p], adaptiveSubPieces, minSubPieceSize, subPieces, ref subPieceCount);
        }

        return subPieces;
    }

    private static float[] ComputeSinglePieceNears(
        ReadOnlySpan<float> values,
        float initialSum,
        int pieceSize,
        int pieceCount)
    {
        float[] pieceApprox = new float[pieceCount];
        for (int p = 0; p < pieceCount; p++)
        {
            int start = p * pieceSize;
            int end = pieceSize > values.Length - start ? values.Length : start + pieceSize;
            float local = 0.0f;
            foreach (ref readonly float value in values[start..end])
            {
                local += value;
            }

            pieceApprox[p] = local;
        }

        float[] nears = new float[pieceCount];
        float running = initialSum;
        for (int p = 0; p < pieceCount; p++)
        {
            nears[p] = running;
            running += pieceApprox[p];
        }

        return nears;
    }

    private static void BuildSingleSubPieces(
        ReadOnlySpan<float> values,
        int start,
        int end,
        float near,
        bool adaptiveSubPieces,
        int minSubPieceSize,
        SingleSubPiece[] output,
        ref int outputCount)
    {
        if (!float.IsFinite(near))
        {
            output[outputCount++] = new SingleSubPiece(start, end, default);
            return;
        }

        SingleRule rule = CreateSingleRule(near);
        if (rule.HasAnyValidTrack)
        {
            foreach (ref readonly float value in values[start..end])
            {
                rule = ThenSingle(rule, value);
                if (!rule.HasAnyValidTrack)
                {
                    break;
                }
            }
        }

        float probe = near;
        bool staysNear = rule.HasAnyValidTrack && TryApplySingle(rule, ref probe);
        int length = end - start;
        if (staysNear || !adaptiveSubPieces || length <= minSubPieceSize)
        {
            output[outputCount++] = new SingleSubPiece(start, end, rule);
            return;
        }

        int mid = start + (length / 2);
        BuildSingleSubPieces(values, start, mid, near, adaptiveSubPieces, minSubPieceSize, output, ref outputCount);

        float midNear = near;
        foreach (ref readonly float value in values[start..mid])
        {
            midNear += value;
        }

        BuildSingleSubPieces(values, mid, end, midNear, adaptiveSubPieces, minSubPieceSize, output, ref outputCount);
    }

    private static void ComputeDoubleStep(
        double absValue,
        int exponent,
        bool increaseMagnitude,
        out long dEven,
        out long dOdd,
        out long upNeed,
        out long downNeed)
    {
        double scaledAbs = exponent >= DoubleSingleStepMinExponent
            ? absValue * PowerOfTwoDouble(DoubleScaleShift - exponent)
            : (absValue * PowerOfTwoDouble(DoubleScaleShift)) * PowerOfTwoDouble(-exponent);

        double qDouble = Math.Floor(scaledAbs);
        double f = scaledAbs - qDouble;
        long q = (long)qDouble;
        bool qIsOdd = (q & 1L) != 0;

        dEven = (f > 0.5 || (f == 0.5 && qIsOdd)) ? q + 1L : q;
        dOdd = (f > 0.5 || (f == 0.5 && !qIsOdd)) ? q + 1L : q;
        if (!increaseMagnitude)
        {
            dEven = -dEven;
            dOdd = -dOdd;
        }

        upNeed = f >= 0.5 ? q + 1L : q;
        downNeed = f > 0.0 ? q + 1L : q;
    }

    private static bool UpdateDoubleTrack(
        bool valid,
        long delta,
        long minDelta,
        long maxDelta,
        long parity,
        bool increaseMagnitude,
        long dEven,
        long dOdd,
        long upNeed,
        long downNeed,
        long minSignificand,
        out long nextDelta,
        out long nextMin,
        out long nextMax)
    {
        nextDelta = delta;
        nextMin = minDelta;
        nextMax = maxDelta;
        if (!valid)
        {
            return false;
        }

        if (increaseMagnitude)
        {
            long stepMax = delta + upNeed;
            if (stepMax > nextMax)
            {
                nextMax = stepMax;
            }
        }
        else
        {
            long stepMin = delta - downNeed;
            if (stepMin < nextMin)
            {
                nextMin = stepMin;
            }
        }

        if (!DoubleTrackHasValidStart(minSignificand, nextMin, nextMax, parity))
        {
            return false;
        }

        nextDelta = delta + (((parity + delta) & 1L) == 0 ? dEven : dOdd);
        return true;
    }

    private static bool TryCombineDoubleTrack(
        bool firstValid,
        long firstDelta,
        long firstMin,
        long firstMax,
        long parity,
        DoubleRule second,
        long minSignificand,
        out long combinedDelta,
        out long combinedMin,
        out long combinedMax)
    {
        combinedDelta = 0L;
        combinedMin = 0L;
        combinedMax = 0L;
        if (!firstValid)
        {
            return false;
        }

        bool secondOdd = ((parity + firstDelta) & 1L) != 0;
        bool secondValid = secondOdd ? second.OddValid : second.EvenValid;
        if (!secondValid)
        {
            return false;
        }

        long secondDelta = secondOdd ? second.OddDelta : second.EvenDelta;
        long secondMin = secondOdd ? second.OddMinDelta : second.EvenMinDelta;
        long secondMax = secondOdd ? second.OddMaxDelta : second.EvenMaxDelta;

        combinedDelta = firstDelta + secondDelta;
        combinedMin = Math.Min(firstMin, firstDelta + secondMin);
        combinedMax = Math.Max(firstMax, firstDelta + secondMax);
        return DoubleTrackHasValidStart(minSignificand, combinedMin, combinedMax, parity);
    }

    private static bool DoubleTrackHasValidStart(long minSignificand, long minDelta, long maxDelta, long parity)
    {
        if (maxDelta - minDelta > DoubleMaxSignificand - minSignificand)
        {
            return false;
        }

        long kLo = Math.Max(minSignificand, minSignificand - minDelta);
        if ((kLo & 1L) != parity)
        {
            kLo++;
        }

        long kHi = Math.Min(DoubleMaxSignificand, DoubleMaxSignificand - maxDelta);
        if ((kHi & 1L) != parity)
        {
            kHi--;
        }

        return kLo <= kHi;
    }

    private static void ComputeSingleStep(
        float absValue,
        int exponent,
        bool increaseMagnitude,
        out int dEven,
        out int dOdd,
        out int upNeed,
        out int downNeed)
    {
        float scaledAbs = exponent >= SingleSingleStepMinExponent
            ? absValue * PowerOfTwoSingle(SingleScaleShift - exponent)
            : (absValue * PowerOfTwoSingle(SingleScaleShift)) * PowerOfTwoSingle(-exponent);

        float qFloat = MathF.Floor(scaledAbs);
        float f = scaledAbs - qFloat;
        int q = (int)qFloat;
        bool qIsOdd = (q & 1) != 0;

        dEven = (f > 0.5f || (f == 0.5f && qIsOdd)) ? q + 1 : q;
        dOdd = (f > 0.5f || (f == 0.5f && !qIsOdd)) ? q + 1 : q;
        if (!increaseMagnitude)
        {
            dEven = -dEven;
            dOdd = -dOdd;
        }

        upNeed = f >= 0.5f ? q + 1 : q;
        downNeed = f > 0.0f ? q + 1 : q;
    }

    private static bool UpdateSingleTrack(
        bool valid,
        int delta,
        int minDelta,
        int maxDelta,
        int parity,
        bool increaseMagnitude,
        int dEven,
        int dOdd,
        int upNeed,
        int downNeed,
        int minSignificand,
        out int nextDelta,
        out int nextMin,
        out int nextMax)
    {
        nextDelta = delta;
        nextMin = minDelta;
        nextMax = maxDelta;
        if (!valid)
        {
            return false;
        }

        if (increaseMagnitude)
        {
            int stepMax = delta + upNeed;
            if (stepMax > nextMax)
            {
                nextMax = stepMax;
            }
        }
        else
        {
            int stepMin = delta - downNeed;
            if (stepMin < nextMin)
            {
                nextMin = stepMin;
            }
        }

        if (!SingleTrackHasValidStart(minSignificand, nextMin, nextMax, parity))
        {
            return false;
        }

        nextDelta = delta + (((parity + delta) & 1) == 0 ? dEven : dOdd);
        return true;
    }

    private static bool TryCombineSingleTrack(
        bool firstValid,
        int firstDelta,
        int firstMin,
        int firstMax,
        int parity,
        SingleRule second,
        int minSignificand,
        out int combinedDelta,
        out int combinedMin,
        out int combinedMax)
    {
        combinedDelta = 0;
        combinedMin = 0;
        combinedMax = 0;
        if (!firstValid)
        {
            return false;
        }

        bool secondOdd = ((parity + firstDelta) & 1) != 0;
        bool secondValid = secondOdd ? second.OddValid : second.EvenValid;
        if (!secondValid)
        {
            return false;
        }

        int secondDelta = secondOdd ? second.OddDelta : second.EvenDelta;
        int secondMin = secondOdd ? second.OddMinDelta : second.EvenMinDelta;
        int secondMax = secondOdd ? second.OddMaxDelta : second.EvenMaxDelta;

        combinedDelta = firstDelta + secondDelta;
        combinedMin = Math.Min(firstMin, firstDelta + secondMin);
        combinedMax = Math.Max(firstMax, firstDelta + secondMax);
        return SingleTrackHasValidStart(minSignificand, combinedMin, combinedMax, parity);
    }

    private static bool SingleTrackHasValidStart(int minSignificand, int minDelta, int maxDelta, int parity)
    {
        if (maxDelta - minDelta > SingleMaxSignificand - minSignificand)
        {
            return false;
        }

        int kLo = Math.Max(minSignificand, minSignificand - minDelta);
        if ((kLo & 1) != parity)
        {
            kLo++;
        }

        int kHi = Math.Min(SingleMaxSignificand, SingleMaxSignificand - maxDelta);
        if ((kHi & 1) != parity)
        {
            kHi--;
        }

        return kLo <= kHi;
    }

    private static DoubleRule InvalidDoubleRule(DoubleRule rule) =>
        new(rule.Negative, rule.Exponent, false, 0L, 0L, 0L, false, 0L, 0L, 0L);

    private static SingleRule InvalidSingleRule(SingleRule rule) =>
        new(rule.Negative, rule.Exponent, false, 0, 0, 0, false, 0, 0, 0);

    private static long GetMinSignificandDouble(int exponent) =>
        exponent == DoubleMinExponent ? 1L : DoubleImplicitBit;

    private static int GetMinSignificandSingle(int exponent) =>
        exponent == SingleMinExponent ? 1 : SingleImplicitBit;

    private static double PowerOfTwoDouble(int exponent) =>
        BitConverter.Int64BitsToDouble((long)(exponent + DoubleExponentBias) << DoubleScaleShift);

    private static float PowerOfTwoSingle(int exponent) =>
        BitConverter.Int32BitsToSingle((exponent + SingleExponentBias) << SingleScaleShift);

    private static long ExtractSignificandDouble(double value)
    {
        ulong absBits = (ulong)BitConverter.DoubleToInt64Bits(value) & ~DoubleSignMask;
        ulong rawExp = absBits >> DoubleScaleShift;
        ulong fraction = absBits & DoubleFractionMask;
        return rawExp == 0UL ? (long)fraction : (long)((ulong)DoubleImplicitBit | fraction);
    }

    private static int ExtractSignificandSingle(float value)
    {
        uint absBits = (uint)BitConverter.SingleToInt32Bits(value) & ~SingleSignMask;
        uint rawExp = absBits >> SingleScaleShift;
        uint fraction = absBits & SingleFractionMask;
        return rawExp == 0U ? (int)fraction : (int)((uint)SingleImplicitBit | fraction);
    }

    private static double ReconstructDouble(bool negative, int exponent, long significand)
    {
        ulong signBit = negative ? DoubleSignMask : 0UL;
        ulong bits = significand < DoubleImplicitBit
            ? signBit | (ulong)significand
            : signBit | ((ulong)(exponent + DoubleExponentBias) << DoubleScaleShift) | ((ulong)significand & DoubleFractionMask);
        return BitConverter.Int64BitsToDouble((long)bits);
    }

    private static float ReconstructSingle(bool negative, int exponent, int significand)
    {
        uint signBit = negative ? SingleSignMask : 0U;
        uint bits = significand < SingleImplicitBit
            ? signBit | (uint)significand
            : signBit | ((uint)(exponent + SingleExponentBias) << SingleScaleShift) | ((uint)significand & SingleFractionMask);
        return BitConverter.Int32BitsToSingle((int)bits);
    }
}
