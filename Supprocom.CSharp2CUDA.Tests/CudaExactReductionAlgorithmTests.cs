using Supprocom.CSharp2CUDA.Algorithms;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaExactReductionAlgorithmTests(ITestOutputHelper output)
{
    private const ulong RandomSeed = 20261226UL;

    [Fact]
    public void DoubleRuleHandlesTiesNeighborsPowerOfTwoAndSignChanges()
    {
        double baseEven = 1.0; // exponent 0, significand 2^52 (even)
        double ulp = BitIncrementDistance(baseEven); // 2^-52
        double half = ulp * 0.5;
        double belowHalf = Math.BitDecrement(half);
        double aboveHalf = Math.BitIncrement(half);
        double oneAndHalf = ulp * 1.5;

        double[] startValues =
        [
            baseEven, baseEven + ulp, baseEven + (2.0 * ulp), baseEven + (3.0 * ulp),
            2.0 - ulp, 2.0 - (2.0 * ulp),
            -baseEven, -(baseEven + ulp), -(baseEven + (2.0 * ulp)), -(2.0 - ulp),
            BitConverter.Int64BitsToDouble(1L),
            Math.BitDecrement(BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L)),
            BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L),
            -BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L),
            double.MaxValue, -double.MaxValue
        ];

        double[] deltas =
        [
            0.0, -0.0, half, -half, belowHalf, -belowHalf, aboveHalf, -aboveHalf,
            oneAndHalf, -oneAndHalf, ulp, -ulp,
            Math.BitIncrement(0.0), -Math.BitIncrement(0.0),
            BitConverter.Int64BitsToDouble(0x3C30_0000_0000_0000L), // 2^-60
            -BitConverter.Int64BitsToDouble(0x3C30_0000_0000_0000L)
        ];

        foreach (double start in startValues)
        {
            foreach (double delta in deltas)
            {
                AssertDoubleRuleMatchesSequential(start, [delta]);
                AssertDoubleRuleMatchesSequential(start, [delta, delta]);
                AssertDoubleRuleMatchesSequential(start, [delta, -delta]);
            }
        }
    }

    [Fact]
    public void SingleRuleHandlesTiesNeighborsPowerOfTwoAndSignChanges()
    {
        float baseEven = 1.0f; // exponent 0, significand 2^23 (even)
        float ulp = MathF.BitIncrement(baseEven) - baseEven; // 2^-23
        float half = ulp * 0.5f;
        float belowHalf = MathF.BitDecrement(half);
        float aboveHalf = MathF.BitIncrement(half);
        float oneAndHalf = ulp * 1.5f;

        float[] startValues =
        [
            baseEven, baseEven + ulp, baseEven + (2.0f * ulp), baseEven + (3.0f * ulp),
            2.0f - ulp, 2.0f - (2.0f * ulp),
            -baseEven, -(baseEven + ulp), -(baseEven + (2.0f * ulp)), -(2.0f - ulp),
            BitConverter.Int32BitsToSingle(1),
            MathF.BitDecrement(BitConverter.Int32BitsToSingle(0x0080_0000)),
            BitConverter.Int32BitsToSingle(0x0080_0000),
            -BitConverter.Int32BitsToSingle(0x0080_0000),
            float.MaxValue, -float.MaxValue
        ];

        float[] deltas =
        [
            0.0f, -0.0f, half, -half, belowHalf, -belowHalf, aboveHalf, -aboveHalf,
            oneAndHalf, -oneAndHalf, ulp, -ulp,
            MathF.BitIncrement(0.0f), -MathF.BitIncrement(0.0f),
            BitConverter.Int32BitsToSingle(0x2F80_0000), // 2^-32
            -BitConverter.Int32BitsToSingle(0x2F80_0000)
        ];

        foreach (float start in startValues)
        {
            foreach (float delta in deltas)
            {
                AssertSingleRuleMatchesSequential(start, [delta]);
                AssertSingleRuleMatchesSequential(start, [delta, delta]);
                AssertSingleRuleMatchesSequential(start, [delta, -delta]);
            }
        }
    }

    [Fact]
    public void DoubleAndSingleCombineRulesMatchSequentialAtEverySplit()
    {
        double baseVal = 1024.0;
        double ulp = Math.BitIncrement(baseVal) - baseVal;
        double[] dSeq = [ulp * 0.5, ulp * 1.5, Math.BitIncrement(ulp * 0.5), -ulp * 0.5, -Math.BitDecrement(ulp * 0.5), ulp, -ulp * 1.5, ulp * 2.5];
        for (int split = 0; split <= dSeq.Length; split++)
        {
            var left = BuildDoubleRule(baseVal, dSeq.AsSpan(0, split));
            var right = BuildDoubleRule(baseVal, dSeq.AsSpan(split));
            var combined = ExactFloatingPointSum.CombineDouble(left, right);
            double actual = baseVal;
            double expected = SequentialSumDouble(dSeq, baseVal);
            Assert.True(ExactFloatingPointSum.TryApplyDouble(combined, ref actual));
            AssertSameDoubleBits(expected, actual, $"Double split={split}");
        }

        float fBase = 1024.0f;
        float fUlp = MathF.BitIncrement(fBase) - fBase;
        float[] fSeq = [fUlp * 0.5f, fUlp * 1.5f, MathF.BitIncrement(fUlp * 0.5f), -fUlp * 0.5f, -MathF.BitDecrement(fUlp * 0.5f), fUlp, -fUlp * 1.5f, fUlp * 2.5f];
        for (int split = 0; split <= fSeq.Length; split++)
        {
            var left = BuildSingleRule(fBase, fSeq.AsSpan(0, split));
            var right = BuildSingleRule(fBase, fSeq.AsSpan(split));
            var combined = ExactFloatingPointSum.CombineSingle(left, right);
            float actual = fBase;
            float expected = SequentialSumSingle(fSeq, fBase);
            Assert.True(ExactFloatingPointSum.TryApplySingle(combined, ref actual));
            AssertSameSingleBits(expected, actual, $"Single split={split}");
        }
    }

    [Fact]
    public void DoubleAndSingleRuleKeepRemainingValidTrackWhenOneParityInvalidates()
    {
        double start = 1.0;
        double ulp = Math.BitIncrement(start) - start;
        double step = 1.0 - ulp; // 2^52 - 1 units: valid from even 1.0, invalid from odd 1.0 + ulp (reaches 2.0).
        var rule = ExactFloatingPointSum.ThenDouble(ExactFloatingPointSum.CreateDoubleRule(start), step);
        Assert.True(rule.EvenValid);
        Assert.False(rule.OddValid);

        double evenSum = 1.0;
        Assert.True(ExactFloatingPointSum.TryApplyDouble(rule, ref evenSum));
        AssertSameDoubleBits(1.0 + step, evenSum, "Double single-track even");

        double oddSum = 1.0 + ulp;
        Assert.False(ExactFloatingPointSum.TryApplyDouble(rule, ref oddSum));
        AssertSameDoubleBits(1.0 + ulp, oddSum, "Double single-track odd unchanged");

        float fStart = 1.0f;
        float fUlp = MathF.BitIncrement(fStart) - fStart;
        float fStep = 1.0f - fUlp;
        var fRule = ExactFloatingPointSum.ThenSingle(ExactFloatingPointSum.CreateSingleRule(fStart), fStep);
        Assert.True(fRule.EvenValid);
        Assert.False(fRule.OddValid);

        float fEvenSum = 1.0f;
        Assert.True(ExactFloatingPointSum.TryApplySingle(fRule, ref fEvenSum));
        AssertSameSingleBits(1.0f + fStep, fEvenSum, "Single single-track even");

        float fOddSum = 1.0f + fUlp;
        Assert.False(ExactFloatingPointSum.TryApplySingle(fRule, ref fOddSum));
        AssertSameSingleBits(1.0f + fUlp, fOddSum, "Single single-track odd unchanged");
    }

    [Fact]
    public void DoublePlantedEdgeCasesMatchSequentialAcrossAllOperations()
    {
        double customNaN = BitConverter.Int64BitsToDouble(0x7FF8_0000_0000_1234L);
        double minSub = double.Epsilon;
        double maxSub = Math.BitDecrement(BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L));
        double minNorm = BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L);
        double ulp1 = Math.BitIncrement(1.0) - 1.0;

        (string Name, double Initial, double[] Values)[] cases =
        [
            ("Empty", 0.0, []),
            ("EmptyNegativeZero", -0.0, []),
            ("NegZeroThenNegZero", -0.0, [-0.0]),
            ("NegZeroThenPosZero", -0.0, [0.0]),
            ("PosZeroThenNegZero", 0.0, [-0.0]),
            ("NegZeroThenPosThenNeg", -0.0, [-0.0, -0.0, 0.0, -0.0]),
            ("NegZeroThenPositive", -0.0, [1.5, -1.5, -0.0]),
            ("NegZeroThenNegative", -0.0, [-1.5, 1.5, -0.0]),
            ("EvenAndOddTies", 1.0, [ulp1 * 0.5, ulp1, ulp1 * 0.5, ulp1 * 1.5, -ulp1 * 0.5, -ulp1 * 1.5]),
            ("JustUnderAndOverTieBothSigns", 1.0, [Math.BitDecrement(ulp1 * 0.5), Math.BitIncrement(ulp1 * 0.5), -Math.BitDecrement(ulp1 * 0.5), -Math.BitIncrement(ulp1 * 0.5)]),
            ("NegativeTNearZero", 1.0, [-BitConverter.Int64BitsToDouble(0x3C30_0000_0000_0000L), -minSub, -Math.BitIncrement(0.0), -1e-20]),
            ("StartOnPow2GoDownAndUp", 8.0, [-1e-15, -1e-15, 2e-15, 8.0, -8.0, -8.0, 4.0]),
            ("ReachPow2FromBelowAndAbove", 0.0, [1.5, 0.5, 0.25, -0.25, -1.0, -1.0, -2.0, 4.0]),
            ("SignChanges", 10.0, [-15.0, 3.0, 7.0, -10.0, 0.0, -5.0, 5.0]),
            ("SubnormalsClimbToNormal", 0.0, [minSub, minSub, maxSub, minSub, minNorm, -minNorm, -minSub]),
            ("NegativeSubnormals", -0.0, [-minSub, -minSub, -maxSub, -minSub, minSub, minNorm]),
            ("OverflowPositive", 0.0, [double.MaxValue, double.MaxValue, -1.0]),
            ("OverflowNegative", 0.0, [-double.MaxValue, -double.MaxValue, 1.0]),
            ("OverflowAtTieToInf", double.MaxValue, [BitConverter.Int64BitsToDouble((long)(970 + 1023) << 52)]),
            ("JustBelowOverflowAtTie", double.MaxValue, [Math.BitDecrement(BitConverter.Int64BitsToDouble((long)(970 + 1023) << 52))]),
            ("PosInfThenNegInf", 0.0, [double.PositiveInfinity, double.NegativeInfinity]),
            ("NegInfThenPosInf", 0.0, [double.NegativeInfinity, double.PositiveInfinity, 1.0]),
            ("NaNStart", 0.0, [customNaN, 1.0, 2.0, 3.0]),
            ("NaNMiddle", 0.0, [1.0, 2.0, customNaN, 3.0]),
            ("NaNEnd", 0.0, [1.0, 2.0, 3.0, customNaN])
        ];

        foreach ((string name, double initial, double[] values) in cases)
        {
            AssertAllDoubleOperationsMatchSequential(name, values, initial, pieceSize: 4);
            AssertAllDoubleOperationsMatchSequential(name, values, initial, pieceSize: 1024);
        }
    }

    [Fact]
    public void SinglePlantedEdgeCasesMatchSequentialAcrossAllOperations()
    {
        float customNaN = BitConverter.Int32BitsToSingle(0x7FC0_1234);
        float minSub = float.Epsilon;
        float maxSub = MathF.BitDecrement(BitConverter.Int32BitsToSingle(0x0080_0000));
        float minNorm = BitConverter.Int32BitsToSingle(0x0080_0000);
        float ulp1 = MathF.BitIncrement(1.0f) - 1.0f;

        (string Name, float Initial, float[] Values)[] cases =
        [
            ("Empty", 0.0f, []),
            ("EmptyNegativeZero", -0.0f, []),
            ("NegZeroThenNegZero", -0.0f, [-0.0f]),
            ("NegZeroThenPosZero", -0.0f, [0.0f]),
            ("PosZeroThenNegZero", 0.0f, [-0.0f]),
            ("NegZeroThenPosThenNeg", -0.0f, [-0.0f, -0.0f, 0.0f, -0.0f]),
            ("NegZeroThenPositive", -0.0f, [1.5f, -1.5f, -0.0f]),
            ("NegZeroThenNegative", -0.0f, [-1.5f, 1.5f, -0.0f]),
            ("EvenAndOddTies", 1.0f, [ulp1 * 0.5f, ulp1, ulp1 * 0.5f, ulp1 * 1.5f, -ulp1 * 0.5f, -ulp1 * 1.5f]),
            ("JustUnderAndOverTieBothSigns", 1.0f, [MathF.BitDecrement(ulp1 * 0.5f), MathF.BitIncrement(ulp1 * 0.5f), -MathF.BitDecrement(ulp1 * 0.5f), -MathF.BitIncrement(ulp1 * 0.5f)]),
            ("NegativeTNearZero", 1.0f, [-BitConverter.Int32BitsToSingle(0x2F80_0000), -minSub, -1e-12f]),
            ("StartOnPow2GoDownAndUp", 8.0f, [-1e-7f, -1e-7f, 2e-7f, 8.0f, -8.0f, -8.0f, 4.0f]),
            ("ReachPow2FromBelowAndAbove", 0.0f, [1.5f, 0.5f, 0.25f, -0.25f, -1.0f, -1.0f, -2.0f, 4.0f]),
            ("SignChanges", 10.0f, [-15.0f, 3.0f, 7.0f, -10.0f, 0.0f, -5.0f, 5.0f]),
            ("SubnormalsClimbToNormal", 0.0f, [minSub, minSub, maxSub, minSub, minNorm, -minNorm, -minSub]),
            ("NegativeSubnormals", -0.0f, [-minSub, -minSub, -maxSub, -minSub, minSub, minNorm]),
            ("OverflowPositive", 0.0f, [float.MaxValue, float.MaxValue, -1.0f]),
            ("OverflowNegative", 0.0f, [-float.MaxValue, -float.MaxValue, 1.0f]),
            ("OverflowAtTieToInf", float.MaxValue, [BitConverter.Int32BitsToSingle((103 + 127) << 23)]),
            ("JustBelowOverflowAtTie", float.MaxValue, [MathF.BitDecrement(BitConverter.Int32BitsToSingle((103 + 127) << 23))]),
            ("PosInfThenNegInf", 0.0f, [float.PositiveInfinity, float.NegativeInfinity]),
            ("NegInfThenPosInf", 0.0f, [float.NegativeInfinity, float.PositiveInfinity, 1.0f]),
            ("NaNStart", 0.0f, [customNaN, 1.0f, 2.0f, 3.0f]),
            ("NaNMiddle", 0.0f, [1.0f, 2.0f, customNaN, 3.0f]),
            ("NaNEnd", 0.0f, [1.0f, 2.0f, 3.0f, customNaN])
        ];

        foreach ((string name, float initial, float[] values) in cases)
        {
            AssertAllSingleOperationsMatchSequential(name, values, initial, pieceSize: 4);
            AssertAllSingleOperationsMatchSequential(name, values, initial, pieceSize: 1024);
        }
    }

    [Theory]
    [InlineData(1024)]
    [InlineData(16384)]
    public void DoubleAndSingleConsecutiveOutOfRangeValuesFallbackExactly(int count)
    {
        double[] hugeDoubles = new double[count];
        double[] altDoubles = new double[count];
        double[] nanDoubles = new double[count];
        float[] hugeFloats = new float[count];
        float[] altFloats = new float[count];
        float[] nanFloats = new float[count];
        for (int i = 0; i < count; i++)
        {
            hugeDoubles[i] = 1e308;
            altDoubles[i] = (i & 1) == 0 ? 1e200 : -1e200;
            nanDoubles[i] = double.NaN;
            hugeFloats[i] = 1e38f;
            altFloats[i] = (i & 1) == 0 ? 1e30f : -1e30f;
            nanFloats[i] = float.NaN;
        }

        AssertOutOfRangeDoubleCase("HugeDouble", hugeDoubles, count);
        AssertOutOfRangeDoubleCase("AlternatingDouble", altDoubles, count);
        AssertOutOfRangeDoubleCase("NaNDouble", nanDoubles, count);
        AssertOutOfRangeSingleCase("HugeFloat", hugeFloats, count);
        AssertOutOfRangeSingleCase("AlternatingFloat", altFloats, count);
        AssertOutOfRangeSingleCase("NaNFloat", nanFloats, count);
    }

    [Fact]
    public void AdaptiveSubPiecesSubstantiallyReduceFallbacksOnMixedSignCrossings()
    {
        const int length = 8192;
        double[] doubles = new double[length];
        float[] floats = new float[length];
        for (int p = 0; p < length / 1024; p++)
        {
            int start = p * 1024;
            for (int i = 0; i < 1024; i++)
            {
                // Keep most of each piece well inside its binade, then push across a power of two near the middle.
                double delta = i == 500
                    ? ((p & 1) == 0 ? 80.0 : -80.0)
                    : ((i & 1) == 0 ? 0.01 : -0.005);
                doubles[start + i] = delta;
                floats[start + i] = (float)delta;
            }
        }

        double dInitial = 1000.0;
        var dFixed = ExactFloatingPointSum.SumDouble(doubles, dInitial, pieceSize: 1024, adaptiveSubPieces: false);
        var dAdaptive = ExactFloatingPointSum.SumDouble(doubles, dInitial, pieceSize: 1024, adaptiveSubPieces: true, minSubPieceSize: 16);
        double dExpected = SequentialSumDouble(doubles, dInitial);
        AssertSameDoubleBits(dExpected, dFixed.Value, "Mixed-sign double fixed");
        AssertSameDoubleBits(dExpected, dAdaptive.Value, "Mixed-sign double adaptive");
        Assert.True(dAdaptive.ScalarFallbackElementCount < dFixed.ScalarFallbackElementCount / 4, $"Expected adaptive < fixed/4: adaptive={dAdaptive.ScalarFallbackElementCount}, fixed={dFixed.ScalarFallbackElementCount}");
        Assert.True(dAdaptive.RuleAppliedElementCount > dFixed.RuleAppliedElementCount);

        float fInitial = 1000.0f;
        var fFixed = ExactFloatingPointSum.SumFloat(floats, fInitial, pieceSize: 1024, adaptiveSubPieces: false);
        var fAdaptive = ExactFloatingPointSum.SumFloat(floats, fInitial, pieceSize: 1024, adaptiveSubPieces: true, minSubPieceSize: 16);
        float fExpected = SequentialSumSingle(floats, fInitial);
        AssertSameSingleBits(fExpected, fFixed.Value, "Mixed-sign float fixed");
        AssertSameSingleBits(fExpected, fAdaptive.Value, "Mixed-sign float adaptive");
        Assert.True(fAdaptive.ScalarFallbackElementCount < fFixed.ScalarFallbackElementCount / 4, $"Expected adaptive < fixed/4: adaptive={fAdaptive.ScalarFallbackElementCount}, fixed={fFixed.ScalarFallbackElementCount}");
        Assert.True(fAdaptive.RuleAppliedElementCount > fFixed.RuleAppliedElementCount);

        output.WriteLine($"Double mixed-sign fallback elements (8192 total): fixed={dFixed.ScalarFallbackElementCount}, adaptive={dAdaptive.ScalarFallbackElementCount}");
        output.WriteLine($"Float  mixed-sign fallback elements (8192 total): fixed={fFixed.ScalarFallbackElementCount}, adaptive={fAdaptive.ScalarFallbackElementCount}");
    }

    [Fact]
    public void RandomizedStressTestsMatchSequentialBitForBit()
    {
        var rng = new DeterministicRandom(RandomSeed);
        int[] pieceSizes = [1, 3, 7, 16, 63, 1024];

        for (int trial = 0; trial < 20; trial++)
        {
            int length = rng.Next(0, 2200);
            double[] dVals = GenerateRandomDoubles(rng, length, trial % 4);
            double[] dRight = GenerateRandomDoubles(rng, length, (trial + 1) % 4);
            double dInit = trial % 3 == 0 ? -0.0 : (rng.NextDouble() - 0.5) * 2048.0;

            float[] fVals = GenerateRandomFloats(rng, length, trial % 4);
            float[] fRight = GenerateRandomFloats(rng, length, (trial + 1) % 4);
            float fInit = trial % 3 == 0 ? -0.0f : (float)((rng.NextDouble() - 0.5) * 2048.0);

            int pieceSize = pieceSizes[trial % pieceSizes.Length];
            AssertAllDoubleOperationsMatchSequential($"RandD_{trial}", dVals, dInit, pieceSize);
            AssertDotProductDoubleMatchesSequential($"RandDDot_{trial}", dVals, dRight, dInit, pieceSize);
            AssertAllSingleOperationsMatchSequential($"RandF_{trial}", fVals, fInit, pieceSize);
            AssertDotProductSingleMatchesSequential($"RandFDot_{trial}", fVals, fRight, fInit, pieceSize);
        }
    }

    [Fact]
    public void DoubleAndSingleValidationRejectsBadArguments()
    {
        double[] d = [1.0, 2.0];
        float[] f = [1.0f, 2.0f];

        Assert.Throws<ArgumentOutOfRangeException>(() => ExactFloatingPointSum.SumDouble(d, pieceSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactFloatingPointSum.SumDouble(d, minSubPieceSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactFloatingPointSum.SumFloat(f, pieceSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactFloatingPointSum.SumFloat(f, minSubPieceSize: 0));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumDouble(d, new double[1]));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumFloat(f, new float[1]));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.DotProductDouble(d, new double[1]));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.DotProductFloat(f, new float[1]));
    }

    [Theory]
    [InlineData(int.MaxValue)]
    [InlineData(int.MaxValue - 1)]
    public void PieceSizeNearIntMaxValueHandlesShortInputsWithoutOverflow(int pieceSize)
    {
        double[] d = [1.0, 2.0, 4.0];
        double[] dRight = [3.0, 5.0, 7.0];
        float[] f = [1.0f, 2.0f, 4.0f];
        float[] fRight = [3.0f, 5.0f, 7.0f];
        int[] i32 = [10, 20, 30];
        long[] i64 = [10L, 20L, 30L];

        AssertAllDoubleOperationsMatchSequential($"MaxPieceD_{pieceSize}", d, 0.0, pieceSize);
        AssertDotProductDoubleMatchesSequential($"MaxPieceDDot_{pieceSize}", d, dRight, 0.0, pieceSize);
        AssertAllSingleOperationsMatchSequential($"MaxPieceF_{pieceSize}", f, 0.0f, pieceSize);
        AssertDotProductSingleMatchesSequential($"MaxPieceFDot_{pieceSize}", f, fRight, 0.0f, pieceSize);
        AssertCheckedInt32MatchesSequential($"MaxPieceI32_{pieceSize}", i32, 0, pieceSize);
        AssertCheckedInt64MatchesSequential($"MaxPieceI64_{pieceSize}", i64, 0L, pieceSize);
        AssertUncheckedInt32PrefixMatchesSequential(i32, 5, pieceSize);
        AssertUncheckedInt64PrefixMatchesSequential(i64, 5L, pieceSize);
    }

    [Fact]
    public void TwoStepScalingBoundaryTiesMatchSequential()
    {
        foreach (int exp in new[] { -971, -972 })
        {
            double baseVal = BitConverter.Int64BitsToDouble((long)(exp + 1023) << 52);
            double ulp = BitConverter.Int64BitsToDouble((long)(exp - 52 + 1023) << 52);
            double[] deltas = [0.5 * ulp, -0.5 * ulp, 1.5 * ulp, -1.5 * ulp, Math.BitDecrement(0.5 * ulp), Math.BitIncrement(0.5 * ulp)];
            foreach (double sign in new[] { 1.0, -1.0 })
            {
                for (int offset = 0; offset < 4; offset++)
                {
                    double start = sign * (baseVal + (offset * ulp));
                    foreach (double delta in deltas)
                    {
                        AssertDoubleRuleMatchesSequential(start, [delta]);
                        AssertDoubleRuleMatchesSequential(start, [delta, delta]);
                    }
                }
            }
        }

        foreach (int exp in new[] { -104, -105 })
        {
            float baseVal = BitConverter.Int32BitsToSingle((exp + 127) << 23);
            float ulp = BitConverter.Int32BitsToSingle((exp - 23 + 127) << 23);
            float[] deltas = [0.5f * ulp, -0.5f * ulp, 1.5f * ulp, -1.5f * ulp, MathF.BitDecrement(0.5f * ulp), MathF.BitIncrement(0.5f * ulp)];
            foreach (float sign in new[] { 1.0f, -1.0f })
            {
                for (int offset = 0; offset < 4; offset++)
                {
                    float start = sign * (baseVal + (offset * ulp));
                    foreach (float delta in deltas)
                    {
                        AssertSingleRuleMatchesSequential(start, [delta]);
                        AssertSingleRuleMatchesSequential(start, [delta, delta]);
                    }
                }
            }
        }
    }

    [Fact]
    public void MaxExponentLowerBoundaryWithEpsilonMatchesSequential()
    {
        double dMaxPow2 = BitConverter.Int64BitsToDouble((long)(1023 + 1023) << 52);
        foreach (double start in new[] { dMaxPow2, -dMaxPow2 })
        {
            AssertDoubleRuleMatchesSequential(start, [-double.Epsilon]);
            AssertDoubleRuleMatchesSequential(start, [double.Epsilon]);
            AssertDoubleRuleMatchesSequential(start, [double.Epsilon, -double.Epsilon]);
            AssertDoubleRuleMatchesSequential(start, [-double.Epsilon, double.Epsilon]);
        }

        float fMaxPow2 = BitConverter.Int32BitsToSingle((127 + 127) << 23);
        foreach (float start in new[] { fMaxPow2, -fMaxPow2 })
        {
            AssertSingleRuleMatchesSequential(start, [-float.Epsilon]);
            AssertSingleRuleMatchesSequential(start, [float.Epsilon]);
            AssertSingleRuleMatchesSequential(start, [float.Epsilon, -float.Epsilon]);
            AssertSingleRuleMatchesSequential(start, [-float.Epsilon, float.Epsilon]);
        }
    }

    [Fact]
    public void CombineAtSubnormalExponentAndSingleTrackValidRulesMatchSequential()
    {
        double dMinSub = double.Epsilon;
        double dMaxSub = Math.BitDecrement(BitConverter.Int64BitsToDouble(0x0010_0000_0000_0000L));
        double[] dSeq = [dMinSub, dMinSub, 2.0 * dMinSub, -dMinSub, dMinSub];
        foreach (double start in new[] { dMinSub, 2.0 * dMinSub, dMaxSub, -dMaxSub })
        {
            for (int split = 0; split <= dSeq.Length; split++)
            {
                var combined = ExactFloatingPointSum.CombineDouble(BuildDoubleRule(start, dSeq.AsSpan(0, split)), BuildDoubleRule(start, dSeq.AsSpan(split)));
                double actual = start;
                if (!ExactFloatingPointSum.TryApplyDouble(combined, ref actual))
                {
                    actual = SequentialSumDouble(dSeq, start);
                }

                AssertSameDoubleBits(SequentialSumDouble(dSeq, start), actual, $"Double subnormal combine start={start:R} split={split}");
            }
        }

        double dHalfStep = ((1L << 52) - 1L) * dMinSub;
        var dOddOnly = ExactFloatingPointSum.ThenDouble(ExactFloatingPointSum.ThenDouble(ExactFloatingPointSum.CreateDoubleRule(dMinSub), dHalfStep), dHalfStep);
        Assert.False(dOddOnly.EvenValid);
        Assert.True(dOddOnly.OddValid);
        var dCombinedOdd = ExactFloatingPointSum.CombineDouble(dOddOnly, ExactFloatingPointSum.ThenDouble(ExactFloatingPointSum.CreateDoubleRule(dMinSub), -dMinSub));
        Assert.False(dCombinedOdd.EvenValid);
        Assert.True(dCombinedOdd.OddValid);
        double dOddActual = dMinSub;
        Assert.True(ExactFloatingPointSum.TryApplyDouble(dCombinedOdd, ref dOddActual));
        AssertSameDoubleBits(SequentialSumDouble([dHalfStep, dHalfStep, -dMinSub], dMinSub), dOddActual, "Double odd-only combine");

        AssertSingleSubnormalCombineAndSingleTrack();
    }

    private static void AssertSingleSubnormalCombineAndSingleTrack()
    {
        float fMinSub = float.Epsilon;
        float fMaxSub = MathF.BitDecrement(BitConverter.Int32BitsToSingle(0x0080_0000));
        float[] fSeq = [fMinSub, fMinSub, 2.0f * fMinSub, -fMinSub, fMinSub];
        foreach (float start in new[] { fMinSub, 2.0f * fMinSub, fMaxSub, -fMaxSub })
        {
            for (int split = 0; split <= fSeq.Length; split++)
            {
                var combined = ExactFloatingPointSum.CombineSingle(BuildSingleRule(start, fSeq.AsSpan(0, split)), BuildSingleRule(start, fSeq.AsSpan(split)));
                float actual = start;
                if (!ExactFloatingPointSum.TryApplySingle(combined, ref actual))
                {
                    actual = SequentialSumSingle(fSeq, start);
                }

                AssertSameSingleBits(SequentialSumSingle(fSeq, start), actual, $"Single subnormal combine start={start:R} split={split}");
            }
        }

        float fHalfStep = ((1 << 23) - 1) * fMinSub;
        var fOddOnly = ExactFloatingPointSum.ThenSingle(ExactFloatingPointSum.ThenSingle(ExactFloatingPointSum.CreateSingleRule(fMinSub), fHalfStep), fHalfStep);
        Assert.False(fOddOnly.EvenValid);
        Assert.True(fOddOnly.OddValid);
        var fCombinedOdd = ExactFloatingPointSum.CombineSingle(fOddOnly, ExactFloatingPointSum.ThenSingle(ExactFloatingPointSum.CreateSingleRule(fMinSub), -fMinSub));
        Assert.False(fCombinedOdd.EvenValid);
        Assert.True(fCombinedOdd.OddValid);
        float fOddActual = fMinSub;
        Assert.True(ExactFloatingPointSum.TryApplySingle(fCombinedOdd, ref fOddActual));
        AssertSameSingleBits(SequentialSumSingle([fHalfStep, fHalfStep, -fMinSub], fMinSub), fOddActual, "Single odd-only combine");
    }

    [Fact]
    public void PrefixSumAllowsExactSameSpanAndRejectsPartialOverlap()
    {
        double[] d = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        double[] dExp = SequentialPrefixSumDouble(d, 0.0);
        ExactFloatingPointSum.PrefixSumDouble(d, d, pieceSize: 2);
        for (int i = 0; i < d.Length; i++)
        {
            AssertSameDoubleBits(dExp[i], d[i], $"In-place PrefixSumDouble[{i}]");
        }

        float[] f = [1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f];
        float[] fExp = SequentialPrefixSumSingle(f, 0.0f);
        ExactFloatingPointSum.PrefixSumFloat(f, f, pieceSize: 2);
        for (int i = 0; i < f.Length; i++)
        {
            AssertSameSingleBits(fExp[i], f[i], $"In-place PrefixSumFloat[{i}]");
        }

        int[] i32 = [1, 2, 3, 4, 5, 6];
        int[] i32Exp = [1, 3, 6, 10, 15, 21];
        Assert.False(ExactCheckedIntegerSum.PrefixSumCheckedInt32(i32, i32, pieceSize: 2).Overflowed);
        Assert.True(i32Exp.AsSpan().SequenceEqual(i32));

        int[] i32u = [1, 2, 3, 4, 5, 6];
        ExactCheckedIntegerSum.PrefixSumUncheckedInt32(i32u, i32u, pieceSize: 2);
        Assert.True(i32Exp.AsSpan().SequenceEqual(i32u));

        long[] i64 = [1L, 2L, 3L, 4L, 5L, 6L];
        long[] i64Exp = [1L, 3L, 6L, 10L, 15L, 21L];
        Assert.False(ExactCheckedIntegerSum.PrefixSumCheckedInt64(i64, i64, pieceSize: 2).Overflowed);
        Assert.True(i64Exp.AsSpan().SequenceEqual(i64));

        long[] i64u = [1L, 2L, 3L, 4L, 5L, 6L];
        ExactCheckedIntegerSum.PrefixSumUncheckedInt64(i64u, i64u, pieceSize: 2);
        Assert.True(i64Exp.AsSpan().SequenceEqual(i64u));

        AssertPartialOverlapRejected();
    }

    private static void AssertPartialOverlapRejected()
    {
        double[] dBuf = new double[5];
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumDouble(dBuf.AsSpan(0, 4), dBuf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumDouble(dBuf.AsSpan(1, 4), dBuf.AsSpan(0, 4)));

        float[] fBuf = new float[5];
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumFloat(fBuf.AsSpan(0, 4), fBuf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactFloatingPointSum.PrefixSumFloat(fBuf.AsSpan(1, 4), fBuf.AsSpan(0, 4)));

        int[] i32Buf = new int[5];
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt32(i32Buf.AsSpan(0, 4), i32Buf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt32(i32Buf.AsSpan(1, 4), i32Buf.AsSpan(0, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt32(i32Buf.AsSpan(0, 4), i32Buf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt32(i32Buf.AsSpan(1, 4), i32Buf.AsSpan(0, 4)));

        long[] i64Buf = new long[5];
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt64(i64Buf.AsSpan(0, 4), i64Buf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt64(i64Buf.AsSpan(1, 4), i64Buf.AsSpan(0, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt64(i64Buf.AsSpan(0, 4), i64Buf.AsSpan(1, 4)));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt64(i64Buf.AsSpan(1, 4), i64Buf.AsSpan(0, 4)));
    }

    [Fact]
    public void CheckedInt32SumAndPrefixSumHandleExtremesAndCancelBack()
    {
        (string Name, int Initial, int[] Values)[] cases =
        [
            ("Empty", 0, []),
            ("EmptyWithInitial", -7, []),
            ("SingleMax", 0, [int.MaxValue]),
            ("SingleMin", 0, [int.MinValue]),
            ("ExactMaxBoundary", 0, [int.MaxValue - 1, 1]),
            ("ExactMinBoundary", 0, [int.MinValue + 1, -1]),
            ("MinPlusMax", 0, [int.MinValue, int.MaxValue, 1]),
            ("PositiveOverflow", 0, [int.MaxValue, 1]),
            ("NegativeOverflow", 0, [int.MinValue, -1]),
            ("OverflowThenCancelPositive", 0, [int.MaxValue, 1, -1]),
            ("OverflowThenCancelNegative", 0, [int.MinValue, -1, 1]),
            ("DoubleOverflowReportsFirst", 0, [int.MaxValue, 1, -10, int.MinValue, -100]),
            ("CrossPieceOverflowThenCancel", 0, [int.MaxValue, 0, 0, 0, 1, -1, 0, 0]),
            ("InitialOverflow", int.MaxValue, [1, -1])
        ];

        foreach ((string name, int initial, int[] values) in cases)
        {
            foreach (int pieceSize in new[] { 1, 2, 3, 4, 1024 })
            {
                AssertCheckedInt32MatchesSequential($"{name}_p{pieceSize}", values, initial, pieceSize);
            }
        }
    }

    [Fact]
    public void CheckedInt64SumAndPrefixSumHandleExtremesAndCancelBack()
    {
        (string Name, long Initial, long[] Values)[] cases =
        [
            ("Empty", 0L, []),
            ("EmptyWithInitial", -7L, []),
            ("SingleMax", 0L, [long.MaxValue]),
            ("SingleMin", 0L, [long.MinValue]),
            ("ExactMaxBoundary", 0L, [long.MaxValue - 1L, 1L]),
            ("ExactMinBoundary", 0L, [long.MinValue + 1L, -1L]),
            ("MinPlusMax", 0L, [long.MinValue, long.MaxValue, 1L]),
            ("PositiveOverflow", 0L, [long.MaxValue, 1L]),
            ("NegativeOverflow", 0L, [long.MinValue, -1L]),
            ("OverflowThenCancelPositive", 0L, [long.MaxValue, 1L, -1L]),
            ("OverflowThenCancelNegative", 0L, [long.MinValue, -1L, 1L]),
            ("DoubleOverflowReportsFirst", 0L, [long.MaxValue, 1L, -10L, long.MinValue, -100L]),
            ("CrossPieceOverflowThenCancel", 0L, [long.MaxValue, 0L, 0L, 0L, 1L, -1L, 0L, 0L]),
            ("InitialOverflow", long.MaxValue, [1L, -1L])
        ];

        foreach ((string name, long initial, long[] values) in cases)
        {
            foreach (int pieceSize in new[] { 1, 2, 3, 4, 1024 })
            {
                AssertCheckedInt64MatchesSequential($"{name}_p{pieceSize}", values, initial, pieceSize);
            }
        }
    }

    [Fact]
    public void IntegerPieceSummariesAndRandomizedCheckedUncheckedMatchSequential()
    {
        int[] repeatedMinInt = new int[2048];
        Array.Fill(repeatedMinInt, int.MinValue);
        var i32Summary = ExactCheckedIntegerSum.SummarizeInt32Piece(repeatedMinInt);
        Assert.Equal(2048L * int.MinValue, i32Summary.Total);
        Assert.Equal(2048L * int.MinValue, i32Summary.MinPrefix);
        Assert.Equal(0L, i32Summary.MaxPrefix);

        long[] repeatedMinLong = new long[2048];
        Array.Fill(repeatedMinLong, long.MinValue);
        var i64Summary = ExactCheckedIntegerSum.SummarizeInt64Piece(repeatedMinLong);
        Assert.Equal((Int128)2048 * long.MinValue, i64Summary.Total);
        Assert.Equal((Int128)2048 * long.MinValue, i64Summary.MinPrefix);
        Assert.Equal(Int128.Zero, i64Summary.MaxPrefix);

        var rng = new DeterministicRandom(RandomSeed + 1UL);
        for (int trial = 0; trial < 20; trial++)
        {
            int length = rng.Next(0, 1500);
            int[] i32 = new int[length];
            long[] i64 = new long[length];
            for (int i = 0; i < length; i++)
            {
                i32[i] = trial % 2 == 0 ? rng.Next(-1000, 1001) : rng.Next(int.MinValue, int.MaxValue);
                i64[i] = trial % 2 == 0 ? rng.NextInt64(-1000L, 1001L) : unchecked((long)rng.NextUInt64());
            }

            int pieceSize = trial % 3 == 0 ? 17 : 1024;
            AssertCheckedInt32MatchesSequential($"RandI32_{trial}", i32, initial: 0, pieceSize);
            AssertCheckedInt64MatchesSequential($"RandI64_{trial}", i64, initial: 0L, pieceSize);
            AssertUncheckedInt32PrefixMatchesSequential(i32, initial: 123, pieceSize);
            AssertUncheckedInt64PrefixMatchesSequential(i64, initial: -456L, pieceSize);
        }

        Assert.Throws<ArgumentOutOfRangeException>(() => ExactCheckedIntegerSum.SumCheckedInt32([1], pieceSize: 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => ExactCheckedIntegerSum.SumCheckedInt64([1L], pieceSize: 0));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt32([1, 2], new int[1]));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumCheckedInt64([1L, 2L], new long[1]));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt32([1, 2], new int[1]));
        Assert.Throws<ArgumentException>(() => ExactCheckedIntegerSum.PrefixSumUncheckedInt64([1L, 2L], new long[1]));
    }

    private static double BitIncrementDistance(double value) => Math.BitIncrement(value) - value;

    private static ExactFloatingPointSum.DoubleRule BuildDoubleRule(double near, ReadOnlySpan<double> values)
    {
        var rule = ExactFloatingPointSum.CreateDoubleRule(near);
        foreach (ref readonly double value in values)
        {
            rule = ExactFloatingPointSum.ThenDouble(rule, value);
        }

        return rule;
    }

    private static ExactFloatingPointSum.SingleRule BuildSingleRule(float near, ReadOnlySpan<float> values)
    {
        var rule = ExactFloatingPointSum.CreateSingleRule(near);
        foreach (ref readonly float value in values)
        {
            rule = ExactFloatingPointSum.ThenSingle(rule, value);
        }

        return rule;
    }

    private static void AssertDoubleRuleMatchesSequential(double start, double[] values)
    {
        double expected = SequentialSumDouble(values, start);
        var rule = BuildDoubleRule(start, values);
        double actual = start;
        if (!ExactFloatingPointSum.TryApplyDouble(rule, ref actual))
        {
            actual = SequentialSumDouble(values, start);
        }

        AssertSameDoubleBits(expected, actual, $"Double rule start={start:R}, len={values.Length}");
    }

    private static void AssertSingleRuleMatchesSequential(float start, float[] values)
    {
        float expected = SequentialSumSingle(values, start);
        var rule = BuildSingleRule(start, values);
        float actual = start;
        if (!ExactFloatingPointSum.TryApplySingle(rule, ref actual))
        {
            actual = SequentialSumSingle(values, start);
        }

        AssertSameSingleBits(expected, actual, $"Single rule start={start:R}, len={values.Length}");
    }

    private static void AssertAllDoubleOperationsMatchSequential(string name, double[] values, double initial, int pieceSize)
    {
        double expectedSum = SequentialSumDouble(values, initial);
        double[] expectedPrefix = SequentialPrefixSumDouble(values, initial);
        double expectedAvg = SequentialSumDouble(values, 0.0) / (double)values.Length;

        foreach (bool adaptive in new[] { false, true })
        {
            var sumResult = ExactFloatingPointSum.SumDouble(values, initial, pieceSize, adaptive);
            AssertSameDoubleBits(expectedSum, sumResult.Value, $"{name} Sum adaptive={adaptive} p={pieceSize}");
            Assert.Equal(values.Length, sumResult.RuleAppliedElementCount + sumResult.ScalarFallbackElementCount);

            double[] actualPrefix = new double[values.Length];
            var prefixResult = ExactFloatingPointSum.PrefixSumDouble(values, actualPrefix, initial, pieceSize, adaptive);
            AssertSameDoubleBits(expectedSum, prefixResult.Value, $"{name} PrefixFinal adaptive={adaptive} p={pieceSize}");
            for (int i = 0; i < values.Length; i++)
            {
                AssertSameDoubleBits(expectedPrefix[i], actualPrefix[i], $"{name} Prefix[{i}] adaptive={adaptive} p={pieceSize}");
            }

            var avgResult = ExactFloatingPointSum.AverageDouble(values, pieceSize, adaptive);
            AssertSameDoubleBits(expectedAvg, avgResult.Value, $"{name} Average adaptive={adaptive} p={pieceSize}");
        }
    }

    private static void AssertAllSingleOperationsMatchSequential(string name, float[] values, float initial, int pieceSize)
    {
        float expectedSum = SequentialSumSingle(values, initial);
        float[] expectedPrefix = SequentialPrefixSumSingle(values, initial);
        float expectedAvg = SequentialSumSingle(values, 0.0f) / (float)values.Length;

        foreach (bool adaptive in new[] { false, true })
        {
            var sumResult = ExactFloatingPointSum.SumFloat(values, initial, pieceSize, adaptive);
            AssertSameSingleBits(expectedSum, sumResult.Value, $"{name} Sum adaptive={adaptive} p={pieceSize}");
            Assert.Equal(values.Length, sumResult.RuleAppliedElementCount + sumResult.ScalarFallbackElementCount);

            float[] actualPrefix = new float[values.Length];
            var prefixResult = ExactFloatingPointSum.PrefixSumFloat(values, actualPrefix, initial, pieceSize, adaptive);
            AssertSameSingleBits(expectedSum, prefixResult.Value, $"{name} PrefixFinal adaptive={adaptive} p={pieceSize}");
            for (int i = 0; i < values.Length; i++)
            {
                AssertSameSingleBits(expectedPrefix[i], actualPrefix[i], $"{name} Prefix[{i}] adaptive={adaptive} p={pieceSize}");
            }

            var avgResult = ExactFloatingPointSum.AverageFloat(values, pieceSize, adaptive);
            AssertSameSingleBits(expectedAvg, avgResult.Value, $"{name} Average adaptive={adaptive} p={pieceSize}");
        }
    }

    private static void AssertDotProductDoubleMatchesSequential(string name, double[] left, double[] right, double initial, int pieceSize)
    {
        double expected = initial;
        for (int i = 0; i < left.Length; i++)
        {
            expected += left[i] * right[i];
        }

        var fixedResult = ExactFloatingPointSum.DotProductDouble(left, right, initial, pieceSize, adaptiveSubPieces: false);
        var adaptiveResult = ExactFloatingPointSum.DotProductDouble(left, right, initial, pieceSize, adaptiveSubPieces: true);
        AssertSameDoubleBits(expected, fixedResult.Value, $"{name} fixed");
        AssertSameDoubleBits(expected, adaptiveResult.Value, $"{name} adaptive");
    }

    private static void AssertDotProductSingleMatchesSequential(string name, float[] left, float[] right, float initial, int pieceSize)
    {
        float expected = initial;
        for (int i = 0; i < left.Length; i++)
        {
            expected += left[i] * right[i];
        }

        var fixedResult = ExactFloatingPointSum.DotProductFloat(left, right, initial, pieceSize, adaptiveSubPieces: false);
        var adaptiveResult = ExactFloatingPointSum.DotProductFloat(left, right, initial, pieceSize, adaptiveSubPieces: true);
        AssertSameSingleBits(expected, fixedResult.Value, $"{name} fixed");
        AssertSameSingleBits(expected, adaptiveResult.Value, $"{name} adaptive");
    }

    private static void AssertOutOfRangeDoubleCase(string name, double[] values, int count)
    {
        double expected = SequentialSumDouble(values, 1.0);
        var fixedResult = ExactFloatingPointSum.SumDouble(values, 1.0, pieceSize: 1024, adaptiveSubPieces: false);
        var adaptiveResult = ExactFloatingPointSum.SumDouble(values, 1.0, pieceSize: 1024, adaptiveSubPieces: true);
        AssertSameDoubleBits(expected, fixedResult.Value, $"{name} fixed");
        AssertSameDoubleBits(expected, adaptiveResult.Value, $"{name} adaptive");
        Assert.Equal(count, fixedResult.ScalarFallbackElementCount);
        Assert.Equal(count, adaptiveResult.ScalarFallbackElementCount);
    }

    private static void AssertOutOfRangeSingleCase(string name, float[] values, int count)
    {
        float expected = SequentialSumSingle(values, 1.0f);
        var fixedResult = ExactFloatingPointSum.SumFloat(values, 1.0f, pieceSize: 1024, adaptiveSubPieces: false);
        var adaptiveResult = ExactFloatingPointSum.SumFloat(values, 1.0f, pieceSize: 1024, adaptiveSubPieces: true);
        AssertSameSingleBits(expected, fixedResult.Value, $"{name} fixed");
        AssertSameSingleBits(expected, adaptiveResult.Value, $"{name} adaptive");
        Assert.Equal(count, fixedResult.ScalarFallbackElementCount);
        Assert.Equal(count, adaptiveResult.ScalarFallbackElementCount);
    }

    private static void AssertCheckedInt32MatchesSequential(string name, int[] values, int initial, int pieceSize)
    {
        const int sentinel = unchecked((int)0xDEADBEEF);
        int[] expectedPrefix = new int[values.Length];
        int[] actualPrefix = new int[values.Length];
        Array.Fill(expectedPrefix, sentinel);
        Array.Fill(actualPrefix, sentinel);

        bool expectedOverflowed = false;
        int expectedOverflowIndex = -1;
        int expectedSum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            try
            {
                expectedSum = checked(expectedSum + values[i]);
                expectedPrefix[i] = expectedSum;
            }
            catch (OverflowException)
            {
                expectedOverflowed = true;
                expectedOverflowIndex = i;
                break;
            }
        }

        var sumResult = ExactCheckedIntegerSum.SumCheckedInt32(values, initial, pieceSize);
        var prefixResult = ExactCheckedIntegerSum.PrefixSumCheckedInt32(values, actualPrefix, initial, pieceSize);
        Assert.Equal(expectedOverflowed, sumResult.Overflowed);
        Assert.Equal(expectedOverflowIndex, sumResult.FirstOverflowIndex);
        Assert.Equal(expectedOverflowed, prefixResult.Overflowed);
        Assert.Equal(expectedOverflowIndex, prefixResult.FirstOverflowIndex);
        if (!expectedOverflowed)
        {
            Assert.Equal(expectedSum, sumResult.Value);
            Assert.Equal(expectedSum, prefixResult.Value);
        }

        Assert.True(expectedPrefix.AsSpan().SequenceEqual(actualPrefix), $"Checked Int32 prefix mismatch in {name}");
    }

    private static void AssertCheckedInt64MatchesSequential(string name, long[] values, long initial, int pieceSize)
    {
        const long sentinel = unchecked((long)0xDEAD_BEEF_CAFE_BABEUL);
        long[] expectedPrefix = new long[values.Length];
        long[] actualPrefix = new long[values.Length];
        Array.Fill(expectedPrefix, sentinel);
        Array.Fill(actualPrefix, sentinel);

        bool expectedOverflowed = false;
        int expectedOverflowIndex = -1;
        long expectedSum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            try
            {
                expectedSum = checked(expectedSum + values[i]);
                expectedPrefix[i] = expectedSum;
            }
            catch (OverflowException)
            {
                expectedOverflowed = true;
                expectedOverflowIndex = i;
                break;
            }
        }

        var sumResult = ExactCheckedIntegerSum.SumCheckedInt64(values, initial, pieceSize);
        var prefixResult = ExactCheckedIntegerSum.PrefixSumCheckedInt64(values, actualPrefix, initial, pieceSize);
        Assert.Equal(expectedOverflowed, sumResult.Overflowed);
        Assert.Equal(expectedOverflowIndex, sumResult.FirstOverflowIndex);
        Assert.Equal(expectedOverflowed, prefixResult.Overflowed);
        Assert.Equal(expectedOverflowIndex, prefixResult.FirstOverflowIndex);
        if (!expectedOverflowed)
        {
            Assert.Equal(expectedSum, sumResult.Value);
            Assert.Equal(expectedSum, prefixResult.Value);
        }

        Assert.True(expectedPrefix.AsSpan().SequenceEqual(actualPrefix), $"Checked Int64 prefix mismatch in {name}");
    }

    private static void AssertUncheckedInt32PrefixMatchesSequential(int[] values, int initial, int pieceSize)
    {
        int[] expected = new int[values.Length];
        int sum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            sum = unchecked(sum + values[i]);
            expected[i] = sum;
        }

        int[] actual = new int[values.Length];
        int actualSum = ExactCheckedIntegerSum.PrefixSumUncheckedInt32(values, actual, initial, pieceSize);
        Assert.Equal(sum, actualSum);
        Assert.True(expected.AsSpan().SequenceEqual(actual));
    }

    private static void AssertUncheckedInt64PrefixMatchesSequential(long[] values, long initial, int pieceSize)
    {
        long[] expected = new long[values.Length];
        long sum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            sum = unchecked(sum + values[i]);
            expected[i] = sum;
        }

        long[] actual = new long[values.Length];
        long actualSum = ExactCheckedIntegerSum.PrefixSumUncheckedInt64(values, actual, initial, pieceSize);
        Assert.Equal(sum, actualSum);
        Assert.True(expected.AsSpan().SequenceEqual(actual));
    }

    private static double[] GenerateRandomDoubles(DeterministicRandom rng, int length, int mode)
    {
        double[] values = new double[length];
        double ulp1024 = Math.BitIncrement(1024.0) - 1024.0;
        foreach (ref double value in values.AsSpan())
        {
            value = mode switch
            {
                0 => (rng.Next(-3, 4) + (rng.Next(0, 4) * 0.5)) * ulp1024,
                1 => (rng.NextDouble() - 0.5) * 40.0,
                2 => BitConverter.Int64BitsToDouble(
                    unchecked((long)(
                        ((ulong)rng.Next(0, 2) << 63) |
                        ((ulong)rng.Next(0, 60) << 52) |
                        (uint)rng.NextInt32()))),
                _ => (rng.NextDouble() - 0.5) * BitConverter.Int64BitsToDouble((long)(rng.Next(-60, 60) + 1023) << 52)
            };
        }

        return values;
    }

    private static float[] GenerateRandomFloats(DeterministicRandom rng, int length, int mode)
    {
        float[] values = new float[length];
        float ulp1024 = MathF.BitIncrement(1024.0f) - 1024.0f;
        foreach (ref float value in values.AsSpan())
        {
            value = mode switch
            {
                0 => (rng.Next(-3, 4) + (rng.Next(0, 4) * 0.5f)) * ulp1024,
                1 => (float)((rng.NextDouble() - 0.5) * 40.0),
                2 => BitConverter.Int32BitsToSingle(
                    (rng.Next(0, 2) << 31) |
                    (rng.Next(0, 40) << 23) |
                    (rng.NextInt32() & 0x007F_FFFF)),
                _ => (float)((rng.NextDouble() - 0.5) * BitConverter.Int64BitsToDouble((long)(rng.Next(-30, 30) + 1023) << 52))
            };
        }

        return values;
    }

    private sealed class DeterministicRandom(ulong seed)
    {
        private ulong state = seed;

        public ulong NextUInt64()
        {
            ulong z = state += 0x9E37_79B9_7F4A_7C15UL;
            z = (z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D0_49BB_1331_11EBUL;
            return z ^ (z >> 31);
        }

        public int Next(int minInclusive, int maxExclusive) =>
            minInclusive + (int)(NextUInt64() % (ulong)((long)maxExclusive - minInclusive));

        public long NextInt64(long minInclusive, long maxExclusive) =>
            minInclusive + (long)(NextUInt64() % (ulong)(maxExclusive - minInclusive));

        public int NextInt32() => unchecked((int)NextUInt64());

        public double NextDouble() => (NextUInt64() >> 11) * (1.0 / (1UL << 53));
    }

    private static double SequentialSumDouble(ReadOnlySpan<double> values, double initial)
    {
        double sum = initial;
        foreach (ref readonly double value in values)
        {
            sum += value;
        }

        return sum;
    }

    private static double[] SequentialPrefixSumDouble(ReadOnlySpan<double> values, double initial)
    {
        double[] prefix = new double[values.Length];
        double sum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            sum += values[i];
            prefix[i] = sum;
        }

        return prefix;
    }

    private static float SequentialSumSingle(ReadOnlySpan<float> values, float initial)
    {
        float sum = initial;
        foreach (ref readonly float value in values)
        {
            sum += value;
        }

        return sum;
    }

    private static float[] SequentialPrefixSumSingle(ReadOnlySpan<float> values, float initial)
    {
        float[] prefix = new float[values.Length];
        float sum = initial;
        for (int i = 0; i < values.Length; i++)
        {
            sum += values[i];
            prefix[i] = sum;
        }

        return prefix;
    }

    private static void AssertSameDoubleBits(double expected, double actual, string context)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual), $"{context}: expected NaN, got {actual:R}");
            return;
        }

        long expectedBits = BitConverter.DoubleToInt64Bits(expected);
        long actualBits = BitConverter.DoubleToInt64Bits(actual);
        Assert.True(expectedBits == actualBits, $"{context}: expected {expected:R} (0x{expectedBits:X16}), got {actual:R} (0x{actualBits:X16})");
    }

    private static void AssertSameSingleBits(float expected, float actual, string context)
    {
        if (float.IsNaN(expected))
        {
            Assert.True(float.IsNaN(actual), $"{context}: expected NaN, got {actual:R}");
            return;
        }

        int expectedBits = BitConverter.SingleToInt32Bits(expected);
        int actualBits = BitConverter.SingleToInt32Bits(actual);
        Assert.True(expectedBits == actualBits, $"{context}: expected {expected:R} (0x{expectedBits:X8}), got {actual:R} (0x{actualBits:X8})");
    }
}
