using System.Collections.Immutable;
using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

public sealed class ParityInputsTests
{
    [Fact]
    public void TheSameSeedGivesTheSameInputsAndDigest()
    {
        foreach (var parityCase in ParityCatalog.All.Take(40))
        {
            var first = ParityInputs.Create(parityCase, new ParityOptions { Count = 300 });
            var second = ParityInputs.Create(parityCase, new ParityOptions { Count = 300 });

            Assert.Equal(first.Sha256, second.Sha256, StringComparer.Ordinal);
            Assert.Equal(first.Count, second.Count);
            for (var parameter = 0; parameter < parityCase.Parameters.Length; parameter++)
                Assert.True(first.Column(parameter).SequenceEqual(second.Column(parameter)));
        }
    }

    [Fact]
    public void ADifferentSeedOrCountChangesTheDigest()
    {
        var parityCase = ParityCatalog.ById("op.int.add");
        var baseline = ParityInputs.Create(parityCase, new ParityOptions { Count = 300 });

        Assert.NotEqual(baseline.Sha256, ParityInputs.Create(parityCase, new ParityOptions { Count = 300, Seed = 7 }).Sha256, StringComparer.Ordinal);
        Assert.NotEqual(baseline.Sha256, ParityInputs.Create(parityCase, new ParityOptions { Count = 301 }).Sha256, StringComparer.Ordinal);
    }

    [Fact]
    public void TheSeededGeneratorIsFixed()
    {
        // SplitMix64 reference values: the generator must not change between runtimes or releases.
        var random = new ParityRandom(0);

        Assert.Equal(0xE220A8397B1DCDAFUL, random.NextBits());
        Assert.Equal(0x6E789E6AA1B965F4UL, random.NextBits());
    }

    [Fact]
    public void TheEdgeCrossProductIsCappedAtCountAndEveryEdgeStillAppears()
    {
        var parityCase = ParityCatalog.ById("op.double.add");
        var edges = ParityInputs.Create([ParityType.F64], default, new ParityOptions { Count = 0 });
        var edgeCount = edges.Count;
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 500 });

        // The core cross is 22 x 22 (the largest square under 500), then one covering pass of every edge, then 500 random tuples.
        Assert.Equal((22 * 22) + edgeCount + 500, inputs.Count);
        var firstParameter = Enumerable.Range(0, (22 * 22) + edgeCount).Select(index => inputs.Bits(0, index)).ToHashSet();
        var secondParameter = Enumerable.Range(0, (22 * 22) + edgeCount).Select(index => inputs.Bits(1, index)).ToHashSet();
        for (var index = 0; index < edgeCount; index++)
        {
            Assert.Contains(edges.Bits(0, index), firstParameter);
            Assert.Contains(edges.Bits(0, index), secondParameter);
        }
    }

    [Fact]
    public void ASmallEdgeCrossProductIsEnumeratedInFull()
    {
        var inputs = ParityInputs.Create([ParityType.Bool, ParityType.Bool], default, new ParityOptions { Count = 10 });

        // The 2 x 2 core cross, a covering pass of 2, then 10 random tuples.
        Assert.Equal(4 + 2 + 10, inputs.Count);
        var seen = new HashSet<(ulong, ulong)>();
        for (var index = 0; index < 4; index++)
            _ = seen.Add((inputs.Bits(0, index), inputs.Bits(1, index)));
        Assert.Equal(4, seen.Count);
    }

    [Fact]
    public void TheCoreCrossReachesTheValuesThatTrap()
    {
        var inputs = ParityInputs.Create([ParityType.I32, ParityType.I32], default, new ParityOptions { Count = 4096 });
        var pairs = Enumerable.Range(0, inputs.Count).Select(index => (inputs.Bits(0, index), inputs.Bits(1, index))).ToHashSet();

        Assert.Contains((0x8000_0000UL, 0xFFFF_FFFFUL), pairs); // int.MinValue and -1
        Assert.Contains((1UL, 0UL), pairs);
    }

    [Fact]
    public void EdgeValuesIncludeTheSpecialFloatingPointValues()
    {
        var doubles = ParityInputs.Create([ParityType.F64], default, new ParityOptions { Count = 0 });
        var values = Enumerable.Range(0, doubles.Count).Select(index => doubles.Bits(0, index)).ToHashSet();

        Assert.Contains(BitConverter.DoubleToUInt64Bits(-0.0), values);
        Assert.Contains(BitConverter.DoubleToUInt64Bits(double.NaN), values);
        Assert.Contains(BitConverter.DoubleToUInt64Bits(double.NegativeInfinity), values);
        Assert.Contains(BitConverter.DoubleToUInt64Bits(double.Epsilon), values);
        Assert.Contains(0x000F_FFFF_FFFF_FFFFUL, values);
        Assert.Contains(BitConverter.DoubleToUInt64Bits(double.MaxValue), values);
        Assert.Contains(BitConverter.DoubleToUInt64Bits(2147483649.0), values);
    }

    [Fact]
    public void ADomainLimitsEdgeAndRandomValues()
    {
        var inputs = ParityInputs.Create([ParityType.I32], [new ParityDomain(-3, 100)], new ParityOptions { Count = 2000 });

        for (var index = 0; index < inputs.Count; index++)
        {
            var value = ParityTypes.ToSigned(ParityType.I32, inputs.Bits(0, index));
            Assert.InRange(value, -3, 100);
        }
    }

    [Fact]
    public void TheDigestCoversTheTypesAndTheValues()
    {
        var asInt = ParityInputs.Create([ParityType.I32], default, new ParityOptions { Count = 5 });
        var asUInt = ParityInputs.Create([ParityType.U32], default, new ParityOptions { Count = 5 });

        Assert.NotEqual(asInt.Sha256, asUInt.Sha256, StringComparer.Ordinal);
        Assert.Equal(asInt.Sha256, ParityInputs.Digest(asInt.Types, [.. Enumerable.Range(0, 1).Select(_ => asInt.Column(0).ToArray())]));
    }

    [Fact]
    public void PackedValuesRoundTrip()
    {
        foreach (var type in ParityTypes.All)
        {
            var edges = ParityInputs.Create([type], default, new ParityOptions { Count = 50 }).Column(0).ToArray();

            Assert.Equal(edges, ParityTypes.Unpack(type, ParityTypes.Pack(type, edges)));
        }
    }

    [Fact]
    public void UlpDistanceCountsRepresentableValues()
    {
        var one = BitConverter.DoubleToUInt64Bits(1.0);

        Assert.Equal(1UL, ParityTypes.UlpDistance(ParityType.F64, one, one + 1));
        Assert.Equal(3UL, ParityTypes.UlpDistance(ParityType.F64, one + 3, one));
        Assert.Equal(1UL, ParityTypes.UlpDistance(ParityType.F32, BitConverter.SingleToUInt32Bits(1.0f), BitConverter.SingleToUInt32Bits(1.0f) + 1));
        Assert.Equal(2UL, ParityTypes.UlpDistance(ParityType.F32, BitConverter.SingleToUInt32Bits(-0.0f) + 1, BitConverter.SingleToUInt32Bits(0.0f)));
        Assert.Null(ParityTypes.UlpDistance(ParityType.F64, BitConverter.DoubleToUInt64Bits(double.NaN), one));
        Assert.Null(ParityTypes.UlpDistance(ParityType.I32, 1, 2));
    }
}
