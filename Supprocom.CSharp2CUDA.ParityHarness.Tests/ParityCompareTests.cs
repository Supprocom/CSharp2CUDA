using System.Collections.Immutable;
using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

/// <summary>The comparison itself, on made-up device results, so its classes are checked without a GPU.</summary>
public sealed class ParityCompareTests
{
    private static ParityCase Case(ParityType returns) =>
        ParityCaseFactory.OneLine("test.compare", "test", "test", [ParityType.F64], returns, "a");

    private static ParityResult Compare(ParityCase parityCase, ulong[] cpu, ulong[] gpu, bool[]? threw = null)
    {
        var inputs = ParityInputs.Create([ParityType.F64], default, new ParityOptions { Count = 0 });
        var threwFlags = threw ?? new bool[cpu.Length];
        var run = new ParityCpuRun
        {
            Results = cpu,
            Threw = threwFlags,
            Called = [new ulong[cpu.Length]],
        };
        var safe = run.SafeIndices();
        var gpuSafe = safe.Select(index => gpu[index]).ToArray();
        var baseline = new ParityResult
        {
            CaseId = parityCase.Id,
            Category = parityCase.Category,
            Signature = parityCase.Signature,
            Inputs = cpu.Length,
            Compared = 0,
            Mismatches = 0,
            BothNaNPayloadDiffers = 0,
            InputSha256 = inputs.Sha256,
        };
        return ParityRunner.Compare(parityCase, baseline, inputs, safe, run, gpuSafe);
    }

    [Fact]
    public void EqualBitsAreNotMismatchesAndDifferentBitsAre()
    {
        var one = BitConverter.DoubleToUInt64Bits(1.0);

        var result = Compare(Case(ParityType.F64), [one, one, one], [one, one + 1, one + 5]);

        Assert.Equal(3, result.Compared);
        Assert.Equal(2, result.Mismatches);
        Assert.Equal(5UL, result.MaxUlp);
        Assert.Equal(2, result.FirstMismatches.Length);
        Assert.Equal(one, result.FirstMismatches[0].CpuBits);
        Assert.Equal(one + 1, result.FirstMismatches[0].GpuBits);
        Assert.Equal(1UL, result.FirstMismatches[0].UlpDistance);
    }

    [Fact]
    public void ANaNOnBothSidesWithDifferentPayloadsIsItsOwnClass()
    {
        var quiet = 0x7FF8_0000_0000_0000UL;
        var payload = 0x7FF8_0000_0000_0001UL;
        var negative = 0xFFF8_0000_0000_0000UL;

        var result = Compare(Case(ParityType.F64), [quiet, quiet, quiet], [quiet, payload, negative]);

        Assert.Equal(0, result.Mismatches);
        Assert.Equal(2, result.BothNaNPayloadDiffers);
        Assert.Equal(2, result.FirstNaNPayloadDifferences.Length);
        Assert.Null(result.MaxUlp);
    }

    [Fact]
    public void ANaNOnOneSideOnlyIsAMismatchWithoutAnUlpDistance()
    {
        var one = BitConverter.DoubleToUInt64Bits(1.0);
        var nan = BitConverter.DoubleToUInt64Bits(double.NaN);

        var result = Compare(Case(ParityType.F64), [one, nan], [nan, one]);

        Assert.Equal(2, result.Mismatches);
        Assert.Equal(0, result.BothNaNPayloadDiffers);
        Assert.All(result.FirstMismatches, static mismatch => Assert.Null(mismatch.UlpDistance));
    }

    [Fact]
    public void OnlyTheFirstTwentyMismatchesAreKeptButAllAreCounted()
    {
        var cpu = Enumerable.Repeat(0UL, 50).ToArray();
        var gpu = Enumerable.Repeat(1UL, 50).ToArray();

        var result = Compare(Case(ParityType.I64), cpu, gpu);

        Assert.Equal(50, result.Mismatches);
        Assert.Equal(20, result.FirstMismatches.Length);
        Assert.Null(result.MaxUlp);
    }

    [Fact]
    public void InputsOnWhichTheCpuThrewAreLeftOut()
    {
        var result = Compare(Case(ParityType.I64), [1, 2, 3], [1, 99, 3], [false, true, false]);

        Assert.Equal(2, result.Compared);
        Assert.Equal(0, result.Mismatches);
    }

    [Fact]
    public void AMismatchCarriesTheInputBitsAndText()
    {
        var result = Compare(Case(ParityType.I64), [7], [8]);

        Assert.True(result.FirstMismatches.Length == 1);
        var mismatch = result.FirstMismatches[0];
        Assert.True(mismatch.InputBits.Length == 1);
        Assert.Contains("0x", mismatch.InputText[0], StringComparison.Ordinal);
        Assert.Contains("7", mismatch.CpuText, StringComparison.Ordinal);
        Assert.Contains("8", mismatch.GpuText, StringComparison.Ordinal);
    }
}
