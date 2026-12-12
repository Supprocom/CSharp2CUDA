using System.Collections.Immutable;
using Supprocom.CSharp2CUDA.ParityHarness;
using Supprocom.CSharp2CUDA.Runtime;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

/// <summary>Every test here launches kernels, so every test is Category Gpu; the Supervisor runs them at the gate.</summary>
[Trait("Category", "Gpu")]
public sealed class ParityGpuTests(ITestOutputHelper output)
{
    [Fact]
    public void SmokeIntAdd()
    {
        var result = ParityRunner.Run(ParityCatalog.ById("op.int.add"), new ParityOptions { Count = 1000 });

        Write(result);
        AssertSound(result);
        Assert.Equal(0, result.Mismatches);
        Assert.Equal(result.Inputs, result.Compared);
    }

    [Fact]
    public void SmokeDoubleSin()
    {
        var result = ParityRunner.Run(ParityCatalog.ById("math.Math.Sin.double"), new ParityOptions { Count = 1000 });

        Write(result);
        AssertSound(result);
    }

    [Fact]
    public void SmokeConversion()
    {
        var result = ParityRunner.Run(ParityCatalog.ById("conv.double.int"), new ParityOptions { Count = 1000 });

        Write(result);
        AssertSound(result);
        Assert.Equal(0, result.Mismatches);
    }

    [Fact]
    public void ContractingMultiplyAddIsReportedAsMismatchesAndExactMathAsNone()
    {
        var parityCase = ParityCaseFactory.OneLine(
            "proof.double.muladd",
            "proof",
            "proof",
            [ParityType.F64, ParityType.F64, ParityType.F64],
            ParityType.F64,
            "a * b + c");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 4096 });

        var exact = ParityRunner.Run(parityCase, inputs, new ParityOptions());
        // --fmad=true turns a * b + c into one fused multiply-add: a deliberately wrong translation.
        var contracted = ParityRunner.Run(
            parityCase,
            inputs,
            new ParityOptions
            {
                MathMode = CudaMathMode.None,
                ExtraCompilerOptions = ["--fmad=true"],
            });

        Write(exact);
        Write(contracted);
        AssertSound(exact);
        AssertSound(contracted);
        Assert.Equal(0, exact.Mismatches);
        Assert.True(contracted.Mismatches > 0, "A contracted a * b + c must differ from the CPU in some inputs.");
        Assert.NotEmpty(contracted.FirstMismatches);
        Assert.True(contracted.MaxUlp > 0);
        Assert.Equal(exact.InputSha256, contracted.InputSha256);
        foreach (var mismatch in contracted.FirstMismatches)
        {
            Assert.NotEqual(mismatch.CpuBits, mismatch.GpuBits);
            Assert.Equal(3, mismatch.InputBits.Length);
        }
    }

    [Fact]
    public void TheReportedBitsAreTheTwoRoundingsOfMultiplyAdd()
    {
        // Each reported mismatch must show the CPU's two-rounding result and the device's one-rounding (fused) result, so the
        // report names the difference correctly in both columns.
        var parityCase = ParityCaseFactory.OneLine(
            "proof.double.muladd.swapped",
            "proof",
            "proof",
            [ParityType.F64, ParityType.F64, ParityType.F64],
            ParityType.F64,
            "a * b + c");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 4096, Seed = 99 });
        var options = new ParityOptions { MathMode = CudaMathMode.None, ExtraCompilerOptions = ["--fmad=true"] };

        var result = ParityRunner.Run(parityCase, inputs, options);

        AssertSound(result);
        foreach (var mismatch in result.FirstMismatches)
        {
            var fused = Math.FusedMultiplyAdd(
                BitConverter.UInt64BitsToDouble(mismatch.InputBits[0]),
                BitConverter.UInt64BitsToDouble(mismatch.InputBits[1]),
                BitConverter.UInt64BitsToDouble(mismatch.InputBits[2]));
            var separate = (BitConverter.UInt64BitsToDouble(mismatch.InputBits[0]) * BitConverter.UInt64BitsToDouble(mismatch.InputBits[1]))
                + BitConverter.UInt64BitsToDouble(mismatch.InputBits[2]);
            if (!double.IsNaN(fused) && !double.IsNaN(separate))
            {
                Assert.Equal(BitConverter.DoubleToUInt64Bits(separate), mismatch.CpuBits);
                Assert.Equal(BitConverter.DoubleToUInt64Bits(fused), mismatch.GpuBits);
            }
        }
    }

    [Fact]
    public void BothSidesRunTheSameInputs()
    {
        var results = ParityRunner.RunBatch(
            [ParityCatalog.ById("op.int.add"), ParityCatalog.ById("op.double.mul"), ParityCatalog.ById("conv.long.float")],
            new ParityOptions { Count = 500 });

        foreach (var result in results)
        {
            Write(result);
            AssertSound(result);
            Assert.Equal(result.InputSha256, result.CpuInputSha256);
            Assert.Equal(result.InputSha256, result.GpuInputSha256);
        }
    }

    [Fact]
    public void ARunOfEveryCaseWritesTheJsonLinesAndTheTable()
    {
        var results = ParityRunAll.Run(ParityCatalog.All, new ParityOptions(), onResult: Write);

        output.WriteLine(ParityReport.Table(results));
        var directory = Environment.GetEnvironmentVariable("PARITY_REPORT_DIRECTORY");
        if (!string.IsNullOrEmpty(directory))
        {
            // Only when asked for: the Supervisor sets it to keep the run as files.
            Directory.CreateDirectory(directory);
            File.WriteAllLines(Path.Combine(directory, "parity-results.jsonl"), results.Select(ParityJson.ToLine));
            File.WriteAllText(Path.Combine(directory, "parity-summary.txt"), ParityReport.Table(results));
        }

        Assert.Equal(ParityCatalog.All.Length, results.Count);
        foreach (var result in results)
        {
            Assert.True(result.Ran, $"{result.CaseId}: {result.Error}");
            Assert.True(result.InputShaAgrees, $"{result.CaseId}: the CPU and GPU did not run the same inputs");
            Assert.Equal(result.Inputs, result.Compared + result.CpuThrew);
        }
    }

    private void Write(ParityResult result) => output.WriteLine(ParityJson.ToLine(result));

    private static void AssertSound(ParityResult result)
    {
        Assert.True(result.Ran, result.Error);
        Assert.True(result.InputShaAgrees);
        Assert.Equal(result.InputSha256, result.CpuInputSha256);
        Assert.Equal(result.Inputs, result.Compared + result.CpuThrew);
    }
}
