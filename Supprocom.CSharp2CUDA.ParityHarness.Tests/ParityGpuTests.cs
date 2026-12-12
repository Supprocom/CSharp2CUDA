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

    private static ParityCase MulAdd(string id) => ParityCaseFactory.OneLine(
        id,
        "proof",
        "proof",
        [ParityType.F64, ParityType.F64, ParityType.F64],
        ParityType.F64,
        "a * b + c");

    [Fact]
    public void EmittedArithmeticIsImmuneToFmad()
    {
        // The translator emits __dmul_rn and __dadd_rn, which the compiler never contracts, so --fmad=true changes nothing.
        // This pins that, because the exact-math guard cannot detect --fmad.
        var parityCase = MulAdd("proof.double.muladd.fmad");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 4096 });

        var result = ParityRunner.Run(
            parityCase,
            inputs,
            new ParityOptions { MathMode = CudaMathMode.None, ExtraCompilerOptions = ["--fmad=true"] });

        Write(result);
        AssertSound(result);
        Assert.Equal(0, result.Mismatches);
    }

    [Fact]
    public void AMutatedDeviceFunctionIsReportedAndTheUnmutatedOneIsNot()
    {
        var parityCase = MulAdd("proof.double.muladd.mutation");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 4096 });
        var applied = false;

        var clean = ParityRunner.Run(parityCase, inputs, new ParityOptions());
        // A wrong translation: every device add becomes a subtract.
        var mutated = ParityRunner.Run(
            parityCase,
            inputs,
            new ParityOptions
            {
                CudaSourceTransform = text =>
                {
                    var changed = text.Replace("__dadd_rn(", "__dsub_rn(", StringComparison.Ordinal);
                    applied = !string.Equals(changed, text, StringComparison.Ordinal);
                    return changed;
                },
            });

        Write(clean);
        Write(mutated);
        AssertSound(clean);
        AssertSound(mutated);
        Assert.True(applied, "The emitted text has no __dadd_rn call to mutate.");
        Assert.Equal(0, clean.Mismatches);
        Assert.True(mutated.Mismatches > 0);
        Assert.NotEmpty(mutated.FirstMismatches);
        Assert.Equal(clean.InputSha256, mutated.InputSha256);
        foreach (var mismatch in mutated.FirstMismatches)
        {
            var left = BitConverter.UInt64BitsToDouble(mismatch.InputBits[0]) * BitConverter.UInt64BitsToDouble(mismatch.InputBits[1]);
            var expected = left + BitConverter.UInt64BitsToDouble(mismatch.InputBits[2]);
            Assert.Equal(BitConverter.DoubleToUInt64Bits(expected), mismatch.CpuBits);
            Assert.NotEqual(mismatch.CpuBits, mismatch.GpuBits);
        }
    }

    [Fact]
    public void FastMathIsReportedWithALargeUlpDistanceAndExactMathIsNot()
    {
        var parityCase = ParityCatalog.ById("math.MathF.Sin.float");
        var inputs = ParityInputs.Create(parityCase, new ParityOptions { Count = 4096 });

        var exact = ParityRunner.Run(parityCase, inputs, new ParityOptions());
        // The exact-math guard is turned off so the module compiles; __sinf replaces sinf.
        var fast = ParityRunner.Run(
            parityCase,
            inputs,
            new ParityOptions
            {
                MathMode = CudaMathMode.None,
                ExtraCompilerOptions = ["--use_fast_math"],
                RequireExactMathOptions = false,
            });

        Write(exact);
        Write(fast);
        AssertSound(exact);
        AssertSound(fast);
        Assert.True(exact.MaxUlp is null or <= 3, $"ExactMath MathF.Sin max ulp {exact.MaxUlp}");
        Assert.True(fast.Mismatches > exact.Mismatches);
        Assert.True(fast.MaxUlp > 1000, $"fast math max ulp {fast.MaxUlp}");
    }

    [Theory]
    [InlineData("math.Math.ILogB.double")]
    [InlineData("math.MathF.ILogB.float")]
    public void ILogBMatchesDotNetIncludingNaN(string id)
    {
        var result = ParityRunner.Run(ParityCatalog.ById(id), new ParityOptions());

        Write(result);
        AssertSound(result);
        Assert.Equal(0, result.Mismatches);
    }

    [Theory]
    [InlineData("operators")]
    [InlineData("conversions")]
    [InlineData("intrinsics")]
    public void ExactCategoriesHaveNoMismatches(string category)
    {
        var cases = ParityCatalog.All.Where(item => string.Equals(item.Category, category, StringComparison.Ordinal)).ToList();

        var results = ParityRunAll.Run(cases, new ParityOptions(), onResult: Write);

        output.WriteLine(ParityReport.Table(results));
        // NaN results with different payloads are counted apart (BothNaNPayloadDiffers) and are not asserted here.
        var failing = results.Where(result => !result.Ran || result.Mismatches > 0 || !result.InputShaAgrees).Select(result => result.CaseId + ": " + (result.Error ?? result.Mismatches + " mismatches")).ToList();
        Assert.True(failing.Count == 0, string.Join(Environment.NewLine, failing));
        Assert.Equal(cases.Count, results.Count);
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
