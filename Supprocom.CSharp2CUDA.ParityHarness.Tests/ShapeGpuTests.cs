using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

/// <summary>Every test here launches kernels, so every test is Category Gpu; the Supervisor runs them at the gate.</summary>
[Trait("Category", "Gpu")]
public sealed class ShapeGpuTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData("arr.sum.int.Array")]
    [InlineData("arr.dot.float")]
    [InlineData("arr.scale.double")]
    [InlineData("arr.zeromax.long")]
    [InlineData("struct.mixed.step")]
    [InlineData("struct.packed.swap")]
    [InlineData("corpus.GenericSelect.Choose<int>")]
    public void Smoke(string id)
    {
        var result = ShapeRunner.Run(ShapeCatalog.ById(id), new ParityOptions { Count = 1000 });

        output.WriteLine(ParityJson.ToLine(result));
        Assert.True(result.Ran, result.Error);
        Assert.True(result.InputShaAgrees);
        Assert.Equal(result.Inputs, result.Compared + result.CpuThrew);
    }

    [Fact]
    public void AMutatedKernelIsCaughtInTheArrayOutput()
    {
        var shapeCase = ShapeCatalog.ById("arr.scale.double");
        var clean = ShapeRunner.Run(shapeCase, new ParityOptions { Count = 300 });
        var mutated = ShapeRunner.Run(
            shapeCase,
            new ParityOptions
            {
                Count = 300,
                CudaSourceTransform = static text => text.Replace("__dmul_rn(", "__dadd_rn(", StringComparison.Ordinal),
            });

        output.WriteLine(ParityJson.ToLine(clean));
        output.WriteLine(ParityJson.ToLine(mutated));
        Assert.Equal(0, clean.Mismatches);
        Assert.True(mutated.Mismatches > 0);
    }

    [Fact]
    public void ARunOfEveryChunkTwoCaseWritesTheJsonLinesAndTheTable()
    {
        var results = new List<ParityResult>();
        foreach (var group in ShapeCatalog.Groups)
        {
            foreach (var result in ShapeRunner.RunBatch([.. ShapeCatalog.InGroup(group)], new ParityOptions()))
            {
                output.WriteLine(ParityJson.ToLine(result));
                results.Add(result);
            }
        }

        output.WriteLine(ParityReport.Table(results));
        var directory = Environment.GetEnvironmentVariable("PARITY_REPORT_DIRECTORY");
        if (!string.IsNullOrEmpty(directory))
        {
            // Only when asked for: the Supervisor sets it to keep the run as files.
            Directory.CreateDirectory(directory);
            File.WriteAllLines(Path.Combine(directory, "parity-shape-results.jsonl"), results.Select(ParityJson.ToLine));
            File.WriteAllText(Path.Combine(directory, "parity-shape-summary.txt"), ParityReport.Table(results));
        }

        Assert.Equal(ShapeCatalog.All.Length, results.Count);
        foreach (var result in results.ToArray())
        {
            Assert.True(result.Ran, $"{result.CaseId}: {result.Error}");
            Assert.True(result.InputShaAgrees, $"{result.CaseId}: the CPU and GPU did not run the same inputs");
            Assert.Equal(result.Inputs, result.Compared + result.CpuThrew);
        }
    }

    [Fact]
    public void ArrayAndStructCasesHaveNoMismatches()
    {
        // Every chunk 2 case is plain IEEE arithmetic in a fixed order or integer work, so all of them are bit-exact on the device.
        // NaN results with different payloads are counted apart (BothNaNPayloadDiffers) and are not asserted here.
        var failing = new List<string>();
        foreach (var group in ShapeCatalog.Groups)
        {
            foreach (var result in ShapeRunner.RunBatch([.. ShapeCatalog.InGroup(group)], new ParityOptions()))
            {
                output.WriteLine(ParityJson.ToLine(result));
                if (!result.Ran || result.Mismatches > 0)
                    failing.Add(result.CaseId + ": " + (result.Error ?? result.Mismatches.ToString(System.Globalization.CultureInfo.InvariantCulture) + " mismatches"));
            }
        }

        Assert.True(failing.Count == 0, string.Join(Environment.NewLine, failing));
    }
}
