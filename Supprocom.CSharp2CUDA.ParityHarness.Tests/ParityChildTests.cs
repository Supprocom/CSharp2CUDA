using Supprocom.CSharp2CUDA.ParityHarness;
using Xunit;

namespace Supprocom.CSharp2CUDA.ParityHarness.Tests;

public sealed class ParityChildTests
{
    [Fact]
    public void TheChildProcessAnswersOverStandardInputAndOutputEvenWithoutAGpu()
    {
        var parityCase = ParityCatalog.ById("op.int.div");
        // No device is visible to the child, so it cannot run the kernel, but it must still answer with a result line.
        var result = ParityChild.Run(
            parityCase,
            new ParityOptions { Count = 100 },
            environment: new Dictionary<string, string>(StringComparer.Ordinal) { ["CUDA_VISIBLE_DEVICES"] = string.Empty });

        Assert.True(result.InChild);
        Assert.Equal(parityCase.Id, result.CaseId, StringComparer.Ordinal);
        Assert.Equal(ParityInputs.Create(parityCase, new ParityOptions { Count = 100 }).Sha256, result.InputSha256, StringComparer.Ordinal);
        Assert.NotNull(result.Error);
        Assert.DoesNotContain("exited with code", result.Error, StringComparison.Ordinal);
    }

    [Fact]
    public void AMissingChildAssemblyIsAnErrorResult()
    {
        var result = ParityChild.Run(ParityCatalog.ById("op.int.div"), childAssemblyPath: "/nonexistent/child.dll");

        Assert.NotNull(result.Error);
        Assert.True(result.InChild);
    }
}
