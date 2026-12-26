using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckSaysThatTheOutputPathIsNotUsedTest : UncopiedInputTest
{
    [Fact]
    public async Task CheckSaysThatTheOutputPathIsNotUsed()
    {
        var project = CreateProjectWith(
            "<PropertyGroup><TranspileToCUDAOutputPath>cuda/whole.cu</TranspileToCUDAOutputPath></PropertyGroup>");

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("CS2CUDA063: TranspileToCUDAOutputPath is 'cuda/whole.cu'", result.Error, StringComparison.Ordinal);
    }
}
