using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldSaysThatTheEntireProjectPropertyIsNotCopiedTest : UncopiedInputTest
{
    [Fact]
    public async Task ScaffoldSaysThatTheEntireProjectPropertyIsNotCopied()
    {
        var project = CreateProjectWith(
            "<PropertyGroup><TranspileToCUDA>true</TranspileToCUDA><TranspileToCUDAOutputPath>cuda/whole.cu</TranspileToCUDAOutputPath></PropertyGroup>");

        var result = await ScaffoldWithAsync(project).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("TranspileToCUDA is not copied", result.Error, StringComparison.Ordinal);
        Assert.Contains("TranspileToCUDAOutputPath is not copied", result.Error, StringComparison.Ordinal);
    }
}
