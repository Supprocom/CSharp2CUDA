using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckTakesAProjectWithItsOwnClassNamedTranspileToCudaTest : OwnTranslationUnitTest
{
    [Fact]
    public async Task CheckTakesAProjectWithItsOwnClassNamedTranspileToCuda()
    {
        var project = CreateMarkedProject("public static class TranspileToCUDA { }\n\n[Supprocom.CSharp2CUDA.TranspileToCUDA]");

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("elementwise   Compatible", result.Output, StringComparison.Ordinal);
    }
}
