using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckReportsCompatibleMappingsForOrdinaryMethodTest : ToolProjectTest
{
    [Fact]
    public async Task CheckReportsCompatibleMappingsForOrdinaryMethod()
    {
        var project = CreateProject("""
            namespace Algorithms;

            public static class Arithmetic
            {
                public static int Twice(int value) => value * 2;
            }
            """);

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)");

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("elementwise   Compatible", result.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", result.Output, StringComparison.Ordinal);
        Assert.Empty(result.Error);
    }
}
