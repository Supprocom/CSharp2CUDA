using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckAcceptsArrayAlgorithmOnlyForSingleThreadMappingTest : ToolProjectTest
{
    [Fact]
    public async Task CheckAcceptsArrayAlgorithmOnlyForSingleThreadMapping()
    {
        var project = CreateProject("""
            namespace Algorithms;

            public static class Statistics
            {
                public static int Sum(int[] values)
                {
                    var result = 0;
                    for (var index = 0; index < values.Length; index++)
                        result += values[index];
                    return result;
                }
            }
            """);

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Statistics.Sum(int[])");

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("elementwise   Not supported", result.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", result.Output, StringComparison.Ordinal);
    }
}
