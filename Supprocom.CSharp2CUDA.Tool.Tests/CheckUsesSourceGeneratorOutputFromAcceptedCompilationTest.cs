using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckUsesSourceGeneratorOutputFromAcceptedCompilationTest : ToolProjectTest
{
    [Fact]
    public async Task CheckUsesSourceGeneratorOutputFromAcceptedCompilation()
    {
        var project = CreateProject("""
            using System.Text.RegularExpressions;

            namespace Algorithms;

            public static partial class GeneratedSupport
            {
                [GeneratedRegex("^[a-z]+$")]
                private static partial Regex Pattern();

                public static bool Matches(string value) => Pattern().IsMatch(value);
            }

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
        Assert.DoesNotContain("CS2CUDA103", result.Error, StringComparison.Ordinal);
        Assert.Contains("elementwise   Compatible", result.Output, StringComparison.Ordinal);
    }
}
