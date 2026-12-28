using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class EveryTranslationErrorOfAMethodIsWrittenTest : LostErrorTest
{
    [Fact]
    public async Task EveryTranslationErrorOfAMethodIsWritten()
    {
        var project = CreateProjectWith(
            string.Empty,
            "public static class Arithmetic { public static int Twice(int value) { var first = new object(); var second = \"text\"; return value * 2; } }");

        var check = await CheckAsync(project, "Arithmetic.Twice(int)").ConfigureAwait(true);
        var scaffold = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            Path.Combine(TestRoot, "scaffold")).ConfigureAwait(true);

        Assert.Equal(1, check.ExitCode);
        Assert.Contains("elementwise: ", check.Error, StringComparison.Ordinal);
        Assert.Equal(2, scaffold.ExitCode);
        Assert.True(
            scaffold.Error.Split("error CS2CUDA").Length > 2,
            scaffold.Error);
    }
}
