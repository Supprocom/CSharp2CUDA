using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class EveryCompileErrorIsWrittenTest : LostErrorTest
{
    [Fact]
    public async Task EveryCompileErrorIsWritten()
    {
        var project = CreateProjectWith(
            string.Empty,
            "public static class Broken { public static int First() => missingFirst; public static int Second() => missingSecond; }");

        var result = await CheckAsync(project).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA103", result.Error, StringComparison.Ordinal);
        Assert.Contains("missingFirst", result.Error, StringComparison.Ordinal);
        Assert.Contains("missingSecond", result.Error, StringComparison.Ordinal);
    }
}
