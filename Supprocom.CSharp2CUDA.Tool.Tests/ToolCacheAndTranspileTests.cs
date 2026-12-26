using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ToolCacheAndTranspileTests : OwnTranslationUnitTest
{
    [Fact]
    public async Task TranspileWritesIncrementallyAndPopulatesDiskCache()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var sourceFile = Path.Combine(Path.GetDirectoryName(project)!, "Algorithm.cs");
        var outputFile = Path.Combine(TestRoot, "out", "kernels.cu");
        var cacheDir = Path.Combine(TestRoot, "cache");

        var first = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);

        Assert.Equal(0, first.ExitCode);
        Assert.Contains("Generated CUDA source:", first.Output, StringComparison.Ordinal);
        Assert.True(File.Exists(outputFile));
        Assert.Contains("= 1;", File.ReadAllText(outputFile), StringComparison.Ordinal);
        Assert.True(Directory.Exists(cacheDir));
        Assert.True(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories).Any());

        var sentinelTime = new DateTime(2020, 1, 1, 0, 0, 0, DateTimeKind.Utc);
        File.SetLastWriteTimeUtc(outputFile, sentinelTime);

        var second = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);

        Assert.Equal(0, second.ExitCode);
        Assert.Contains("CUDA output up to date:", second.Output, StringComparison.Ordinal);
        Assert.Equal(sentinelTime, File.GetLastWriteTimeUtc(outputFile));

        var updatedSource = File.ReadAllText(sourceFile)
            .Replace("values[Cuda.ThreadIdx.X] = 1;", "values[Cuda.ThreadIdx.X] = 2;", StringComparison.Ordinal);
        File.WriteAllText(sourceFile, updatedSource, new UTF8Encoding(false));

        var third = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);

        Assert.Equal(0, third.ExitCode);
        Assert.Contains("Generated CUDA source:", third.Output, StringComparison.Ordinal);
        Assert.NotEqual(sentinelTime, File.GetLastWriteTimeUtc(outputFile));
        Assert.Contains("= 2;", File.ReadAllText(outputFile), StringComparison.Ordinal);
    }

    [Fact]
    public async Task TranspileWithNoCacheWritesOutput()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var outputFile = Path.Combine(TestRoot, "nocache", "kernels.cu");

        var result = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile,
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("Generated CUDA source:", result.Output, StringComparison.Ordinal);
        Assert.True(File.Exists(outputFile));
        Assert.Contains("Fill(", File.ReadAllText(outputFile), StringComparison.Ordinal);
    }

    [Fact]
    public async Task CacheDirCombinedWithNoCacheFailsWithCs2Cuda100()
    {
        var outputFile = Path.Combine(TestRoot, "out.cu");
        var cacheDir = Path.Combine(TestRoot, "cache");

        var result = await RunAsync(
            "transpile",
            "--project",
            Path.Combine(TestRoot, "Missing.csproj"),
            "--output",
            outputFile,
            "--cache-dir",
            cacheDir,
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA100", result.Error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task CheckWithCacheDirAndNoCacheSucceeds()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var cacheDir = Path.Combine(TestRoot, "check-cache");

        var cached = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--cache-dir",
            cacheDir).ConfigureAwait(true);
        var uncached = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(0, cached.ExitCode);
        Assert.Contains("elementwise   Compatible", cached.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", cached.Output, StringComparison.Ordinal);
        Assert.Equal(0, uncached.ExitCode);
        Assert.Contains("elementwise   Compatible", uncached.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", uncached.Output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TranspileRefusedProjectFailsWithCs2Cuda116()
    {
        var project = CreateProject("""
            using System;
            using Supprocom.CSharp2CUDA;

            namespace Algorithms;

            public static class InvalidKernel
            {
                [TranspileToCUDA]
                public static double Eval(double x) => Math.Exp(x);
            }
            """);
        var outputFile = Path.Combine(TestRoot, "bad.cu");

        var result = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA116", result.Error, StringComparison.Ordinal);
        Assert.False(File.Exists(outputFile));
    }
}
