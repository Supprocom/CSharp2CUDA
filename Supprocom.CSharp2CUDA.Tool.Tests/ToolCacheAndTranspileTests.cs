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
        Assert.Contains("= 1);", await File.ReadAllTextAsync(outputFile).ConfigureAwait(true), StringComparison.Ordinal);
        Assert.True(Directory.Exists(cacheDir));
        Assert.NotEmpty(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories));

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

        var updatedSource = (await File.ReadAllTextAsync(sourceFile).ConfigureAwait(true))
            .Replace("values[Cuda.ThreadIdx.X] = 1;", "values[Cuda.ThreadIdx.X] = 2;", StringComparison.Ordinal);
        await File.WriteAllTextAsync(sourceFile, updatedSource, new UTF8Encoding(false)).ConfigureAwait(true);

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
        Assert.Contains("= 2);", await File.ReadAllTextAsync(outputFile).ConfigureAwait(true), StringComparison.Ordinal);
    }

    [Fact]
    public async Task CheckWithCacheDirSucceeds()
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

        Assert.Equal(0, cached.ExitCode);
        Assert.Contains("elementwise   Compatible", cached.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", cached.Output, StringComparison.Ordinal);
    }

    [Fact]
    public async Task UnwritableCacheDirWarnsOnceAndSucceeds()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var outputFile = Path.Combine(TestRoot, "out", "kernels.cu");
        var blockedCachePath = Path.Combine(TestRoot, "not-a-directory");
        await File.WriteAllTextAsync(blockedCachePath, "blocker", new UTF8Encoding(false)).ConfigureAwait(true);

        var result = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile,
            "--cache-dir",
            blockedCachePath).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.True(File.Exists(outputFile));
        var warningLines = result.Error
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n', StringSplitOptions.RemoveEmptyEntries);
        var expectedPrefix = $"CS2CUDA074: The cache directory '{Path.GetFullPath(blockedCachePath)}' cannot be used: ";
        Assert.True(
            warningLines.Count(line => line.StartsWith(expectedPrefix, StringComparison.Ordinal)) is 1,
            "Expected exactly one CS2CUDA074 warning line.");
    }

    [Fact]
    public async Task TranspileHonorsMsBuildTranspilerPropertiesAndInvalidatesCacheOnOptionChange()
    {
        var directory = Path.Combine(TestRoot, "props-project");
        Directory.CreateDirectory(directory);
        var projectPath = Path.Combine(directory, "Props.csproj");
        var cacheDir = Path.Combine(directory, ".cuda-cache");
        var outputFile = Path.Combine(TestRoot, "props-out", "layout.cu");
        WritePropsProject(projectPath, requireExactMathOptions: "true");
        await File.WriteAllTextAsync(
            Path.Combine(directory, "Layout.cs"),
            """
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            public static unsafe class Layout
            {
                [CudaGlobal]
                public static void Run(int* output) { output[0] = 128; }
            }
            """ + "\n",
            new UTF8Encoding(false)).ConfigureAwait(true);

        var strict = await RunAsync("transpile", "--project", projectPath, "--output", outputFile).ConfigureAwait(true);

        Assert.Equal(0, strict.ExitCode);
        Assert.Contains("__USE_FAST_MATH__", await File.ReadAllTextAsync(outputFile).ConfigureAwait(true), StringComparison.Ordinal);
        Assert.True(Directory.Exists(cacheDir));
        Assert.NotEmpty(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories));

        WritePropsProject(projectPath, requireExactMathOptions: "false");
        var relaxed = await RunAsync("transpile", "--project", projectPath, "--output", outputFile).ConfigureAwait(true);

        Assert.Equal(0, relaxed.ExitCode);
        Assert.Contains("Generated CUDA source:", relaxed.Output, StringComparison.Ordinal);
        Assert.DoesNotContain("__USE_FAST_MATH__", await File.ReadAllTextAsync(outputFile).ConfigureAwait(true), StringComparison.Ordinal);
    }

    private static void WritePropsProject(string projectPath, string requireExactMathOptions) =>
        File.WriteAllText(
            projectPath,
            $$"""
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
                <Nullable>enable</Nullable>
                <ImplicitUsings>enable</ImplicitUsings>
                <SupprocomCSharp2CUDARequireExactMathOptions>{{requireExactMathOptions}}</SupprocomCSharp2CUDARequireExactMathOptions>
                <SupprocomCSharp2CUDACacheDirectory>.cuda-cache</SupprocomCSharp2CUDACacheDirectory>
              </PropertyGroup>
            </Project>
            """ + "\n",
            new UTF8Encoding(false));

    [Fact]
    public async Task TranspileUntranslatableProjectReturnsOneAndKeepsExistingFile()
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
        var outputFile = Path.Combine(TestRoot, "existing.cu");
        await File.WriteAllTextAsync(outputFile, "KEEP ME", new UTF8Encoding(false)).ConfigureAwait(true);

        var result = await RunAsync(
            "transpile",
            "--project",
            project,
            "--output",
            outputFile).ConfigureAwait(true);

        Assert.Equal(1, result.ExitCode);
        Assert.NotEmpty(result.Error);
        Assert.Equal("KEEP ME", await File.ReadAllTextAsync(outputFile).ConfigureAwait(true), StringComparer.Ordinal);
    }

    [Fact]
    public async Task TranspileMissingProjectReturnsTwo()
    {
        var result = await RunAsync(
            "transpile",
            "--project",
            Path.Combine(TestRoot, "Missing.csproj"),
            "--output",
            Path.Combine(TestRoot, "out.cu")).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA101", result.Error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task NoCacheFlagIsRejectedWithCs2Cuda100()
    {
        var result = await RunAsync(
            "transpile",
            "--project",
            Path.Combine(TestRoot, "Missing.csproj"),
            "--output",
            Path.Combine(TestRoot, "out.cu"),
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA100", result.Error, StringComparison.Ordinal);
    }
}
