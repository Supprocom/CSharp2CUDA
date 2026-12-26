using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ToolScaffoldAndRefreshCacheTests : OwnTranslationUnitTest
{
    [Fact]
    public async Task ScaffoldWithCacheDirSucceedsAndPopulatesDiskCache()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var output = Path.Combine(TestRoot, "scaffold");
        var cacheDir = Path.Combine(TestRoot, "cache");

        var result = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            output,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("Created CUDA scaffold:", result.Output, StringComparison.Ordinal);
        Assert.True(Directory.Exists(cacheDir));
        Assert.True(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories).Any());
    }

    [Fact]
    public async Task RefreshWithCacheDirAndNoCacheProduceIdenticalScaffold()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var cachedOutput = Path.Combine(TestRoot, "scaffold-cached");
        var uncachedOutput = Path.Combine(TestRoot, "scaffold-nocache");
        var cacheDir = Path.Combine(TestRoot, "refresh-cache");

        var firstScaffold = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            cachedOutput,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);
        var secondScaffold = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            uncachedOutput,
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(0, firstScaffold.ExitCode);
        Assert.Equal(0, secondScaffold.ExitCode);

        var cachedRefresh = await RunAsync(
            "refresh",
            "--output",
            cachedOutput,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);
        var uncachedRefresh = await RunAsync(
            "refresh",
            "--output",
            uncachedOutput,
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(0, cachedRefresh.ExitCode);
        Assert.Equal(0, uncachedRefresh.ExitCode);
        Assert.Contains("Refreshed CUDA scaffold:", cachedRefresh.Output, StringComparison.Ordinal);
        Assert.Contains("Refreshed CUDA scaffold:", uncachedRefresh.Output, StringComparison.Ordinal);

        var cachedFiles = ReadDirectoryHashes(cachedOutput);
        var uncachedFiles = ReadDirectoryHashes(uncachedOutput);
        Assert.Equal(cachedFiles.Count, uncachedFiles.Count);
        foreach (var (relativePath, hash) in cachedFiles)
        {
            Assert.True(uncachedFiles.TryGetValue(relativePath, out var otherHash), relativePath);
            Assert.Equal(hash, otherHash, StringComparer.Ordinal);
        }
    }

    [Fact]
    public async Task ScaffoldWithConflictingCacheDirAndNoCacheFailsWithCs2Cuda100()
    {
        var output = Path.Combine(TestRoot, "scaffold");
        var cacheDir = Path.Combine(TestRoot, "cache");

        var result = await RunAsync(
            "scaffold",
            "--project",
            Path.Combine(TestRoot, "Missing.csproj"),
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            output,
            "--cache-dir",
            cacheDir,
            "--no-cache").ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA100", result.Error, StringComparison.Ordinal);
    }

    private static SortedDictionary<string, string> ReadDirectoryHashes(string directory)
    {
        var hashes = new SortedDictionary<string, string>(StringComparer.Ordinal);
        foreach (var file in Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories))
        {
            var relative = Path.GetRelativePath(directory, file).Replace('\\', '/');
            hashes[relative] = ComputeHash(file);
        }
        return hashes;
    }
}
