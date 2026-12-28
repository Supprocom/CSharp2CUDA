using System.Text;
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
        Assert.NotEmpty(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories));
    }

    [Fact]
    public async Task RefreshWithCacheDirAndDefaultProduceIdenticalScaffold()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var cachedOutput = Path.Combine(TestRoot, "scaffold-cached");
        var defaultOutput = Path.Combine(TestRoot, "scaffold-default");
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
            defaultOutput).ConfigureAwait(true);

        Assert.Equal(0, firstScaffold.ExitCode);
        Assert.Equal(0, secondScaffold.ExitCode);

        var cachedRefresh = await RunAsync(
            "refresh",
            "--output",
            cachedOutput,
            "--cache-dir",
            cacheDir).ConfigureAwait(true);
        var defaultRefresh = await RunAsync(
            "refresh",
            "--output",
            defaultOutput).ConfigureAwait(true);

        Assert.Equal(0, cachedRefresh.ExitCode);
        Assert.Equal(0, defaultRefresh.ExitCode);
        Assert.Contains("Refreshed CUDA scaffold:", cachedRefresh.Output, StringComparison.Ordinal);
        Assert.Contains("Refreshed CUDA scaffold:", defaultRefresh.Output, StringComparison.Ordinal);

        var cachedFiles = ReadDirectoryHashes(cachedOutput);
        var defaultFiles = ReadDirectoryHashes(defaultOutput);
        Assert.Equal(cachedFiles.Count, defaultFiles.Count);
        foreach (var (relativePath, hash) in cachedFiles)
        {
            Assert.True(defaultFiles.TryGetValue(relativePath, out var otherHash), relativePath);
            Assert.Equal(hash, otherHash, StringComparer.Ordinal);
        }
    }

    [Fact]
    public async Task ScaffoldWithUnwritableCacheDirWarnsOnceAndSucceeds()
    {
        var project = CreateMarkedProject("[TranspileToCUDA]");
        var output = Path.Combine(TestRoot, "scaffold-warn");
        var blockedCachePath = Path.Combine(TestRoot, "not-a-directory");
        await File.WriteAllTextAsync(blockedCachePath, "blocker", new UTF8Encoding(false)).ConfigureAwait(true);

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
            blockedCachePath).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("Created CUDA scaffold:", result.Output, StringComparison.Ordinal);
        var warningLines = result.Error
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n', StringSplitOptions.RemoveEmptyEntries);
        var expectedPrefix = $"CS2CUDA074: The cache directory '{Path.GetFullPath(blockedCachePath)}' cannot be used: ";
        Assert.True(
            warningLines.Count(line => line.StartsWith(expectedPrefix, StringComparison.Ordinal)) is 1,
            "Expected exactly one CS2CUDA074 warning line.");
    }

    [Fact]
    public async Task ScaffoldWithNoCacheFlagFailsWithCs2Cuda100()
    {
        var output = Path.Combine(TestRoot, "scaffold");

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
