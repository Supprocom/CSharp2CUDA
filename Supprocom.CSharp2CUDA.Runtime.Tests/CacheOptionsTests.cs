using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class CacheOptionsTests
{
    [Fact]
    public void DefaultsAreDocumented()
    {
        var options = new CudaCacheOptions();

        Assert.Equal(2L * 1024 * 1024 * 1024, options.MaxBytes);
        Assert.Equal(256L * 1024 * 1024, options.MaxMemoryBytes);
        Assert.Equal(TimeSpan.FromMinutes(10), options.LockTimeout);
        Assert.Null(options.Directory);
    }

    [Theory]
    [InlineData(0L)]
    [InlineData(-1L)]
    public void NonPositiveMaxBytesThrows(long value)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new CudaCacheOptions { MaxBytes = value });
    }

    [Fact]
    public void NegativeMaxMemoryBytesThrows()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new CudaCacheOptions { MaxMemoryBytes = -1 });
    }

    [Fact]
    public void ZeroMaxMemoryBytesIsAllowed()
    {
        Assert.Equal(0, new CudaCacheOptions { MaxMemoryBytes = 0 }.MaxMemoryBytes);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-5)]
    public void NonPositiveLockTimeoutThrows(int milliseconds)
    {
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new CudaCacheOptions { LockTimeout = TimeSpan.FromMilliseconds(milliseconds) });
    }

    [Fact]
    public void ExplicitDirectoryWinsOverEverything()
    {
        var result = CudaCacheOptions.ResolveDirectory("/explicit", Env("/env", "/xdg", "/home"), false, "/local");

        Assert.Equal("/explicit", result);
    }

    [Fact]
    public void EnvironmentVariableComesSecond()
    {
        var result = CudaCacheOptions.ResolveDirectory(null, Env("/env", "/xdg", "/home"), false, "/local");

        Assert.Equal("/env", result);
    }

    [Fact]
    public void XdgCacheHomeComesThird()
    {
        var result = CudaCacheOptions.ResolveDirectory(null, Env(null, "/xdg", "/home"), false, "/local");

        Assert.Equal(Path.Combine("/xdg", "csharp2cuda"), result);
    }

    [Fact]
    public void HomeCacheComesLast()
    {
        var result = CudaCacheOptions.ResolveDirectory(null, Env(null, null, "/home"), false, "/local");

        Assert.Equal(Path.Combine("/home", ".cache", "csharp2cuda"), result);
    }

    [Fact]
    public void WindowsUsesLocalApplicationData()
    {
        var result = CudaCacheOptions.ResolveDirectory(null, Env(null, "/xdg", "/home"), true, "/local");

        Assert.Equal(Path.Combine("/local", "csharp2cuda"), result);
    }

    private static Func<string, string?> Env(string? cache, string? xdg, string? home) =>
        name => name switch
        {
            "CSHARP2CUDA_CACHE_DIRECTORY" => cache,
            "XDG_CACHE_HOME" => xdg,
            "HOME" => home,
            _ => null,
        };
}
