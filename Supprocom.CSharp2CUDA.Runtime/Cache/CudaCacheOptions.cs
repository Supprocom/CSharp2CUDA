namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>Configures a <see cref="CudaCacheStore"/>.</summary>
public sealed class CudaCacheOptions
{
    private long maxBytes = 2L * 1024 * 1024 * 1024;
    private long maxMemoryBytes = 256L * 1024 * 1024;
    private TimeSpan lockTimeout = TimeSpan.FromMinutes(10);

    /// <summary>
    /// The cache directory. When null, the first of these applies: the CSHARP2CUDA_CACHE_DIRECTORY environment
    /// variable; $XDG_CACHE_HOME/csharp2cuda; ~/.cache/csharp2cuda (Windows: LocalApplicationData/csharp2cuda).
    /// </summary>
    public string? Directory { get; init; }

    /// <summary>The size cap of the disk store in bytes. Default 2 GiB. Must be greater than zero.</summary>
    public long MaxBytes
    {
        get => maxBytes;
        init
        {
            ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(value, 0L);
            maxBytes = value;
        }
    }

    /// <summary>The size cap of the in-process memory layer in bytes. Default 256 MiB. Zero disables the layer.</summary>
    public long MaxMemoryBytes
    {
        get => maxMemoryBytes;
        init
        {
            ArgumentOutOfRangeException.ThrowIfNegative(value);
            maxMemoryBytes = value;
        }
    }

    /// <summary>How long to wait for a per-key or eviction lock before throwing a TimeoutException. Default 10 minutes.</summary>
    public TimeSpan LockTimeout
    {
        get => lockTimeout;
        init
        {
            ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(value, TimeSpan.Zero);
            lockTimeout = value;
        }
    }

    /// <summary>A sink that receives every cache event, including every eviction.</summary>
    public Action<CudaCacheEvent>? Events { get; init; }

    internal static string ResolveDirectory(
        string? configured,
        Func<string, string?> environment,
        bool isWindows,
        string localApplicationData)
    {
        if (!string.IsNullOrWhiteSpace(configured))
            return configured;
        var fromEnvironment = environment("CSHARP2CUDA_CACHE_DIRECTORY");
        if (!string.IsNullOrWhiteSpace(fromEnvironment))
            return fromEnvironment;
        if (isWindows)
            return Path.Combine(localApplicationData, "csharp2cuda");
        var xdg = environment("XDG_CACHE_HOME");
        if (!string.IsNullOrWhiteSpace(xdg))
            return Path.Combine(xdg, "csharp2cuda");
        var home = environment("HOME");
        if (string.IsNullOrWhiteSpace(home))
            home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        return Path.Combine(home, ".cache", "csharp2cuda");
    }
}
