namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Configures in-memory and optional disk caching of successful C#-to-CUDA transpilations.
/// </summary>
public sealed class CudaTranspilationCacheOptions
{
    public bool EnableMemoryCache { get; init; } = true;

    public int MaxMemoryEntries { get; init; } = 256;

    public string? DiskCacheDirectory { get; init; }

    public bool ReadOnlyDiskCache { get; init; }

    /// <summary>
    /// Gets an explicit shared cache instance to use for this call. When set, this instance and its own
    /// options govern memory caching, disk caching, and statistics. When <see langword="null"/>, per-call
    /// options use the default internal memory cache (when <see cref="EnableMemoryCache"/> is
    /// <see langword="true"/>) and <see cref="DiskCacheDirectory"/> (when specified).
    /// </summary>
    public CudaTranspilationCache? SharedCache { get; init; }
}
