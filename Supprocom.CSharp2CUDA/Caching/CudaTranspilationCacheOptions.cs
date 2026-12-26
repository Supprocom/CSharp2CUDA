namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Configures in-memory and optional disk caching of successful C#-to-CUDA transpilations.
/// </summary>
/// <remarks>
/// <para>
/// Nothing in <see cref="DiskCacheDirectory"/> is ever deleted by CSharp2CUDA, so the caller is responsible
/// for emptying that directory when desired.
/// </para>
/// <para>
/// The cache entry checksum detects accidental damage, not tampering: whoever can write into
/// <see cref="DiskCacheDirectory"/> decides which CUDA output is returned.
/// </para>
/// </remarks>
public sealed class CudaTranspilationCacheOptions
{
    /// <summary>
    /// Gets the maximum number of results kept in memory. The default is 256; <c>0</c> switches the memory cache off.
    /// </summary>
    public int MaxMemoryEntries { get; init; } = 256;

    /// <summary>
    /// Gets the optional directory for persistent cache entries. When <see langword="null"/>, nothing is stored on disk.
    /// </summary>
    public string? DiskCacheDirectory { get; init; }

    /// <summary>
    /// Gets a value indicating whether existing entries may be read from <see cref="DiskCacheDirectory"/>
    /// without writing new entries.
    /// </summary>
    public bool ReadOnlyDiskCache { get; init; }
}
