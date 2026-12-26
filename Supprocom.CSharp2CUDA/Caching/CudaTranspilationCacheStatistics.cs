namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Snapshot of cache hit, miss, corruption, and disk error counters for a <see cref="CudaTranspilationCache"/>.
/// </summary>
public sealed record CudaTranspilationCacheStatistics(
    long MemoryHits,
    long DiskHits,
    long Misses,
    long DiskReadErrors,
    long DiskWriteErrors,
    long CorruptEntriesRejected);
