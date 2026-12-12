namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>One observable action of a <see cref="CudaCacheStore"/>.</summary>
/// <param name="Kind">What happened.</param>
/// <param name="KeyHex">The lowercase hex key of the entry.</param>
/// <param name="ArtifactKind">The artifact kind the caller passed; empty for evictions of disk entries, which do not record it.</param>
/// <param name="Bytes">The payload size (the file size for disk evictions).</param>
/// <param name="Elapsed">The time the action took (the producer time for a miss).</param>
/// <param name="Reason">An explanation for NotStored, Corrupt and Evicted events; otherwise null.</param>
public sealed record CudaCacheEvent(
    CudaCacheEventKind Kind,
    string KeyHex,
    string ArtifactKind,
    long Bytes,
    TimeSpan Elapsed,
    string? Reason = null);
