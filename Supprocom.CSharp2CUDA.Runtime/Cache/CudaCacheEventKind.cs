namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>Describes what the cache did for one entry.</summary>
public enum CudaCacheEventKind
{
    /// <summary>The entry was served from the in-process memory layer.</summary>
    MemoryHit,

    /// <summary>The entry was read from the disk store.</summary>
    DiskHit,

    /// <summary>No entry existed, so the producer ran.</summary>
    Miss,

    /// <summary>A produced entry was written to the disk store.</summary>
    Stored,

    /// <summary>A produced entry was returned but not written; see the event's Reason.</summary>
    NotStored,

    /// <summary>An entry was deleted from the disk store to stay within the size cap.</summary>
    Evicted,

    /// <summary>An entry was dropped from the in-process memory layer to stay within its size cap.</summary>
    MemoryEvicted,

    /// <summary>A disk entry failed verification and was rebuilt; see the event's Reason.</summary>
    Corrupt,
}
