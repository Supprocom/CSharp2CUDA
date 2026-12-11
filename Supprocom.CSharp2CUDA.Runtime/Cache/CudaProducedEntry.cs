namespace Supprocom.CSharp2CUDA.Runtime;

/// <summary>What a producer hands the store: the bytes, and a reason when they must not be stored.</summary>
internal sealed record CudaProducedEntry(byte[] Bytes, string? NotStoredReason);
