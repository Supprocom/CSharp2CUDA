namespace Supprocom.CSharp2CUDA.Runtime;

public sealed record CudaStageEvent(
    CudaStage Stage,
    string Name,
    TimeSpan Elapsed,
    bool CacheHit = false);
