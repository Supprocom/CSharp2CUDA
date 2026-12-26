namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaParallelIntent(
    CudaParallelIntentKind Kind,
    int SourceLine,
    string CallName);
