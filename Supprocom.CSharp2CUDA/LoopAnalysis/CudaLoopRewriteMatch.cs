namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopRewriteMatch(
    CudaLoopRewriteKind Kind,
    int SourceLine,
    string? TargetName,
    string? SecondaryLoopVariable,
    int? SecondaryLoopLine,
    string Description);
