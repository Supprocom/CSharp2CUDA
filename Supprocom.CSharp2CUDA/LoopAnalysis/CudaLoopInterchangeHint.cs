namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopInterchangeHint(
    bool CanInterchangeWithChild,
    bool InterchangeReducesWaits,
    string? SuggestedOuterVariable,
    string? SuggestedInnerVariable,
    string? Reason);
