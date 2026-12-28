using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopNestingInfo(
    int Depth,
    string? ParentVariableName,
    ImmutableArray<string> CollapsibleChain,
    bool RequiresCooperativeWait,
    bool IsInsideParallelOuterLoop,
    CudaLoopInterchangeHint? InterchangeHint);
