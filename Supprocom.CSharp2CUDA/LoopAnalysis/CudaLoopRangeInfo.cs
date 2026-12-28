using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopRangeInfo(
    long? StartConstant,
    CudaLoopBoundKind BoundKind,
    long? StepConstant,
    ISymbol? BoundSymbol);
