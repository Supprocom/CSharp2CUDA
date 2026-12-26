using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaKnownPatternMatch(
    CudaKnownPatternKind Kind,
    int SourceLine,
    ISymbol? TargetSymbol,
    string? TargetName,
    bool ShouldEmitCs2Cuda062,
    string Description);
