using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaRandomAccess(
    ISymbol RandomSymbol,
    string Name,
    int SourceLine);
