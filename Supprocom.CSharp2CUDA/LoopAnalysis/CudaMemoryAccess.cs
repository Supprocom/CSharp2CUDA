using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaMemoryAccess(
    ISymbol BaseSymbol,
    CudaStorageOrigin Origin,
    bool IsWrite,
    bool IsReadAndWrite,
    bool IsConditional,
    ImmutableArray<CudaLoopIndexExpression> Indices,
    int SourceLine,
    string SyntaxText,
    IOperation Operation,
    int SequenceIndex = 0);
