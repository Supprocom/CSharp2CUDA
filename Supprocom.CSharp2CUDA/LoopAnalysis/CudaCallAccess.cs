using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaCallAccess(
    IMethodSymbol Method,
    string DisplayName,
    int SourceLine,
    bool IsAnalyzedPure,
    bool MayThrow,
    bool MayWriteCallerVisibleState,
    ImmutableArray<ISymbol> WrittenSymbols,
    ImmutableArray<ISymbol> Arguments,
    bool WritesScalarOrGlobal = false,
    bool WritesNonInjectiveParam = false);
