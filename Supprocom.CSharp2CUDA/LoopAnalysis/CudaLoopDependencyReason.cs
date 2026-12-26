using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopDependencyReason(
    CudaLoopReasonKind Kind,
    CudaLoopVerdict VerdictContribution,
    ImmutableArray<ISymbol> Symbols,
    ImmutableArray<string> SymbolNames,
    int SourceLine,
    string Message,
    string SuggestedChange);
