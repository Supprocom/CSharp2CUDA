using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopIndexExpression(
    CudaLoopIndexKind Kind,
    ISymbol? InductionVariable,
    long Multiplier,
    long Offset,
    ISymbol? SecondaryVariable,
    ISymbol? StrideSymbol,
    long? ConstantValue,
    string? InvariantKey,
    ImmutableArray<ISymbol> IndirectSources,
    string Text,
    bool IsWide64Bit = false)
{
    public bool ReferencesVariable(ISymbol? variable) =>
        variable is not null &&
        (SymbolEqualityComparer.Default.Equals(InductionVariable, variable) ||
         SymbolEqualityComparer.Default.Equals(SecondaryVariable, variable));

    public bool IsInvariantIn(ISymbol? variable) =>
        Kind switch
        {
            CudaLoopIndexKind.Constant => true,
            CudaLoopIndexKind.Invariant => true,
            CudaLoopIndexKind.Affine => !SymbolEqualityComparer.Default.Equals(InductionVariable, variable),
            CudaLoopIndexKind.RowMajor => !ReferencesVariable(variable),
            _ => false
        };
}
