using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed record CudaValueIr(
    string Code,
    ITypeSymbol? Type,
    CudaEffectIr Effects,
    bool IsSimple,
    Location Location)
{
    public CudaViewMutability ViewMutability { get; init; }

    // The value is a pointer to const.
    public bool PointsToReadOnly { get; init; }

    // For a pointer-to-pointer returned by ref, the slot itself is const.
    public bool PointsToReadOnlySlot { get; init; }

    // For a pointer-to-pointer returned by ref, the inner pointer points to const.
    public bool HoldsReadOnlyPointer { get; init; }
}
