using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed record CudaPlaceIr(
    ImmutableArray<CudaStatementIr> Prefix,
    string AccessCode,
    string AddressCode,
    ITypeSymbol Type,
    CudaEffectIr Effects,
    Location Location)
{
    public CudaViewMutability ViewMutability { get; init; }

    // The place is a pointer variable declared as a pointer to const.
    public bool HoldsReadOnlyPointer { get; init; }

    // C++ knows the place as const, so a pointer to it is a pointer to const.
    public bool IsConst { get; init; }

    // The address is a pointer that nothing assigns again.
    public bool IsAddressPinned { get; init; }

    // Set for a misaligned member. A misaligned access through a typed pointer is undefined on the device, so the
    // member is written as a member of its struct and no pointer to it leaves the expression.
    public CudaPackedMember? Packed { get; init; }
}
