using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed record CudaValueIr
{
    private readonly SyntaxNode? locationSyntax;
    private Location? location;

    public CudaValueIr(
        string code,
        ITypeSymbol? type,
        CudaEffectIr effects,
        bool isSimple,
        Location location)
    {
        Code = code;
        Type = type;
        Effects = effects;
        IsSimple = isSimple;
        this.location = location;
    }

    public CudaValueIr(
        string code,
        ITypeSymbol? type,
        CudaEffectIr effects,
        bool isSimple,
        SyntaxNode locationSyntax)
    {
        Code = code;
        Type = type;
        Effects = effects;
        IsSimple = isSimple;
        this.locationSyntax = locationSyntax;
    }

    public string Code { get; init; }

    public ITypeSymbol? Type { get; init; }

    public CudaEffectIr Effects { get; init; }

    public bool IsSimple { get; init; }

    public Location Location => location ??= locationSyntax?.GetLocation() ?? Location.None;

    public CudaViewMutability ViewMutability { get; init; }

    // The value is a pointer to const.
    public bool PointsToReadOnly { get; init; }

    // For a pointer-to-pointer returned by ref, the slot itself is const.
    public bool PointsToReadOnlySlot { get; init; }

    // For a pointer-to-pointer returned by ref, the inner pointer points to const.
    public bool HoldsReadOnlyPointer { get; init; }
}
