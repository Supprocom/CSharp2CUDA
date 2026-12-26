using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaStorageMember(
    ISymbol Symbol,
    ITypeSymbol Type,
    int InlineArrayLength,
    Location TypeLocation)
{
    public ITypeSymbol ElementType =>
        InlineArrayLength > 0 && Type is IPointerTypeSymbol pointer ? pointer.PointedAtType : Type;
}
