using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaStorageMember(
    ISymbol Symbol,
    ITypeSymbol Type,
    int InlineArrayLength,
    Location TypeLocation)
{
    public ITypeSymbol ElementType => InlineArrayLength > 0 ? ((IPointerTypeSymbol)Type).PointedAtType : Type;
}
