using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaStorageOrigin(
    CudaStorageOriginKind Kind,
    ISymbol RootSymbol,
    ITypeSymbol? ElementType,
    bool IsSpanView,
    bool IsMultiDimensional,
    int AllocationId,
    int? SwapGroupId,
    ISymbol? KnownLengthSymbol,
    long? KnownLengthConstant,
    bool IsEscaped = false);
