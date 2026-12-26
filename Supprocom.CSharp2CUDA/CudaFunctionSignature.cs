using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaFunctionSignature(
    string ReturnType,
    ImmutableArray<(string CudaType, string Name)> Parameters,
    bool Multiline);

#pragma warning disable MA0048 // Kept in CudaFunctionSignature.cs to match the assigned file scope.
internal enum CudaDeviceInlining
{
    None,
    NoInline,
    ForceInline,
    InlineHint
}
#pragma warning restore MA0048
