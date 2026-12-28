using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed record CudaFieldLayout(
    CudaStorageMember Member,
    int Offset,
    int Size,
    int Alignment)
{
    // What the type needs on its own; Alignment is this capped by Pack.
    public int TypeAlignment { get; init; }
}
