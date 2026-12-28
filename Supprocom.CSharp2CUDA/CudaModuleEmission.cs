using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaModuleEmission(
    string Source,
    ImmutableArray<CudaEntryPoint> EntryPoints);
