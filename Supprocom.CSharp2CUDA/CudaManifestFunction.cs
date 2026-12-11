using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestFunction(
    string CudaName,
    string ManagedName,
    string? ReturnType,
    ImmutableArray<CudaManifestParameter> Parameters,
    CudaManifestFunctionKind Kind);
