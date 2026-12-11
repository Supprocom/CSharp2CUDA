using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestStruct(
    string CudaName,
    string ManagedName,
    int? Size,
    int? Alignment,
    ImmutableArray<CudaManifestField> Fields);
