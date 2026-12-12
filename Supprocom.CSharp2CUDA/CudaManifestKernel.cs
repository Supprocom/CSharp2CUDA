using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestKernel(
    string CudaName,
    string ManagedName,
    ImmutableArray<CudaManifestParameter> Parameters);
