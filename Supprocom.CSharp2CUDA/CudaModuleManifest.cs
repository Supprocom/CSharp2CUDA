using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

public sealed record CudaModuleManifest(
    ImmutableArray<CudaManifestKernel> Kernels,
    ImmutableArray<CudaManifestFunction> DeviceFunctions,
    ImmutableArray<CudaManifestConstantArray> ConstantArrays,
    ImmutableArray<CudaManifestStruct> Structs,
    ImmutableArray<CudaManifestSpecialization> Parameters)
{
    public static CudaModuleManifest Empty { get; } = new([], [], [], [], []);
}
