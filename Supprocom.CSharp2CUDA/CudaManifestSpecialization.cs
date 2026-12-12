namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestSpecialization(
    string ManagedName,
    string CudaName,
    string CudaType,
    CudaParameterMode Mode,
    string? BakedValue,
    int? Length = null,
    CudaMemory Memory = CudaMemory.Constant);
