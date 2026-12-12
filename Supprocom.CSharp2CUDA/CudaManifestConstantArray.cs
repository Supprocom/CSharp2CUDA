namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestConstantArray(
    string CudaName,
    string ElementType,
    int Length,
    CudaMemory Memory);
