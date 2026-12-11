namespace Supprocom.CSharp2CUDA;

public sealed record CudaManifestField(
    string Name,
    string CudaType,
    int? Offset,
    int ArrayLength);
