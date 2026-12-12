namespace Supprocom.CSharp2CUDA.Runtime;

internal sealed record CudaLinkIdentity(
    int CapabilityMajor,
    int CapabilityMinor,
    int DriverVersion,
    string DriverFileSha256);
