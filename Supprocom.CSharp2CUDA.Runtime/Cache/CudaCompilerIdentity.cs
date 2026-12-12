namespace Supprocom.CSharp2CUDA.Runtime;

internal sealed record CudaCompilerIdentity(
    int NvrtcMajor,
    int NvrtcMinor,
    string NvrtcFileSha256,
    string? BuiltinsSha256)
{
    internal static CudaCompilerIdentity From(CudaNvrtcLibraryInfo nvrtc) =>
        new(nvrtc.Major, nvrtc.Minor, nvrtc.FileSha256, nvrtc.BuiltinsSha256);
}
