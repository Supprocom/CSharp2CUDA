namespace Supprocom.CSharp2CUDA;

internal sealed record CudaModuleSection(string Source)
{
    public static CudaModuleSection Raw(string source) => new(source);
}
