namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaDriverLibraryInfo(string path, int version, string fileSha256)
{
    public string Path { get; } = path;
    public int Version { get; } = version;
    public string FileSha256 { get; } = fileSha256;
}
