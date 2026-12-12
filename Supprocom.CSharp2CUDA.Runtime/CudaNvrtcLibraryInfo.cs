namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaNvrtcLibraryInfo(
    string path,
    int major,
    int minor,
    string fileSha256,
    string? builtinsPath,
    string? builtinsSha256)
{
    public string Path { get; } = path;
    public int Major { get; } = major;
    public int Minor { get; } = minor;
    public string FileSha256 { get; } = fileSha256;
    public string? BuiltinsPath { get; } = builtinsPath;
    public string? BuiltinsSha256 { get; } = builtinsSha256;
}
