namespace Supprocom.CSharp2CUDA.Emission;

internal readonly record struct CudaMappedLocation(
    string SourcePath,
    int SourceLine,
    string EscapedSourcePath);
