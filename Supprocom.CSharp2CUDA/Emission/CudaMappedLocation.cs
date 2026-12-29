namespace Supprocom.CSharp2CUDA.Emission;

internal readonly record struct CudaMappedLocation(
    int SourceLine,
    string EscapedSourcePath);
