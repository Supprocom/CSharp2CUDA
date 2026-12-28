namespace Supprocom.CSharp2CUDA;

public sealed class CudaFileCompilationOptions
{
    public IReadOnlyCollection<string> MetadataReferencePaths { get; init; } = [];

    public IReadOnlyCollection<string> PreprocessorSymbols { get; init; } = [];
}
