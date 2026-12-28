namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaUnresolvedAccess(
    int SourceLine,
    string SyntaxText,
    bool IsWrite,
    int SequenceIndex);
