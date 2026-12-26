namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaExceptionSource(
    CudaExceptionSourceKind Kind,
    int SourceLine,
    string Description,
    bool IsLimitComputable);
