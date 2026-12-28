namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopBoundKind
{
    None = 0,
    LessThan = 1,
    LessThanOrEqual = 2,
    GreaterThan = 3,
    GreaterThanOrEqual = 4
}
