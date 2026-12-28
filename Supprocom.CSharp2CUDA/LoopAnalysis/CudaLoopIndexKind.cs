namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopIndexKind
{
    Unknown = 0,
    Constant = 1,
    Invariant = 2,
    Affine = 3,
    RowMajor = 4,
    Indirect = 5
}
