namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopRewriteKind
{
    None = 0,
    LoopFission = 1,
    LoopFusion = 2,
    ScratchPrivatization = 3,
    ConditionalWrite = 4
}
