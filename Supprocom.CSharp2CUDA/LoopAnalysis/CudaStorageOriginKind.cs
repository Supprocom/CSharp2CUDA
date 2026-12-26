namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaStorageOriginKind
{
    Unknown = 0,
    LocalAllocationOutsideLoop = 1,
    LocalAllocationInsideLoop = 2,
    ArrayParameter = 3,
    SpanParameter = 4,
    ListParameter = 5,
    FieldOrStatic = 6
}
