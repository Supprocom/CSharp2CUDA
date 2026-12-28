namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopCollectionKind
{
    None = 0,
    Array = 1,
    Span = 2,
    ReadOnlySpan = 3,
    List = 4,
    ReadOnlyList = 5,
    IList = 6,
    String = 7,
    Other = 8
}
