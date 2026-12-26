namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Requested execution order for a loop, matching future <c>[CudaLoop]</c> semantics.</summary>
internal enum CudaLoopOrderKind
{
    Default = 0,
    AsWritten = 1,
    Any = 2
}
