namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Requested execution order for a loop, driven by <c>Cuda.AnyOrder()</c>.</summary>
internal enum CudaLoopOrderKind
{
    Default = 0,
    AsWritten = 1,
    Any = 2
}
