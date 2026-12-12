namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaLinkOptions
{
    public int MaxRegisters { get; init; }
    public int OptimizationLevel { get; init; } = 4;
    public int ErrorLogBytes { get; init; } = 16384;
}
