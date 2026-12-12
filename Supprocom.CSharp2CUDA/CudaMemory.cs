namespace Supprocom.CSharp2CUDA;

/// <summary>Where a constant table lives on the device.</summary>
public enum CudaMemory
{
    /// <summary>A <c>__constant__</c> symbol, limited to 64 KB per module.</summary>
    Constant = 0,

    /// <summary>Statically initialised read-only global memory (<c>__device__ const</c>), loaded with the image.</summary>
    Global = 1
}
