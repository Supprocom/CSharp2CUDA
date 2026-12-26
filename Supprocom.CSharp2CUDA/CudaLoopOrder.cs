namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Specifies whether a loop inside a <see cref="TranspileToCUDAAttribute"/> static method must preserve execution order.
/// </summary>
public enum CudaLoopOrder
{
    /// <summary>
    /// Keeps the loop running in written order and suppresses <c>CS2CUDA052</c> when independence is not proven.
    /// </summary>
    AsWritten = 0,

    /// <summary>
    /// Declares that loop iterations do not conflict; triggers <c>CS2CUDA054</c> if a loop-carried dependency is found.
    /// </summary>
    Any = 1
}
