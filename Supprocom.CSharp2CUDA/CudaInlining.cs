namespace Supprocom.CSharp2CUDA;

/// <summary>How the CUDA compiler treats calls to a device function.</summary>
public enum CudaInlining
{
    /// <summary>The function is emitted <c>__noinline__</c>.</summary>
    Never = 0,

    /// <summary>The function is emitted <c>__forceinline__</c>.</summary>
    Always = 1,

    /// <summary>The function is emitted <c>__inline_hint__</c>.</summary>
    Hint = 2
}
