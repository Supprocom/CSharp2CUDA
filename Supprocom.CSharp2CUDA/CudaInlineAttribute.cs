namespace Supprocom.CSharp2CUDA;

/// <summary>Controls inlining of the device function this method is emitted as.</summary>
/// <param name="inlining">The inlining directive.</param>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaInlineAttribute(CudaInlining inlining) : Attribute
{
    /// <summary>Gets the inlining directive.</summary>
    public CudaInlining Inlining { get; } = inlining;
}
