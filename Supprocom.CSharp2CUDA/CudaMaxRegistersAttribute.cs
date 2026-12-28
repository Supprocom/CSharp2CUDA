namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>__maxnreg__</c> on a kernel. Does nothing on the CPU.</summary>
/// <param name="registers">The maximum number of registers per thread.</param>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaMaxRegistersAttribute(int registers) : Attribute
{
    /// <summary>Gets the maximum number of registers per thread.</summary>
    public int Registers { get; } = registers;
}
