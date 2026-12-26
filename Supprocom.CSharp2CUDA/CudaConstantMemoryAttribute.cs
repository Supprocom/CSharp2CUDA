namespace Supprocom.CSharp2CUDA;

/// <summary>Declares a file-scope <c>__constant__</c> variable. On the CPU it is an ordinary static field.</summary>
[AttributeUsage(AttributeTargets.Field, AllowMultiple = false, Inherited = false)]
public sealed class CudaConstantMemoryAttribute : Attribute
{
    /// <summary>Gets or sets the element count for an array variable.</summary>
    public int Length { get; set; }
}
