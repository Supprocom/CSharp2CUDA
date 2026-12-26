namespace Supprocom.CSharp2CUDA;

[AttributeUsage(AttributeTargets.Field, AllowMultiple = false, Inherited = false)]
public sealed class CudaConstantAttribute : Attribute
{
    /// <summary>Gets or sets the compile-time length of the constant array.</summary>
    public int Length { get; set; }
}
