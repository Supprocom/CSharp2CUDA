namespace Supprocom.CSharp2CUDA;

[AttributeUsage(AttributeTargets.Field, AllowMultiple = false, Inherited = false)]
public sealed class CudaConstantAttribute : Attribute
{
    /// <summary>Gets or sets where the table lives. The default is <see cref="CudaMemory.Constant"/>.</summary>
    public CudaMemory Memory { get; set; }
}
