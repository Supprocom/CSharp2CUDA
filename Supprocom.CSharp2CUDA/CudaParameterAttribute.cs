namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Marks a static field of a translation class as a specialization parameter. On the CPU it is an ordinary
/// static field. On the device it is a literal (baked, the default) or a <c>__constant__</c> symbol (runtime),
/// chosen by <see cref="CudaTranspilationOptions"/>.
/// </summary>
[AttributeUsage(AttributeTargets.Field, AllowMultiple = false, Inherited = false)]
public sealed class CudaParameterAttribute : Attribute
{
    /// <summary>Gets or sets the CUDA symbol name. The default is the field identifier.</summary>
    public string? Name { get; set; }

    /// <summary>
    /// Gets or sets where a baked array lives. The default is <see cref="CudaMemory.Constant"/>.
    /// <see cref="CudaMemory.Global"/> is valid only for baked arrays.
    /// </summary>
    public CudaMemory Memory { get; set; }
}
