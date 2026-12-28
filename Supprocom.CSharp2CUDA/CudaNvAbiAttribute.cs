namespace Supprocom.CSharp2CUDA;

/// <summary>Emits <c>#pragma nv_abi</c> directly above a device function's prototype and definition. Does nothing on the CPU.</summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaNvAbiAttribute : Attribute
{
    /// <summary>Gets or sets the <c>preserve_n_data</c> count. A negative value leaves it unset.</summary>
    public int PreserveData { get; set; } = -1;

    /// <summary>Gets or sets the <c>preserve_n_control</c> count. A negative value leaves it unset.</summary>
    public int PreserveControl { get; set; } = -1;
}
