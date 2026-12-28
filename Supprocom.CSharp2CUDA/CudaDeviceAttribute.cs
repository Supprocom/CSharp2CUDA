
namespace Supprocom.CSharp2CUDA;

[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaDeviceAttribute : Attribute
{
    public string? Name { get; set; }
    /// <summary>Gets or sets whether this device function is emitted as <c>__tile__</c>.</summary>
    public bool Tile { get; set; }
}
