
namespace Supprocom.CSharp2CUDA;

[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaGlobalAttribute : Attribute
{
    public string? Name { get; set; }
    public bool ExternC { get; set; } = true;
    /// <summary>Gets or sets whether this kernel is emitted as <c>__tile_global__</c>.</summary>
    public bool Tile { get; set; }
}
