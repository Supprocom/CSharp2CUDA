namespace Supprocom.CSharp2CUDA;

/// <summary>Translates a <see cref="CudaDeviceAttribute"/> void method to a single inline PTX <c>asm</c> statement. On the CPU its C# body runs as written.</summary>
/// <param name="template">The PTX template string.</param>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class CudaAsmAttribute(string template) : Attribute
{
    /// <summary>Gets the PTX template string.</summary>
    public string Template { get; } = template;

    /// <summary>Gets or sets whether to emit <c>asm volatile</c>.</summary>
    public bool Volatile { get; set; }

    /// <summary>Gets or sets the clobber list.</summary>
    public string[]? Clobbers { get; set; }
}
