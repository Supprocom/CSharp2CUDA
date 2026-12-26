namespace Supprocom.CSharp2CUDA;

public sealed class CudaTranspilationOptions
{
    public string NewLine { get; init; } = "\n";

    public bool EmitLineDirectives { get; init; } = true;

    public string? SourceRoot { get; init; }

    /// <summary>
    /// Gets a value indicating whether the emitted module refuses to compile unless the compiler uses exact
    /// floating-point options (<c>--use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false</c>).
    /// The default is <see langword="true"/>. Set it to <see langword="false"/> only for code that tolerates
    /// fast math; no other output changes.
    /// </summary>
    public bool RequireExactMathOptions { get; init; } = true;

    /// <summary>
    /// Gets the values of baked <c>[CudaParameter]</c> fields, by managed name such as <c>Demo.Layout.RowCount</c>.
    /// Each value's runtime type must be exactly the field's type. The default is empty.
    /// </summary>
    public IReadOnlyDictionary<string, object> Specializations { get; init; } =
        new Dictionary<string, object>(StringComparer.Ordinal);

    /// <summary>
    /// Gets the cache to use for successful transpilations. When <see langword="null"/>,
    /// <see cref="CudaTranspilationCache.Default"/> is used (256 entries in memory, nothing on disk).
    /// </summary>
    public CudaTranspilationCache? Cache { get; init; }

    internal bool TranspileAttributedClassesOnly { get; init; }
}
