namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Options for <see cref="CudaSourceComparison.Compare"/>.
/// </summary>
public sealed class CudaSourceComparisonOptions
{
    /// <summary>
    /// Gets a value indicating whether <c>\r\n</c> and <c>\r</c> are treated as <c>\n</c> before the comparison.
    /// The default is <see langword="true"/>.
    /// </summary>
    public bool NormalizeLineEndings { get; init; } = true;

    /// <summary>
    /// Gets the number of unchanged lines shown around each change. The default is 3. A negative value is a
    /// configuration error.
    /// </summary>
    public int ContextLines { get; init; } = 3;

    /// <summary>
    /// Gets the largest number of hunks written to the diff. The default is 10. A value of zero or less is a
    /// configuration error.
    /// </summary>
    public int MaxHunks { get; init; } = 10;
}
