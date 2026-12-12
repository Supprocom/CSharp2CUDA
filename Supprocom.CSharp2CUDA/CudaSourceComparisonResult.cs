namespace Supprocom.CSharp2CUDA;

/// <summary>
/// The outcome of <see cref="CudaSourceComparison.Compare"/>.
/// </summary>
public sealed class CudaSourceComparisonResult
{
    internal CudaSourceComparisonResult(bool areEqual, int? firstDifferentLine, string unifiedDiff)
    {
        AreEqual = areEqual;
        FirstDifferentLine = firstDifferentLine;
        UnifiedDiff = unifiedDiff;
    }

    /// <summary>
    /// Gets a value indicating whether the two texts are equal.
    /// </summary>
    public bool AreEqual { get; }

    /// <summary>
    /// Gets the 1-based number of the first line that differs, or <see langword="null"/> when the texts are equal.
    /// </summary>
    public int? FirstDifferentLine { get; }

    /// <summary>
    /// Gets the differences in the unified diff format, or an empty string when the texts are equal. Every line,
    /// the last one included, ends with a line feed.
    /// </summary>
    public string UnifiedDiff { get; }
}
