namespace Supprocom.CSharp2CUDA;

/// <summary>
/// Options for <see cref="CudaSourceEmbedding.CreateCSharpClass"/>.
/// </summary>
public sealed class CudaSourceEmbeddingOptions
{
    /// <summary>
    /// Gets a value indicating whether the generated class is <see langword="public"/>. The default is
    /// <see langword="false"/>, which generates an <see langword="internal"/> class.
    /// </summary>
    public bool Public { get; init; }

    /// <summary>
    /// Gets the number of source lines in each generated string constant. The default is 500. A value of zero or
    /// less is a configuration error. Long concatenation chains overflow the stack of the compiler's analyzers,
    /// so the source is split into several constants that are joined by one short chain.
    /// </summary>
    public int LinesPerPart { get; init; } = 500;

    /// <summary>
    /// Gets the name of the constant that holds the whole source. The default is <c>Source</c>.
    /// </summary>
    public string MemberName { get; init; } = "Source";
}
