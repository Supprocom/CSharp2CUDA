namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed record FastLoweredFunction(
    FastMethodSymbol Method,
    string BodyCode,
    bool UsesArrayViews,
    bool UsesAtomics,
    HashSet<string> DotNetHelpers,
    HashSet<string> SystemHeaders);
