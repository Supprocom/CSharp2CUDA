namespace Supprocom.CSharp2CUDA.FastPath;

internal readonly record struct FastMappedLine(
    string SourcePath,
    int SourceLine,
    string EscapedSourcePath);

internal sealed record FastLoweredFunction(
    FastMethodSymbol Method,
    string BodyCode,
    bool UsesArrayViews,
    bool UsesAtomics,
    HashSet<string> DotNetHelpers,
    HashSet<string> SystemHeaders);

internal sealed class FastFunctionLoweringContext(
    FastModulePlan modulePlan,
    FastMethodSymbol method,
    string escapedFilePath,
    string sourceFilePath,
    bool emitLineDirectives)
{
    private int tempCounter;
    private int continueLabelCounter;

    public FastModulePlan ModulePlan { get; } = modulePlan;

    public FastMethodSymbol Method { get; } = method;

    public string EscapedFilePath { get; } = escapedFilePath;

    public string SourceFilePath { get; } = sourceFilePath;

    public bool EmitLineDirectives { get; } = emitLineDirectives;

    public bool UsesArrayViews { get; set; }

    public bool UsesAtomics { get; set; }

    public HashSet<string> DotNetHelpers { get; } = new(StringComparer.Ordinal);

    public HashSet<string> SystemHeaders { get; } = new(StringComparer.Ordinal);

    public string NextTempName() => $"csharp2cuda_temp_{tempCounter++}";

    public string NextContinueLabel() => $"csharp2cuda_for_continue_{continueLabelCounter++}";
}
