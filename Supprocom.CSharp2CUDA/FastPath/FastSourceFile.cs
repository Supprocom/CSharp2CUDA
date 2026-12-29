namespace Supprocom.CSharp2CUDA.FastPath;

internal sealed class FastSourceFile(string filePath, string source, FastToken[] tokens)
{
    public string FilePath { get; } = filePath;

    public string Source { get; } = source;

    public FastToken[] Tokens { get; } = tokens;
}
