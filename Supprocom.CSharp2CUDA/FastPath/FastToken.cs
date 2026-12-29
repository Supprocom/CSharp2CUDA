using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.FastPath;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct FastToken(
    FastTokenKind Kind,
    int Start,
    int Length,
    int Line,
    int EndLine)
{
    public ReadOnlySpan<char> AsSpan(string source) => source.AsSpan(Start, Length);

    public string GetText(string source) => source.Substring(Start, Length);
}
