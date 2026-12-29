using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class SyntaxNodeReferenceComparer : IEqualityComparer<SyntaxNode>
{
    public static SyntaxNodeReferenceComparer Instance { get; } = new();

    private SyntaxNodeReferenceComparer()
    {
    }

    public bool Equals(SyntaxNode? x, SyntaxNode? y) => ReferenceEquals(x, y);

    public int GetHashCode(SyntaxNode obj) =>
        unchecked((obj.SpanStart * 397) ^ (obj.Span.Length << 16) ^ obj.RawKind);
}
