using System.Collections.Concurrent;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaSourcePathMapper(string? sourceRoot)
{
    private readonly string? normalizedSourceRoot = sourceRoot is null
        ? null
        : Path.GetFullPath(sourceRoot);
    private readonly ConcurrentDictionary<SyntaxTree, TreeEntry> treeCache =
        new(ReferenceEqualityComparer.Instance);
    private readonly ConcurrentDictionary<string, string?> pathCache =
        new(StringComparer.Ordinal);

    public CudaMappedLocation? Map(Location location)
    {
        if (location == Location.None || !location.IsInSource || location.SourceTree is not { } tree)
            return null;

        var entry = GetTreeEntry(tree);
        if (!entry.HasLineMappings)
        {
            if (entry.EscapedPath is not { } escapedPath || entry.Lines is not { } lines)
                return null;

            var line = lines.IndexOf(location.SourceSpan.Start) + 1;
            return new CudaMappedLocation(line, escapedPath);
        }

        var span = location.GetMappedLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
            span = location.GetLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
            return null;

        if (GetOrAddPath(span.Path) is not { } mappedPath)
            return null;

        return new CudaMappedLocation(
            span.StartLinePosition.Line + 1,
            mappedPath);
    }

    public bool TryGetSimpleTree(
        SyntaxTree tree,
        out TextLineCollection? lines,
        out string? escapedPath)
    {
        var entry = GetTreeEntry(tree);
        if (!entry.HasLineMappings)
        {
            lines = entry.Lines;
            escapedPath = entry.EscapedPath;
            return true;
        }
        lines = null;
        escapedPath = null;
        return false;
    }

    private TreeEntry GetTreeEntry(SyntaxTree tree)
    {
        if (treeCache.TryGetValue(tree, out var entry))
            return entry;
        return treeCache.GetOrAdd(
            tree,
            static (syntaxTree, mapper) => mapper.CreateTreeEntry(syntaxTree),
            this);
    }

    public static string EscapeDirectivePath(string path)
    {
        var needsEscape = false;
        foreach (var character in path)
        {
            if (character is '\\' or '"' || char.IsControl(character))
            {
                needsEscape = true;
                break;
            }
        }
        if (!needsEscape)
            return path;

        var result = new StringBuilder(path.Length + 4);
        foreach (var character in path)
        {
            switch (character)
            {
                case '\\':
                    result.Append("\\\\");
                    break;
                case '"':
                    result.Append("\\\"");
                    break;
                case '\r':
                    result.Append("\\r");
                    break;
                case '\n':
                    result.Append("\\n");
                    break;
                default:
                    result.Append(char.IsControl(character) ? '_' : character);
                    break;
            }
        }
        return result.ToString();
    }

    private TreeEntry CreateTreeEntry(SyntaxTree tree)
    {
        if (HasAnyLineMappings(tree))
            return new TreeEntry(HasLineMappings: true, Lines: null, EscapedPath: null);

        var escapedPath = string.IsNullOrWhiteSpace(tree.FilePath)
            ? null
            : GetOrAddPath(tree.FilePath);
        var lines = escapedPath is null ? null : tree.GetText().Lines;
        return new TreeEntry(HasLineMappings: false, Lines: lines, EscapedPath: escapedPath);
    }

    private static bool HasAnyLineMappings(SyntaxTree tree)
    {
        if (!tree.GetRoot().ContainsDirectives)
            return false;

        using var enumerator = tree.GetLineMappings().GetEnumerator();
        return enumerator.MoveNext();
    }

    private string? GetOrAddPath(string rawPath)
    {
        if (pathCache.TryGetValue(rawPath, out var cached))
            return cached;
        return pathCache.GetOrAdd(
            rawPath,
            static (path, mapper) => mapper.CreateCachedPath(path),
            this);
    }

    private string? CreateCachedPath(string rawPath)
    {
        var normalized = NormalizePath(rawPath);
        return normalized.Length == 0 ? null : EscapeDirectivePath(normalized);
    }

    private string NormalizePath(string path)
    {
        try
        {
            var absolutePath = Path.IsPathFullyQualified(path)
                ? Path.GetFullPath(path)
                : normalizedSourceRoot is null
                    ? path
                    : Path.GetFullPath(Path.Combine(normalizedSourceRoot, path));
            path = normalizedSourceRoot is null
                ? absolutePath
                : Path.GetRelativePath(normalizedSourceRoot, absolutePath);
        }
        catch (Exception exception) when (
            exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            path = path.Trim();
        }

        var normalized = path.Replace('\\', '/');
        var hasControl = false;
        foreach (var character in normalized)
        {
            if (char.IsControl(character))
            {
                hasControl = true;
                break;
            }
        }
        if (!hasControl)
            return normalized;

        return string.Create(normalized.Length, normalized, static (destination, source) =>
        {
            for (var index = 0; index < source.Length; index++)
            {
                var character = source[index];
                destination[index] = char.IsControl(character) ? '_' : character;
            }
        });
    }

    private readonly record struct TreeEntry(
        bool HasLineMappings,
        TextLineCollection? Lines,
        string? EscapedPath);
}
