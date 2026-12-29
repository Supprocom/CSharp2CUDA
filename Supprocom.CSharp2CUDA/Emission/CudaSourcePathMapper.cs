using System.Collections.Concurrent;
using System.Diagnostics.CodeAnalysis;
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
    private readonly ConcurrentDictionary<string, CachedPath> pathCache =
        new(StringComparer.Ordinal);

    public CudaMappedLocation? Map(Location location)
    {
        if (ReferenceEquals(location, Location.None) || location.SourceTree is not { } tree)
            return null;

        var entry = GetTreeEntry(tree);
        if (!entry.HasLineMappings)
        {
            if (entry.EscapedPath is not { } escapedPath || entry.Lines is not { } lines)
                return null;

            var line = lines.IndexOf(location.SourceSpan.Start) + 1;
            return new CudaMappedLocation(line, escapedPath);
        }

        return TryMapMappedPath(location, out var sourceLine, out var cachedPath) &&
            cachedPath.EscapedPath is { } mappedPath
            ? new CudaMappedLocation(sourceLine, mappedPath)
            : null;
    }

    public bool TryMapDirective(
        Location location,
        out int sourceLine,
        [NotNullWhen(true)] out string? directiveSuffix)
    {
        if (ReferenceEquals(location, Location.None) || location.SourceTree is not { } tree)
        {
            sourceLine = 0;
            directiveSuffix = null;
            return false;
        }

        var entry = GetTreeEntry(tree);
        if (!entry.HasLineMappings)
        {
            if (entry.DirectiveSuffix is not { } suffix || entry.Lines is not { } lines)
            {
                sourceLine = 0;
                directiveSuffix = null;
                return false;
            }

            sourceLine = lines.IndexOf(location.SourceSpan.Start) + 1;
            directiveSuffix = suffix;
            return true;
        }

        return TryMapLineMappedLocation(location, out sourceLine, out directiveSuffix);
    }

    public bool TryMapLineMappedLocation(
        Location location,
        out int sourceLine,
        [NotNullWhen(true)] out string? directiveSuffix)
    {
        if (TryMapMappedPath(location, out sourceLine, out var cachedPath) &&
            cachedPath.DirectiveSuffix is { } suffix)
        {
            directiveSuffix = suffix;
            return true;
        }

        sourceLine = 0;
        directiveSuffix = null;
        return false;
    }

    public bool TryGetSimpleTree(
        SyntaxTree tree,
        out TextLineCollection? lines,
        out string? directiveSuffix)
    {
        var entry = GetTreeEntry(tree);
        if (!entry.HasLineMappings)
        {
            lines = entry.Lines;
            directiveSuffix = entry.DirectiveSuffix;
            return true;
        }
        lines = null;
        directiveSuffix = null;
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

    private bool TryMapMappedPath(
        Location location,
        out int sourceLine,
        out CachedPath cachedPath)
    {
        var span = location.GetMappedLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
            span = location.GetLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
        {
            sourceLine = 0;
            cachedPath = default;
            return false;
        }

        cachedPath = GetOrAddPath(span.Path);
        if (cachedPath.DirectiveSuffix is null)
        {
            sourceLine = 0;
            return false;
        }

        sourceLine = span.StartLinePosition.Line + 1;
        return true;
    }

    private TreeEntry CreateTreeEntry(SyntaxTree tree)
    {
        if (HasAnyLineMappings(tree))
            return new TreeEntry(HasLineMappings: true, Lines: null, EscapedPath: null, DirectiveSuffix: null);

        var cachedPath = string.IsNullOrWhiteSpace(tree.FilePath)
            ? default
            : GetOrAddPath(tree.FilePath);
        var lines = cachedPath.DirectiveSuffix is null ? null : tree.GetText().Lines;
        return new TreeEntry(
            HasLineMappings: false,
            Lines: lines,
            EscapedPath: cachedPath.EscapedPath,
            DirectiveSuffix: cachedPath.DirectiveSuffix);
    }

    private static bool HasAnyLineMappings(SyntaxTree tree)
    {
        if (!tree.GetRoot().ContainsDirectives)
            return false;

        using var enumerator = tree.GetLineMappings().GetEnumerator();
        return enumerator.MoveNext();
    }

    private CachedPath GetOrAddPath(string rawPath)
    {
        if (pathCache.TryGetValue(rawPath, out var cached))
            return cached;
        return pathCache.GetOrAdd(
            rawPath,
            static (path, mapper) => mapper.CreateCachedPath(path),
            this);
    }

    private CachedPath CreateCachedPath(string rawPath)
    {
        var normalized = NormalizePath(rawPath);
        if (normalized.Length == 0)
            return default;
        var escaped = EscapeDirectivePath(normalized);
        var directiveSuffix = string.Concat(" \"", escaped, "\"\n");
        return new CachedPath(escaped, directiveSuffix);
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

    private readonly record struct CachedPath(
        string? EscapedPath,
        string? DirectiveSuffix);

    private readonly record struct TreeEntry(
        bool HasLineMappings,
        TextLineCollection? Lines,
        string? EscapedPath,
        string? DirectiveSuffix);
}
