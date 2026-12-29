using System.Collections.Concurrent;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.Emission;

internal sealed class CudaSourcePathMapper(string? sourceRoot)
{
    private readonly string? normalizedSourceRoot = sourceRoot is null
        ? null
        : Path.GetFullPath(sourceRoot);
    private TreeEntry? firstTree;
    private ConcurrentDictionary<SyntaxTree, TreeEntry>? treeCache;
    private CachedPath? firstPath;
    private ConcurrentDictionary<string, CachedPath>? pathCache;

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

    public bool TryMapDirective(
        SyntaxNode syntax,
        out int sourceLine,
        [NotNullWhen(true)] out string? directiveSuffix)
    {
        if (syntax.SyntaxTree is not { } tree)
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

            sourceLine = lines.IndexOf(syntax.SpanStart) + 1;
            directiveSuffix = suffix;
            return true;
        }

        return TryMapLineMappedLocation(syntax.GetLocation(), out sourceLine, out directiveSuffix);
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
        var first = Volatile.Read(ref firstTree);
        if (first is not null && ReferenceEquals(first.Tree, tree))
            return first;
        if (first is null)
        {
            var created = CreateTreeEntry(tree);
            var existing = Interlocked.CompareExchange(ref firstTree, created, null);
            if (existing is null)
                return created;
            if (ReferenceEquals(existing.Tree, tree))
                return existing;
            return GetOrAddTreeCacheSlow(tree, created);
        }
        return GetOrAddTreeCacheSlow(tree, precomputed: null);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private TreeEntry GetOrAddTreeCacheSlow(SyntaxTree tree, TreeEntry? precomputed)
    {
        var cache = Volatile.Read(ref treeCache);
        if (cache is null)
        {
            var created = new ConcurrentDictionary<SyntaxTree, TreeEntry>(
                Math.Min(Environment.ProcessorCount, 4),
                8,
                ReferenceEqualityComparer.Instance);
            cache = Interlocked.CompareExchange(ref treeCache, created, null) ?? created;
        }
        if (cache.TryGetValue(tree, out var entry))
            return entry;
        if (precomputed is not null)
            return cache.GetOrAdd(tree, precomputed);
        return cache.GetOrAdd(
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
        [NotNullWhen(true)] out CachedPath? cachedPath)
    {
        var span = location.GetMappedLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
            span = location.GetLineSpan();
        if (!span.IsValid || string.IsNullOrWhiteSpace(span.Path))
        {
            sourceLine = 0;
            cachedPath = null;
            return false;
        }

        var path = GetOrAddPath(span.Path);
        if (path.DirectiveSuffix is null)
        {
            sourceLine = 0;
            cachedPath = null;
            return false;
        }

        cachedPath = path;
        sourceLine = span.StartLinePosition.Line + 1;
        return true;
    }

    private TreeEntry CreateTreeEntry(SyntaxTree tree)
    {
        if (HasAnyLineMappings(tree))
            return new TreeEntry(tree, hasLineMappings: true, lines: null, escapedPath: null, directiveSuffix: null);

        var cachedPath = string.IsNullOrWhiteSpace(tree.FilePath)
            ? null
            : GetOrAddPath(tree.FilePath);
        var lines = cachedPath?.DirectiveSuffix is null ? null : tree.GetText().Lines;
        return new TreeEntry(
            tree,
            hasLineMappings: false,
            lines,
            cachedPath?.EscapedPath,
            cachedPath?.DirectiveSuffix);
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
        var first = Volatile.Read(ref firstPath);
        if (first is not null && string.Equals(first.RawPath, rawPath, StringComparison.Ordinal))
            return first;
        if (first is null)
        {
            var created = CreateCachedPath(rawPath);
            var existing = Interlocked.CompareExchange(ref firstPath, created, null);
            if (existing is null)
                return created;
            if (string.Equals(existing.RawPath, rawPath, StringComparison.Ordinal))
                return existing;
            return GetOrAddPathCacheSlow(rawPath, created);
        }
        return GetOrAddPathCacheSlow(rawPath, precomputed: null);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private CachedPath GetOrAddPathCacheSlow(string rawPath, CachedPath? precomputed)
    {
        var cache = Volatile.Read(ref pathCache);
        if (cache is null)
        {
            var created = new ConcurrentDictionary<string, CachedPath>(
                Math.Min(Environment.ProcessorCount, 4),
                8,
                StringComparer.Ordinal);
            cache = Interlocked.CompareExchange(ref pathCache, created, null) ?? created;
        }
        if (cache.TryGetValue(rawPath, out var cached))
            return cached;
        if (precomputed is not null)
            return cache.GetOrAdd(rawPath, precomputed);
        return cache.GetOrAdd(
            rawPath,
            static (path, mapper) => mapper.CreateCachedPath(path),
            this);
    }

    private CachedPath CreateCachedPath(string rawPath)
    {
        var normalized = NormalizePath(rawPath);
        if (normalized.Length == 0)
            return new CachedPath(rawPath, escapedPath: null, directiveSuffix: null);
        var escaped = EscapeDirectivePath(normalized);
        var directiveSuffix = string.Concat(" \"", escaped, "\"\n");
        return new CachedPath(rawPath, escaped, directiveSuffix);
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

    private sealed class CachedPath(
        string rawPath,
        string? escapedPath,
        string? directiveSuffix)
    {
        public string RawPath { get; } = rawPath;

        public string? EscapedPath { get; } = escapedPath;

        public string? DirectiveSuffix { get; } = directiveSuffix;
    }

    private sealed class TreeEntry(
        SyntaxTree tree,
        bool hasLineMappings,
        TextLineCollection? lines,
        string? escapedPath,
        string? directiveSuffix)
    {
        public SyntaxTree Tree { get; } = tree;

        public bool HasLineMappings { get; } = hasLineMappings;

        public TextLineCollection? Lines { get; } = lines;

        public string? EscapedPath { get; } = escapedPath;

        public string? DirectiveSuffix { get; } = directiveSuffix;
    }
}
