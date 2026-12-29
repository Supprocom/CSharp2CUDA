using System.Collections.Concurrent;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA;

// All names in the source of a compilation, found in one walk of its trees, so that no search walks them again.
internal sealed class CudaSourceNames
{
    private readonly CudaCompilationAnalysis? compilationAnalysis;
    private readonly Dictionary<SyntaxTree, int> treeOrdinals;
    private readonly Dictionary<string, NameEntries> byName;
    private readonly ConcurrentDictionary<SyntaxTree, SemanticModel>? models;

    public CudaSourceNames(
        CSharpCompilation compilation,
        CudaCompilationAnalysis? compilationAnalysis = null)
    {
        Compilation = compilation;
        this.compilationAnalysis = compilationAnalysis;
        if (compilationAnalysis is null)
            models = new();
        var trees = compilation.SyntaxTrees;
        treeOrdinals = new Dictionary<SyntaxTree, int>(trees.Length);
        var buckets = new Dictionary<string, NameBucket>(StringComparer.Ordinal);
        for (var treeIndex = 0; treeIndex < trees.Length; treeIndex++)
        {
            var tree = trees[treeIndex];
            treeOrdinals.Add(tree, treeIndex);
            CollectTreeNames(tree.GetRoot(), (long)treeIndex << 32, buckets);
        }
        byName = new Dictionary<string, NameEntries>(buckets.Count, StringComparer.Ordinal);
        foreach (var (name, bucket) in buckets)
            byName.Add(name, bucket.ToEntries());
        HasFriendAssemblies = HasInternalsVisibleTo(compilation.Assembly);
    }

    public CSharpCompilation Compilation { get; }

    // Internal names can then be used by another assembly.
    public bool HasFriendAssemblies { get; }

    public IReadOnlyList<SimpleNameSyntax> Named(string name) =>
        byName.TryGetValue(name, out var entries) ? entries.Nodes : [];

    public ReadOnlySpan<SimpleNameSyntax> NamedSpan(string name)
    {
        if (!byName.TryGetValue(name, out var entries))
            return [];
        return entries.Nodes;
    }

    public ReadOnlySpan<SimpleNameSyntax> NamedIn(string name, SyntaxNode scope)
    {
        if (!byName.TryGetValue(name, out var entries))
            return [];
        if (!treeOrdinals.TryGetValue(scope.SyntaxTree, out var treeIndex))
            return CollectFallbackNames(name, scope);
        var keys = entries.Keys;
        var nodes = entries.Nodes;
        var prefix = (long)treeIndex << 32;
        var scopeSpan = scope.Span;
        var startKey = prefix | (uint)scopeSpan.Start;
        var endKey = prefix | (uint)scopeSpan.End;
        var start = FindLowerBound(keys, startKey);
        while (start < keys.Length && keys[start] == startKey && !IsDescendantOf(nodes[start], scope))
            start++;
        var end = start;
        while (end < keys.Length && keys[end] < endKey)
            end++;
        while (end < keys.Length && keys[end] == endKey && IsDescendantOf(nodes[end], scope))
            end++;
        return nodes.AsSpan(start, end - start);
    }

    public SemanticModel GetModel(SyntaxTree tree) =>
        compilationAnalysis is not null
            ? compilationAnalysis.GetSemanticModel(tree)
            : models!.GetOrAdd(
                tree,
                static (syntaxTree, compilation) => compilation.GetSemanticModel(syntaxTree),
                Compilation);

    private static void CollectTreeNames(
        SyntaxNode root,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets)
    {
        foreach (var node in root.DescendantNodes())
        {
            if (node is not SimpleNameSyntax name)
                continue;
            var text = name.Identifier.ValueText;
            if (!buckets.TryGetValue(text, out var bucket))
            {
                bucket = new NameBucket();
                buckets.Add(text, bucket);
            }
            bucket.Add(treeKeyPrefix | (uint)name.SpanStart, name);
        }
    }

    private static int FindLowerBound(long[] keys, long target)
    {
        var index = Array.BinarySearch(keys, target);
        if (index < 0)
            return ~index;
        while (index > 0 && keys[index - 1] == target)
            index--;
        return index;
    }

    private static bool IsDescendantOf(SyntaxNode node, SyntaxNode scope)
    {
        for (var current = node.Parent; current is not null; current = current.Parent)
        {
            if (current == scope)
                return true;
        }
        return false;
    }

    private static SimpleNameSyntax[] CollectFallbackNames(string name, SyntaxNode scope)
    {
        var results = new List<SimpleNameSyntax>();
        foreach (var node in scope.DescendantNodes())
        {
            if (node is SimpleNameSyntax simpleName &&
                string.Equals(simpleName.Identifier.ValueText, name, StringComparison.Ordinal))
            {
                results.Add(simpleName);
            }
        }
        return [.. results];
    }

    private static bool HasInternalsVisibleTo(IAssemblySymbol assembly)
    {
        foreach (var attribute in assembly.GetAttributes())
        {
            if (attribute.AttributeClass is
                {
                    Name: "InternalsVisibleToAttribute",
                    Arity: 0,
                    ContainingType: null,
                    ContainingNamespace:
                    {
                        IsGlobalNamespace: false,
                        Name: "CompilerServices",
                        ContainingNamespace:
                        {
                            IsGlobalNamespace: false,
                            Name: "Runtime",
                            ContainingNamespace:
                            {
                                IsGlobalNamespace: false,
                                Name: "System",
                                ContainingNamespace.IsGlobalNamespace: true
                            }
                        }
                    }
                })
            {
                return true;
            }
        }
        return false;
    }

    private sealed class NameBucket
    {
        private readonly List<long> keys = [];
        private readonly List<SimpleNameSyntax> nodes = [];

        public void Add(long key, SimpleNameSyntax node)
        {
            keys.Add(key);
            nodes.Add(node);
        }

        public NameEntries ToEntries() => new([.. keys], [.. nodes]);
    }

    private sealed class NameEntries(long[] keys, SimpleNameSyntax[] nodes)
    {
        public long[] Keys { get; } = keys;

        public SimpleNameSyntax[] Nodes { get; } = nodes;
    }
}
