using System.Collections.Concurrent;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA;

// All names in the source of a compilation, found in one walk of its trees, so that no search walks them again.
internal sealed class CudaSourceNames
{
    private readonly CudaCompilationAnalysis? compilationAnalysis;
    private readonly SyntaxTree? singleTree;
    private readonly Dictionary<SyntaxTree, int>? treeOrdinals;
    private readonly Dictionary<string, NameBucket> byName;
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
        if (trees.Length == 1)
            singleTree = trees[0];
        else if (trees.Length > 1)
            treeOrdinals = new Dictionary<SyntaxTree, int>(trees.Length);
        byName = new Dictionary<string, NameBucket>(StringComparer.Ordinal);
        var stack = new Stack<SyntaxNode>(64);
        for (var treeIndex = 0; treeIndex < trees.Length; treeIndex++)
        {
            var tree = trees[treeIndex];
            treeOrdinals?.Add(tree, treeIndex);
            CollectTreeNames(tree.GetRoot(), (long)treeIndex << 32, byName, stack);
        }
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
        return CollectionsMarshal.AsSpan(entries.Nodes);
    }

    public ReadOnlySpan<SimpleNameSyntax> NamedIn(string name, SyntaxNode scope)
    {
        if (!byName.TryGetValue(name, out var entries))
            return [];
        if (!TryGetTreeOrdinal(scope.SyntaxTree, out var treeIndex))
            return CollectFallbackNames(name, scope);
        var keys = CollectionsMarshal.AsSpan(entries.Keys);
        var nodes = CollectionsMarshal.AsSpan(entries.Nodes);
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
        return nodes[start..end];
    }

    public SemanticModel GetModel(SyntaxTree tree) =>
        compilationAnalysis is not null
            ? compilationAnalysis.GetSemanticModel(tree)
            : models!.GetOrAdd(
                tree,
                static (syntaxTree, compilation) => compilation.GetSemanticModel(syntaxTree),
                Compilation);

    private bool TryGetTreeOrdinal(SyntaxTree tree, out int treeIndex)
    {
        if (singleTree is not null)
        {
            treeIndex = 0;
            return ReferenceEquals(tree, singleTree);
        }
        if (treeOrdinals is not null)
            return treeOrdinals.TryGetValue(tree, out treeIndex);
        treeIndex = 0;
        return false;
    }

    private static void CollectTreeNames(
        SyntaxNode root,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets,
        Stack<SyntaxNode> stack)
    {
        PushChildren(root, stack);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (node is IdentifierNameSyntax identifier)
            {
                AddName(identifier, treeKeyPrefix, buckets);
                continue;
            }
            if (node is GenericNameSyntax generic)
            {
                AddName(generic, treeKeyPrefix, buckets);
                PushChildren(generic, stack);
                continue;
            }
            if (node is LiteralExpressionSyntax or PredefinedTypeSyntax)
                continue;
            PushChildren(node, stack);
        }
    }

    private static void AddName(
        SimpleNameSyntax name,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets)
    {
        var text = name.Identifier.ValueText;
        ref var bucket = ref CollectionsMarshal.GetValueRefOrAddDefault(buckets, text, out _);
        bucket ??= new NameBucket();
        bucket.Add(treeKeyPrefix | (uint)name.SpanStart, name);
    }

    private static void PushChildren(SyntaxNode node, Stack<SyntaxNode> stack)
    {
        foreach (var child in node.ChildNodesAndTokens().Reverse())
        {
            if (child.AsNode() is { } childNode)
                stack.Push(childNode);
        }
    }

    private static int FindLowerBound(ReadOnlySpan<long> keys, long target)
    {
        var index = keys.BinarySearch(target);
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
        var stack = new Stack<SyntaxNode>(32);
        PushChildren(scope, stack);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (node is IdentifierNameSyntax identifier)
            {
                if (string.Equals(identifier.Identifier.ValueText, name, StringComparison.Ordinal))
                    results.Add(identifier);
                continue;
            }
            if (node is GenericNameSyntax generic)
            {
                if (string.Equals(generic.Identifier.ValueText, name, StringComparison.Ordinal))
                    results.Add(generic);
                PushChildren(generic, stack);
                continue;
            }
            if (node is LiteralExpressionSyntax or PredefinedTypeSyntax)
                continue;
            PushChildren(node, stack);
        }
        return [.. results];
    }

    private static bool HasInternalsVisibleTo(IAssemblySymbol assembly)
    {
        var attributes = assembly.GetAttributes();
        if (attributes.IsEmpty)
            return false;
        foreach (var attribute in attributes)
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
        public List<long> Keys { get; } = [];

        public List<SimpleNameSyntax> Nodes { get; } = [];

        public void Add(long key, SimpleNameSyntax node)
        {
            Keys.Add(key);
            Nodes.Add(node);
        }
    }
}
