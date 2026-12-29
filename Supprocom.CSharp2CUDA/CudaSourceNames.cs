using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA;

// All names in the source of a compilation, found in one walk of its trees, so that no search walks them again.
internal sealed class CudaSourceNames
{
    private const int MaxRecursionDepth = 64;

    private readonly CudaCompilationAnalysis? compilationAnalysis;
    private readonly SyntaxTree? singleTree;
    private readonly Dictionary<SyntaxTree, int>? treeOrdinals;
    private readonly Dictionary<string, NameBucket> byName;
    private readonly ConcurrentDictionary<SyntaxTree, SemanticModel>? models;
    private int hasFriendAssembliesState; // 0 = unknown, 1 = false, 2 = true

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
        for (var treeIndex = 0; treeIndex < trees.Length; treeIndex++)
        {
            var tree = trees[treeIndex];
            treeOrdinals?.Add(tree, treeIndex);
            CollectTreeNames(tree.GetRoot(), (long)treeIndex << 32, byName);
        }
    }

    public CSharpCompilation Compilation { get; }

    // Internal names can then be used by another assembly.
    public bool HasFriendAssemblies
    {
        get
        {
            var state = Volatile.Read(ref hasFriendAssembliesState);
            if (state == 0)
            {
                state = HasInternalsVisibleTo(Compilation.Assembly) ? 2 : 1;
                Volatile.Write(ref hasFriendAssembliesState, state);
            }
            return state == 2;
        }
    }

    public IReadOnlyList<SimpleNameSyntax> Named(string name)
    {
        ref var bucket = ref CollectionsMarshal.GetValueRefOrNullRef(byName, name);
        if (Unsafe.IsNullRef(ref bucket))
            return [];
        return bucket.Nodes is { } list ? list : [bucket.SingleNode];
    }

    public ReadOnlySpan<SimpleNameSyntax> NamedSpan(string name)
    {
        ref var bucket = ref CollectionsMarshal.GetValueRefOrNullRef(byName, name);
        if (Unsafe.IsNullRef(ref bucket))
            return [];
        return bucket.Nodes is { } list
            ? CollectionsMarshal.AsSpan(list)
            : MemoryMarshal.CreateReadOnlySpan(ref bucket.SingleNode, 1);
    }

    public ReadOnlySpan<SimpleNameSyntax> NamedIn(string name, SyntaxNode scope)
    {
        ref var bucket = ref CollectionsMarshal.GetValueRefOrNullRef(byName, name);
        if (Unsafe.IsNullRef(ref bucket))
            return [];
        if (!TryGetTreeOrdinal(scope.SyntaxTree, out var treeIndex))
            return CollectFallbackNames(name, scope);
        var prefix = (long)treeIndex << 32;
        var scopeSpan = scope.Span;
        var startKey = prefix | (uint)scopeSpan.Start;
        var endKey = prefix | (uint)scopeSpan.End;
        if (bucket.Nodes is not { } nodeList)
        {
            var key = bucket.SingleKey;
            if (key < startKey || key > endKey)
                return [];
            if ((key == startKey || key == endKey) && !IsDescendantOf(bucket.SingleNode, scope))
                return [];
            return MemoryMarshal.CreateReadOnlySpan(ref bucket.SingleNode, 1);
        }
        var keys = CollectionsMarshal.AsSpan(bucket.Keys!);
        var nodes = CollectionsMarshal.AsSpan(nodeList);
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
        Dictionary<string, NameBucket> buckets)
    {
        foreach (var child in root.ChildNodesAndTokens())
        {
            if (child.AsNode() is { } childNode)
                VisitTreeNode(childNode, treeKeyPrefix, buckets, depth: 0);
        }
    }

    private static void VisitTreeNode(
        SyntaxNode node,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets,
        int depth)
    {
        if (node is IdentifierNameSyntax identifier)
        {
            AddName(identifier, treeKeyPrefix, buckets);
            return;
        }
        if (node is LiteralExpressionSyntax or PredefinedTypeSyntax or ThisExpressionSyntax or BaseExpressionSyntax)
            return;
        if (depth >= MaxRecursionDepth)
        {
            CollectTreeNamesIterative(node, treeKeyPrefix, buckets);
            return;
        }
        var nextDepth = depth + 1;
        if (TryVisitKnownNode(node, treeKeyPrefix, buckets, nextDepth))
            return;
        foreach (var child in node.ChildNodesAndTokens())
        {
            if (child.AsNode() is { } childNode)
                VisitTreeNode(childNode, treeKeyPrefix, buckets, nextDepth);
        }
    }

    private static bool TryVisitKnownNode(
        SyntaxNode node,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets,
        int nextDepth)
    {
        switch (node)
        {
            case GenericNameSyntax generic:
                AddName(generic, treeKeyPrefix, buckets);
                VisitTreeNode(generic.TypeArgumentList, treeKeyPrefix, buckets, nextDepth);
                return true;
            case MemberAccessExpressionSyntax memberAccess:
                VisitTreeNode(memberAccess.Expression, treeKeyPrefix, buckets, nextDepth);
                VisitTreeNode(memberAccess.Name, treeKeyPrefix, buckets, nextDepth);
                return true;
            case BinaryExpressionSyntax binary:
                VisitTreeNode(binary.Left, treeKeyPrefix, buckets, nextDepth);
                VisitTreeNode(binary.Right, treeKeyPrefix, buckets, nextDepth);
                return true;
            case AssignmentExpressionSyntax assignment:
                VisitTreeNode(assignment.Left, treeKeyPrefix, buckets, nextDepth);
                VisitTreeNode(assignment.Right, treeKeyPrefix, buckets, nextDepth);
                return true;
            case ParenthesizedExpressionSyntax parenthesized:
                VisitTreeNode(parenthesized.Expression, treeKeyPrefix, buckets, nextDepth);
                return true;
            case PrefixUnaryExpressionSyntax prefixUnary:
                VisitTreeNode(prefixUnary.Operand, treeKeyPrefix, buckets, nextDepth);
                return true;
            case PostfixUnaryExpressionSyntax postfixUnary:
                VisitTreeNode(postfixUnary.Operand, treeKeyPrefix, buckets, nextDepth);
                return true;
            case CastExpressionSyntax cast:
                VisitTreeNode(cast.Type, treeKeyPrefix, buckets, nextDepth);
                VisitTreeNode(cast.Expression, treeKeyPrefix, buckets, nextDepth);
                return true;
            case ArgumentSyntax argument:
                if (argument.NameColon is { } nameColon)
                    VisitTreeNode(nameColon, treeKeyPrefix, buckets, nextDepth);
                VisitTreeNode(argument.Expression, treeKeyPrefix, buckets, nextDepth);
                return true;
            default:
                return false;
        }
    }

    private static void CollectTreeNamesIterative(
        SyntaxNode startNode,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets)
    {
        var stack = new Stack<SyntaxNode>(32);
        stack.Push(startNode);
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
                stack.Push(generic.TypeArgumentList);
                continue;
            }
            if (node is LiteralExpressionSyntax or PredefinedTypeSyntax or ThisExpressionSyntax or BaseExpressionSyntax)
                continue;
            PushChildren(node, stack);
        }
    }

    private static void AddName(
        SimpleNameSyntax name,
        long treeKeyPrefix,
        Dictionary<string, NameBucket> buckets)
    {
        var key = treeKeyPrefix | (uint)name.SpanStart;
        ref var bucket = ref CollectionsMarshal.GetValueRefOrAddDefault(buckets, name.Identifier.ValueText, out var exists);
        if (!exists)
        {
            bucket.SingleKey = key;
            bucket.SingleNode = name;
            return;
        }
        bucket.Add(key, name);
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
        foreach (var child in scope.ChildNodesAndTokens())
        {
            if (child.AsNode() is { } childNode)
                VisitFallbackNode(childNode, name, results, depth: 0);
        }
        return [.. results];
    }

    private static void VisitFallbackNode(
        SyntaxNode node,
        string name,
        List<SimpleNameSyntax> results,
        int depth)
    {
        if (node is IdentifierNameSyntax identifier)
        {
            if (string.Equals(identifier.Identifier.ValueText, name, StringComparison.Ordinal))
                results.Add(identifier);
            return;
        }
        if (node is LiteralExpressionSyntax or PredefinedTypeSyntax or ThisExpressionSyntax or BaseExpressionSyntax)
            return;
        if (depth >= MaxRecursionDepth)
        {
            CollectFallbackNamesIterative(node, name, results);
            return;
        }
        if (node is GenericNameSyntax generic)
        {
            if (string.Equals(generic.Identifier.ValueText, name, StringComparison.Ordinal))
                results.Add(generic);
            VisitFallbackNode(generic.TypeArgumentList, name, results, depth + 1);
            return;
        }
        foreach (var child in node.ChildNodesAndTokens())
        {
            if (child.AsNode() is { } childNode)
                VisitFallbackNode(childNode, name, results, depth + 1);
        }
    }

    private static void CollectFallbackNamesIterative(
        SyntaxNode startNode,
        string name,
        List<SimpleNameSyntax> results)
    {
        var stack = new Stack<SyntaxNode>(32);
        stack.Push(startNode);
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
                stack.Push(generic.TypeArgumentList);
                continue;
            }
            if (node is LiteralExpressionSyntax or PredefinedTypeSyntax or ThisExpressionSyntax or BaseExpressionSyntax)
                continue;
            PushChildren(node, stack);
        }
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

    private struct NameBucket
    {
        public long SingleKey;
        public SimpleNameSyntax SingleNode;
        public List<long>? Keys;
        public List<SimpleNameSyntax>? Nodes;

        public void Add(long key, SimpleNameSyntax node)
        {
            if (Nodes is not null)
            {
                Keys!.Add(key);
                Nodes.Add(node);
                return;
            }
            Keys = new List<long>(4) { SingleKey, key };
            Nodes = new List<SimpleNameSyntax>(4) { SingleNode, node };
        }
    }
}
