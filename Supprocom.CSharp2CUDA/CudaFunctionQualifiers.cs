using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaFunctionQualifiers
{
    internal const string ClusterDimsAttributeName = "Supprocom.CSharp2CUDA.Functions.ClusterDimsAttribute";
    internal const string CutileHintAttributeName = "Supprocom.CSharp2CUDA.Functions.CutileHintAttribute";

    private static readonly ConditionalWeakTable<ISymbol, SymbolAttributeCache> AttributeCaches = new();

    public static AttributeData? TryGetAttributeByFullName(ISymbol? symbol, string metadataName)
    {
        if (symbol is null)
            return null;
        var attributes = symbol.GetAttributes();
        if (attributes.IsDefaultOrEmpty)
            return null;
        var cache = AttributeCaches.GetValue(symbol, static _ => new SymbolAttributeCache()).FirstByFullName;
        if (cache.TryGetValue(metadataName, out var cached))
            return cached;
        var resolved = FindFirstAttributeByFullName(attributes, metadataName);
        cache.TryAdd(metadataName, resolved);
        return resolved;
    }

    public static ImmutableArray<AttributeData> GetAttributesByFullName(ISymbol? symbol, string metadataName)
    {
        if (symbol is null)
            return [];
        var attributes = symbol.GetAttributes();
        if (attributes.IsDefaultOrEmpty)
            return [];
        var cache = AttributeCaches.GetValue(symbol, static _ => new SymbolAttributeCache()).AllByFullName;
        if (cache.TryGetValue(metadataName, out var cached))
            return cached;
        var resolved = FindAllAttributesByFullName(attributes, metadataName);
        cache.TryAdd(metadataName, resolved);
        return resolved;
    }

    internal static bool MatchesFullName(ITypeSymbol? type, string metadataName)
    {
        if (type is not INamedTypeSymbol named)
            return false;
        if (named.Arity != 0)
        {
            return metadataName.Contains('<', StringComparison.Ordinal) &&
                string.Equals(named.ToDisplayString(), metadataName, StringComparison.Ordinal);
        }
        var remaining = metadataName.AsSpan();
        var name = named.MetadataName;
        if (!remaining.EndsWith(name.AsSpan(), StringComparison.Ordinal))
            return false;
        remaining = remaining[..^name.Length];
        var containingType = named.ContainingType;
        while (containingType is not null)
        {
            if (containingType.Arity != 0)
            {
                return metadataName.Contains('<', StringComparison.Ordinal) &&
                    string.Equals(named.ToDisplayString(), metadataName, StringComparison.Ordinal);
            }
            if (!ConsumePrecedingSegment(ref remaining, containingType.MetadataName))
                return false;
            containingType = containingType.ContainingType;
        }
        var ns = named.ContainingNamespace;
        if (ns is null || ns.IsGlobalNamespace)
            return remaining.IsEmpty;
        if (remaining.IsEmpty || remaining[^1] != '.')
            return false;
        return MatchesNamespace(ns, remaining[..^1]);
    }

    internal static bool MatchesNamespace(INamespaceSymbol? ns, ReadOnlySpan<char> expectedNamespace)
    {
        var remaining = expectedNamespace;
        var current = ns;
        while (current is not null && !current.IsGlobalNamespace)
        {
            var name = current.Name;
            if (!remaining.EndsWith(name.AsSpan(), StringComparison.Ordinal))
                return false;
            remaining = remaining[..^name.Length];
            current = current.ContainingNamespace;
            if (current is not null && !current.IsGlobalNamespace)
            {
                if (remaining.IsEmpty || remaining[^1] != '.')
                    return false;
                remaining = remaining[..^1];
            }
        }
        return remaining.IsEmpty;
    }

    private static AttributeData? FindFirstAttributeByFullName(
        ImmutableArray<AttributeData> attributes,
        string metadataName)
    {
        foreach (var attribute in attributes)
        {
            if (MatchesFullName(attribute.AttributeClass, metadataName))
                return attribute;
        }
        return null;
    }

    private static ImmutableArray<AttributeData> FindAllAttributesByFullName(
        ImmutableArray<AttributeData> attributes,
        string metadataName)
    {
        ImmutableArray<AttributeData>.Builder? builder = null;
        foreach (var attribute in attributes)
        {
            if (MatchesFullName(attribute.AttributeClass, metadataName))
            {
                builder ??= ImmutableArray.CreateBuilder<AttributeData>();
                builder.Add(attribute);
            }
        }
        return builder is null ? [] : builder.ToImmutable();
    }

    private static bool ConsumePrecedingSegment(ref ReadOnlySpan<char> remaining, string segment)
    {
        if (remaining.IsEmpty || remaining[^1] != '.')
            return false;
        remaining = remaining[..^1];
        if (!remaining.EndsWith(segment.AsSpan(), StringComparison.Ordinal))
            return false;
        remaining = remaining[..^segment.Length];
        return true;
    }

    private sealed class SymbolAttributeCache
    {
        private ConcurrentDictionary<string, AttributeData?>? firstByFullName;
        private ConcurrentDictionary<string, ImmutableArray<AttributeData>>? allByFullName;

        public ConcurrentDictionary<string, AttributeData?> FirstByFullName =>
            GetOrCreate(ref firstByFullName);

        public ConcurrentDictionary<string, ImmutableArray<AttributeData>> AllByFullName =>
            GetOrCreate(ref allByFullName);

        private static ConcurrentDictionary<string, TValue> GetOrCreate<TValue>(
            ref ConcurrentDictionary<string, TValue>? field)
        {
            var current = Volatile.Read(ref field);
            if (current is not null)
                return current;
            var created = new ConcurrentDictionary<string, TValue>(StringComparer.Ordinal);
            return Interlocked.CompareExchange(ref field, created, null) ?? created;
        }
    }
}
