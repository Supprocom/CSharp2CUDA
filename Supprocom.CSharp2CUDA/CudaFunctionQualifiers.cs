using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaFunctionQualifiers
{
    internal const string ClusterDimsAttributeName = "Supprocom.CSharp2CUDA.Functions.ClusterDimsAttribute";
    internal const string CutileHintAttributeName = "Supprocom.CSharp2CUDA.Functions.CutileHintAttribute";

    public static AttributeData? TryGetAttributeByFullName(ISymbol? symbol, string metadataName)
    {
        if (symbol is null)
            return null;
        foreach (var attribute in symbol.GetAttributes())
        {
            if (string.Equals(attribute.AttributeClass?.ToDisplayString(), metadataName, StringComparison.Ordinal))
                return attribute;
        }
        return null;
    }

    public static ImmutableArray<AttributeData> GetAttributesByFullName(ISymbol? symbol, string metadataName)
    {
        if (symbol is null)
            return [];
        var builder = ImmutableArray.CreateBuilder<AttributeData>();
        foreach (var attribute in symbol.GetAttributes())
        {
            if (string.Equals(attribute.AttributeClass?.ToDisplayString(), metadataName, StringComparison.Ordinal))
                builder.Add(attribute);
        }
        return builder.ToImmutable();
    }
}
