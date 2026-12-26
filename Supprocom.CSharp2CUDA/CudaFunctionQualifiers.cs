using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

internal static class CudaFunctionQualifiers
{
    internal const string ClusterDimsAttributeName = "Supprocom.CSharp2CUDA.Functions.ClusterDimsAttribute";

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
}
