using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed partial class CudaEmissionPlan
{
    internal const string FunctionsAlignAttributeName =
        "Supprocom.CSharp2CUDA.Functions.CudaAlignAttribute";
    internal const string FunctionsNoUniqueAddressAttributeName =
        "Supprocom.CSharp2CUDA.Functions.CudaNoUniqueAddressAttribute";
    internal const string FunctionsTemplateArgumentAttributeName =
        "Supprocom.CSharp2CUDA.Functions.CudaTemplateArgumentAttribute";

    private readonly Dictionary<INamedTypeSymbol, int> functionsStructAlignments =
        new(SymbolEqualityComparer.Default);
    private readonly HashSet<ISymbol> noUniqueAddressFields =
        new(SymbolEqualityComparer.Default);
    private readonly ConcurrentDictionary<IMethodSymbol, ImmutableArray<int>> templateParameterOrdinals =
        new(SymbolEqualityComparer.Default);
    private volatile bool hasTemplateParameterOrdinals;

    public bool TryGetFunctionsStructAlign(CudaStructPlan structure, out int bytes)
    {
        if (functionsStructAlignments.Count == 0)
        {
            bytes = 0;
            return false;
        }
        return functionsStructAlignments.TryGetValue(structure.Symbol, out bytes);
    }

    public bool HasNoUniqueAddress(ISymbol symbol) =>
        noUniqueAddressFields.Count != 0 && noUniqueAddressFields.Contains(symbol);

    public bool HasFunctionsLayoutAttribute(CudaStructPlan structure)
    {
        if (CudaFunctionsMetadata.TryGetFunctionsAttribute(structure.Symbol, "CudaAlignAttribute") is not null)
            return true;
        if (noUniqueAddressFields.Count == 0)
            return false;
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
        {
            if (noUniqueAddressFields.Contains(field.Symbol))
                return true;
        }
        return false;
    }

    public ImmutableArray<int> GetTemplateParameterOrdinals(CudaFunctionPlan function) =>
        hasTemplateParameterOrdinals &&
        templateParameterOrdinals.TryGetValue(function.Symbol, out var ordinals)
            ? ordinals
            : [];

    public bool IsTemplateArgumentParameter(CudaFunctionPlan function, IParameterSymbol parameter) =>
        hasTemplateParameterOrdinals &&
        templateParameterOrdinals.TryGetValue(function.Symbol, out var ordinals) &&
        ordinals.Contains(parameter.Ordinal);

    public IParameterSymbol? GetNonTemplateParameter(CudaFunctionPlan function, int nonTemplateIndex)
    {
        if (nonTemplateIndex < 0)
            return null;
        var parameters = function.Symbol.Parameters;
        var ordinals = GetTemplateParameterOrdinals(function);
        if (ordinals.IsEmpty)
            return nonTemplateIndex < parameters.Length ? parameters[nonTemplateIndex] : null;
        var seen = 0;
        foreach (var parameter in parameters)
        {
            if (ordinals.Contains(parameter.Ordinal))
                continue;
            if (seen == nonTemplateIndex)
                return parameter;
            seen++;
        }
        return null;
    }

    private void RegisterNoUniqueAddressField(IFieldSymbol symbol, IFieldSymbol definitionField)
    {
        noUniqueAddressFields.Add(symbol);
        noUniqueAddressFields.Add(definitionField);
    }

    private void ValidateFunctionsStructAlign(CudaStructPlan structure)
    {
        var attribute = CudaFunctionsMetadata.TryGetFunctionsAttribute(structure.Symbol, "CudaAlignAttribute");
        if (attribute is null)
            return;

        var location = structure.Syntax.Identifier.GetLocation();
        if (attribute.ConstructorArguments is [{ Kind: TypedConstantKind.Primitive, Value: int bytes }])
        {
            if (bytes > 0 && (bytes & (bytes - 1)) == 0)
            {
                functionsStructAlignments[structure.Symbol] = bytes;
                return;
            }
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                $"CudaAlign({bytes.ToString(CultureInfo.InvariantCulture)})"));
            return;
        }

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.InvalidTemplateArgument,
            location,
            "CudaAlign"));
    }

    private void ValidateTemplateArgumentParameter(
        CudaFunctionPlan function,
        IParameterSymbol parameter,
        ParameterSyntax syntax)
    {
        var location = syntax.GetLocation();
        if (function.Kind != CudaFunctionKind.Device ||
            function.IsExternal ||
            function.HasAsmAttribute ||
            function.IsConstructor ||
            function.IsClosureFunction ||
            parameter.RefKind != RefKind.None ||
            !IsSupportedTemplateParameterType(parameter.Type))
        {
            AddDiagnostic(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                location,
                $"CudaTemplateArgument {parameter.Name}"));
            return;
        }

        var existing = GetTemplateParameterOrdinals(function);
        templateParameterOrdinals[function.Symbol] = existing.Add(parameter.Ordinal);
        hasTemplateParameterOrdinals = true;
    }

    private bool IsSupportedTemplateParameterType(ITypeSymbol type, HashSet<INamedTypeSymbol>? visited = null)
    {
        if (type.TypeKind == TypeKind.Enum)
            return true;
        if (type.SpecialType is
            SpecialType.System_Boolean or
            SpecialType.System_SByte or
            SpecialType.System_Byte or
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Char or
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Single or
            SpecialType.System_Double)
        {
            return true;
        }
        if (type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
            !IsArrayViewType(named) &&
            !CudaFunctionsMetadata.IsFunctionsNamedType(named) &&
            named.IsUnmanagedType &&
            TryGetStruct(named, out var structure))
        {
            if (IsUnionStruct(structure) ||
                structure.Layout is { IsExplicit: true } ||
                CudaLayoutEngine.GetLayoutKind(symbols.GetStructLayoutAttribute(named)) == LayoutKind.Explicit)
            {
                return false;
            }
            visited ??= new HashSet<INamedTypeSymbol>(SymbolEqualityComparer.Default);
            if (!visited.Add(named))
                return false;
            foreach (var member in structure.StorageMembers)
            {
                if (member.InlineArrayLength != 0 || !IsSupportedTemplateParameterType(member.ElementType, visited))
                    return false;
            }
            return true;
        }
        return false;
    }
}
