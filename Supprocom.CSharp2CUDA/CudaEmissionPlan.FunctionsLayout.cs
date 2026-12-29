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

    private Dictionary<INamedTypeSymbol, int>? functionsStructAlignments;
    private HashSet<ISymbol>? noUniqueAddressFields;
    private ConcurrentDictionary<IMethodSymbol, ImmutableArray<int>>? templateParameterOrdinals;

    public bool TryGetFunctionsStructAlign(CudaStructPlan structure, out int bytes)
    {
        if (functionsStructAlignments is null)
        {
            bytes = 0;
            return false;
        }
        return functionsStructAlignments.TryGetValue(structure.Symbol, out bytes);
    }

    public bool HasNoUniqueAddress(ISymbol symbol) =>
        noUniqueAddressFields is not null && noUniqueAddressFields.Contains(symbol);

    public bool HasFunctionsLayoutAttribute(CudaStructPlan structure)
    {
        if ((functionsStructAlignments is not null && functionsStructAlignments.ContainsKey(structure.Symbol)) ||
            ((structure.Syntax.AttributeLists.Count != 0 || HasPartialModifier(structure.Syntax.Modifiers)) &&
             CudaFunctionsMetadata.TryGetFunctionsAttribute(structure.Symbol, "CudaAlignAttribute") is not null))
        {
            return true;
        }
        if (noUniqueAddressFields is null)
            return false;
        foreach (ref readonly var field in CollectionsMarshal.AsSpan(structure.Fields))
        {
            if (noUniqueAddressFields.Contains(field.Symbol))
                return true;
        }
        return false;
    }

    public ImmutableArray<int> GetTemplateParameterOrdinals(CudaFunctionPlan function) =>
        Volatile.Read(ref templateParameterOrdinals) is { } map &&
        map.TryGetValue(function.Symbol, out var ordinals)
            ? ordinals
            : [];

    public bool IsTemplateArgumentParameter(CudaFunctionPlan function, IParameterSymbol parameter) =>
        Volatile.Read(ref templateParameterOrdinals) is { } map &&
        map.TryGetValue(function.Symbol, out var ordinals) &&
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
        var fields = noUniqueAddressFields ??= new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        fields.Add(symbol);
        fields.Add(definitionField);
    }

    private void ValidateFunctionsStructAlign(CudaStructPlan structure)
    {
        if (structure.Syntax.AttributeLists.Count == 0 && !HasPartialModifier(structure.Syntax.Modifiers))
            return;
        var attribute = CudaFunctionsMetadata.TryGetFunctionsAttribute(structure.Symbol, "CudaAlignAttribute");
        if (attribute is null)
            return;

        var location = structure.Syntax.Identifier.GetLocation();
        if (attribute.ConstructorArguments is [{ Kind: TypedConstantKind.Primitive, Value: int bytes }])
        {
            if (bytes > 0 && (bytes & (bytes - 1)) == 0)
            {
                (functionsStructAlignments ??= new Dictionary<INamedTypeSymbol, int>(SymbolEqualityComparer.Default))[structure.Symbol] = bytes;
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

        var map = Volatile.Read(ref templateParameterOrdinals) ?? EnsureTemplateParameterOrdinals();
        var existing = map.TryGetValue(function.Symbol, out var current) ? current : [];
        map[function.Symbol] = existing.Add(parameter.Ordinal);
    }

    private ConcurrentDictionary<IMethodSymbol, ImmutableArray<int>> EnsureTemplateParameterOrdinals()
    {
        var created = new ConcurrentDictionary<IMethodSymbol, ImmutableArray<int>>(SymbolEqualityComparer.Default);
        return Interlocked.CompareExchange(ref templateParameterOrdinals, created, null) ?? created;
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
                (structure.Layout is null &&
                 CudaLayoutEngine.GetLayoutKind(symbols.GetStructLayoutAttribute(named)) == LayoutKind.Explicit))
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
