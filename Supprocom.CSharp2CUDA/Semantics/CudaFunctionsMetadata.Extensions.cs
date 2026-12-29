using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal static partial class CudaFunctionsMetadata
{
    private static class ComplexHeaderFunctionsTable
    {
        public static readonly HashSet<string> Names = new(24, StringComparer.Ordinal)
        {
            "cuCrealf", "cuCimagf", "cuConjf",
            "make_cuFloatComplex", "make_cuComplex", "make_cuDoubleComplex",
            "cuCreal", "cuCimag", "cuConj",
            "cuCadd", "cuCsub", "cuCmul", "cuCdiv", "cuCfma", "cuCabs",
            "cuCaddf", "cuCsubf", "cuCmulf", "cuCdivf", "cuCfmaf", "cuCabsf",
            "cuComplexDoubleToFloat", "cuComplexFloatToDouble"
        };
    }

    private static class StdComplexHeaderFunctionsTable
    {
        public static readonly HashSet<string> Names = new(32, StringComparer.Ordinal)
        {
            "cuda::std::real", "cuda::std::imag", "cuda::std::abs", "cuda::std::arg",
            "cuda::std::norm", "cuda::std::conj", "cuda::std::proj", "cuda::std::polar",
            "cuda::std::exp", "cuda::std::log", "cuda::std::log10", "cuda::std::pow",
            "cuda::std::sqrt", "cuda::std::sin", "cuda::std::cos", "cuda::std::tan",
            "cuda::std::asin", "cuda::std::acos", "cuda::std::atan",
            "cuda::std::sinh", "cuda::std::cosh", "cuda::std::tanh",
            "cuda::std::asinh", "cuda::std::acosh", "cuda::std::atanh"
        };
    }

    // Identifiers joined by "::" or ".", optionally starting with "::".
    public static bool IsValidCudaName(string name) =>
        ClassifyCudaName(name, out _);

    private static bool ClassifyCudaName(string name, out bool isPlainIdentifier)
    {
        isPlainIdentifier = false;
        if (name.Length == 0)
            return false;
        var index = 0;
        var hasSeparator = false;
        if (name.Length >= 2 && name[0] == ':' && name[1] == ':')
        {
            index = 2;
            hasSeparator = true;
            if (index >= name.Length)
                return false;
        }
        while (index < name.Length)
        {
            if (!IsIdentifierStart(name[index]))
                return false;
            index++;
            while (index < name.Length && IsIdentifierPart(name[index]))
                index++;
            if (index == name.Length)
            {
                isPlainIdentifier = !hasSeparator;
                return true;
            }
            if (name[index] == '.')
            {
                index++;
                hasSeparator = true;
            }
            else if (index + 1 < name.Length && name[index] == ':' && name[index + 1] == ':')
            {
                index += 2;
                hasSeparator = true;
            }
            else
            {
                return false;
            }
            if (index >= name.Length)
                return false;
        }
        return false;
    }

    internal static bool IsFunctionsNamespace(INamespaceSymbol? ns) =>
        IsFunctionsNamespaceSymbol(ns);

    internal static bool MatchesNamespace(INamespaceSymbol? ns, string first) =>
        ns is { IsGlobalNamespace: false, ContainingNamespace.IsGlobalNamespace: true } &&
        string.Equals(ns.Name, first, StringComparison.Ordinal);

    internal static bool MatchesNamespace(INamespaceSymbol? ns, string first, string second, string third) =>
        ns is { IsGlobalNamespace: false } &&
        string.Equals(ns.Name, third, StringComparison.Ordinal) &&
        ns.ContainingNamespace is { IsGlobalNamespace: false } middle &&
        string.Equals(middle.Name, second, StringComparison.Ordinal) &&
        middle.ContainingNamespace is { IsGlobalNamespace: false, ContainingNamespace.IsGlobalNamespace: true } root &&
        string.Equals(root.Name, first, StringComparison.Ordinal);

    internal static bool MatchesFunctionsType(INamedTypeSymbol? type, string typeName) =>
        type is { ContainingType: null, Arity: 0 } &&
        string.Equals(type.Name, typeName, StringComparison.Ordinal) &&
        IsFunctionsNamespaceSymbol(type.ContainingNamespace);

    internal static AttributeData? TryGetFunctionsAttribute(ISymbol? symbol, string attributeTypeName)
    {
        if (symbol is null)
            return null;
        var attributes = symbol.GetAttributes();
        if (attributes.IsEmpty)
            return null;
        foreach (var attribute in attributes)
        {
            if (MatchesFunctionsType(attribute.AttributeClass, attributeTypeName))
                return attribute;
        }
        return null;
    }

    internal static ImmutableArray<AttributeData> GetFunctionsAttributes(ISymbol? symbol, string attributeTypeName)
    {
        if (symbol is null)
            return [];
        var attributes = symbol.GetAttributes();
        if (attributes.IsEmpty)
            return [];
        ImmutableArray<AttributeData>.Builder? builder = null;
        foreach (var attribute in attributes)
        {
            if (MatchesFunctionsType(attribute.AttributeClass, attributeTypeName))
                (builder ??= ImmutableArray.CreateBuilder<AttributeData>()).Add(attribute);
        }
        return builder?.ToImmutable() ?? [];
    }

    public static bool IsNumericMarker(string name)
    {
        if (name.Length == 0)
            return false;
        var span = name.AsSpan();
        while (true)
        {
            var comma = span.IndexOf(',');
            var segment = (comma >= 0 ? span[..comma] : span).Trim();
            if (segment.IsEmpty)
                return false;
            foreach (ref readonly var ch in segment)
            {
                if (ch is < '0' or > '9')
                    return false;
            }
            if (comma < 0)
                return true;
            span = span[(comma + 1)..];
        }
    }

    public static bool IsFloat128Type(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        string.Equals(name, "__float128", StringComparison.Ordinal);

    public static bool IsBarrierType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        string.Equals(name, "cuda::barrier", StringComparison.Ordinal);

    public static bool IsPipelineSharedStateType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        (string.Equals(named.Name, "CudaPipelineSharedState", StringComparison.Ordinal) ||
         (TryGetCudaNameCore(named, out var name) &&
          string.Equals(name, "cuda::pipeline_shared_state", StringComparison.Ordinal)));

    public static bool IsTilePtrType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        string.Equals(name, "*", StringComparison.Ordinal);

    public static bool IsComplexTypeName(string name) => name is
        "cuda::std::complex<float>" or
        "cuda::std::complex<double>" or
        "cuda::std::complex<__half>" or
        "cuda::std::complex<__nv_bfloat16>";

    public static bool IsStdComplexFunction(string cudaName) =>
        cudaName.StartsWith("cuda::std::", StringComparison.Ordinal) &&
        StdComplexHeaderFunctionsTable.Names.Contains(cudaName);

    public static bool IsSystemMemoryType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1, ContainingType: null } named &&
        named.Name is "Memory" or "ReadOnlyMemory" &&
        IsSystemNamespace(named.ContainingNamespace);

    public static bool IsTemplateConstructorType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct or TypeKind.Class } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        name is "cuda::aligned_size_t" or "cuda::binary_semaphore" or "cuda::counting_semaphore";

    public static bool HasTemplateArgumentParameters(IMethodSymbol? method) =>
        method is not null &&
        !method.Parameters.IsEmpty &&
        (GetMethodParameterFlags(method) & MethodParamFlagHasTemplateArg) != 0;

    public static bool HasCallerInfoParameters(IMethodSymbol? method) =>
        method is not null &&
        !method.Parameters.IsEmpty &&
        (GetMethodParameterFlags(method) & MethodParamFlagHasCallerInfo) != 0;

    private static byte GetMethodParameterFlags(IMethodSymbol method)
    {
        var definition = method.OriginalDefinition;
        if (!IsInFunctionsNamespace(definition.ContainingType) || !TryGetAssemblyCache(definition, out var cache))
            return ComputeMethodParameterFlags(definition);
        var cached = GetCachedSymbolInfo(cache, definition);
        var encoded = Volatile.Read(ref cached.MethodParameterFlagsEncoded);
        if (encoded == 0)
        {
            encoded = ComputeMethodParameterFlags(definition) + 1;
            Volatile.Write(ref cached.MethodParameterFlagsEncoded, encoded);
        }
        return (byte)(encoded - 1);
    }

    private static byte ComputeMethodParameterFlags(IMethodSymbol method)
    {
        byte result = 0;
        foreach (var parameter in method.Parameters)
        {
            result |= GetParameterFlags(parameter);
            if (result == (MethodParamFlagHasTemplateArg | MethodParamFlagHasCallerInfo))
                break;
        }
        return result;
    }

    private static bool IsAttributeClass(INamedTypeSymbol type)
    {
        for (var current = type.BaseType; current is not null; current = current.BaseType)
        {
            if (current is { ContainingType: null, Arity: 0 } &&
                string.Equals(current.Name, "Attribute", StringComparison.Ordinal) &&
                IsSystemNamespace(current.ContainingNamespace))
            {
                return true;
            }
        }
        return false;
    }

    public static bool IsFunctionsRefObjectType(ITypeSymbol? type)
    {
        if (type is not INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named ||
            !IsFunctionsNamespaceSymbol(named.ContainingNamespace))
        {
            return false;
        }
        if (string.Equals(named.Name, "CudaPipeline", StringComparison.Ordinal) ||
            string.Equals(named.Name, "CudaBarrier", StringComparison.Ordinal))
        {
            return true;
        }
        return TryGetCudaNameCore(named, out var name) && name is
            "nvcuda::wmma::fragment" or
            "cuda::tiles::tile" or
            "cuda::pipeline" or
            "cuda::barrier" or
            "cooperative_groups::block_tile_memory" or
            "block_tile_memory";
    }

    public static bool IsTileBraceType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        name is "cuda::tiles::extents" or "cuda::tiles::tensor_span" or "cuda::tiles::partition_view";

    public static bool IsTileResultTypeFactory(string cudaName) => cudaName is
        "cuda::tiles::zeros" or
        "cuda::tiles::ones" or
        "cuda::tiles::full" or
        "cuda::tiles::iota";

    public static bool IsTileCat(string cudaName) =>
        string.Equals(cudaName, "cuda::tiles::cat", StringComparison.Ordinal);

    public static bool IsFillFragmentValueParameter(string cudaName, IParameterSymbol parameter) =>
        string.Equals(cudaName, "nvcuda::wmma::fill_fragment", StringComparison.Ordinal) &&
        (parameter.Ordinal == 1 || string.Equals(parameter.Name, "v", StringComparison.Ordinal));

    public static bool IsCallerInfoParameter(IParameterSymbol parameter) =>
        (GetParameterFlags(parameter) & MethodParamFlagHasCallerInfo) != 0;

    public static bool IsTemplateArgumentParameter(IParameterSymbol parameter) =>
        (GetParameterFlags(parameter) & MethodParamFlagHasTemplateArg) != 0;

    private static byte GetParameterFlags(IParameterSymbol parameter)
    {
        var attributes = parameter.OriginalDefinition.GetAttributes();
        return attributes.IsEmpty
            ? (byte)0
            : ComputeParameterFlags(attributes);
    }

    private static byte ComputeParameterFlags(ImmutableArray<AttributeData> attributes)
    {
        byte flags = 0;
        foreach (var attribute in attributes)
        {
            if (attribute.AttributeClass is not { ContainingType: null, Arity: 0 } attributeClass)
                continue;
            if ((flags & MethodParamFlagHasTemplateArg) == 0 &&
                string.Equals(attributeClass.Name, "CudaTemplateArgumentAttribute", StringComparison.Ordinal) &&
                IsFunctionsNamespaceSymbol(attributeClass.ContainingNamespace))
            {
                flags |= MethodParamFlagHasTemplateArg;
            }
            else if ((flags & MethodParamFlagHasCallerInfo) == 0 &&
                attributeClass.Name is
                    "CallerFilePathAttribute" or
                    "CallerLineNumberAttribute" or
                    "CallerMemberNameAttribute" or
                    "CallerArgumentExpressionAttribute" &&
                IsCompilerServicesNamespace(attributeClass.ContainingNamespace))
            {
                flags |= MethodParamFlagHasCallerInfo;
            }
            if (flags == (MethodParamFlagHasTemplateArg | MethodParamFlagHasCallerInfo))
                return flags;
        }
        return flags;
    }

    public static bool IsComplexHeaderFunction(string cudaName) =>
        (cudaName.StartsWith("cuC", StringComparison.Ordinal) ||
         cudaName.StartsWith("make_cu", StringComparison.Ordinal)) &&
        ComplexHeaderFunctionsTable.Names.Contains(cudaName);

    public static bool IsAnyFunctionsLaunch(CudaCallKind kind) => kind is
        CudaCallKind.FunctionsLaunch or
        CudaCallKind.FunctionsClusterLaunch or
        CudaCallKind.FunctionsTileLaunch;

    public static bool IsGenericTypeArgMentioned(ITypeParameterSymbol typeParameter, IMethodSymbol method)
    {
        if (method.ReducedFrom is null &&
            typeParameter.Ordinal < 64 &&
            SymbolEqualityComparer.Default.Equals(typeParameter.DeclaringMethod, method))
        {
            var cached = GetCachedSymbolInfo(method);
            if (Volatile.Read(ref cached.GenericTypeArgMentionedState) == 0)
            {
                cached.GenericTypeArgMentionedMask = ComputeGenericTypeArgMentionedMask(method);
                Volatile.Write(ref cached.GenericTypeArgMentionedState, 1);
            }
            return (cached.GenericTypeArgMentionedMask & (1UL << typeParameter.Ordinal)) != 0;
        }
        return ComputeIsGenericTypeArgMentioned(typeParameter, method);
    }

    private static ulong ComputeGenericTypeArgMentionedMask(IMethodSymbol method)
    {
        ulong mask = 0;
        var count = Math.Min(method.TypeParameters.Length, 64);
        for (var index = 0; index < count; index++)
        {
            if (ComputeIsGenericTypeArgMentioned(method.TypeParameters[index], method))
                mask |= 1UL << index;
        }
        return mask;
    }

    private static bool ComputeIsGenericTypeArgMentioned(ITypeParameterSymbol typeParameter, IMethodSymbol method)
    {
        foreach (var parameter in method.Parameters)
        {
            if (GetParameterFlags(parameter) != 0)
                continue;
            if (MentionsTypeParameter(parameter.Type, typeParameter))
                return true;
        }
        return false;
    }

    private static bool MentionsTypeParameter(ITypeSymbol type, ITypeParameterSymbol target)
    {
        switch (type)
        {
            case ITypeParameterSymbol candidate:
                return SymbolEqualityComparer.Default.Equals(candidate, target);
            case IPointerTypeSymbol pointer:
                return MentionsTypeParameter(pointer.PointedAtType, target);
            case IArrayTypeSymbol array:
                return MentionsTypeParameter(array.ElementType, target);
            case INamedTypeSymbol named:
                foreach (var arg in named.TypeArguments)
                {
                    if (MentionsTypeParameter(arg, target))
                        return true;
                }
                return false;
            default:
                return false;
        }
    }

    public static bool TryParseOperatorConversionType(string cudaName, out string targetType)
    {
        const string prefix = "operator ";
        targetType = string.Empty;
        if (!cudaName.StartsWith(prefix, StringComparison.Ordinal))
            return false;
        var candidate = cudaName[prefix.Length..].Trim();
        if (candidate.Length == 0)
            return false;
        foreach (var ch in candidate)
        {
            if (!IsIdentifierPart(ch) && ch is not (' ' or ':'))
                return false;
        }
        targetType = candidate;
        return true;
    }

    public static bool IsFunctionsBuiltInOperatorType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        IsFunctionsBuiltInOperatorTypeCore(named);

    private static bool IsFunctionsBuiltInOperatorTypeCore(INamedTypeSymbol? type) =>
        type is { TypeKind: TypeKind.Struct } &&
        TryGetCudaNameCore(type, out var name) &&
        (name is "__nv_bfloat16" or "__half2" or "__nv_bfloat162" or "__float128" or "cuda::tiles::tile" ||
         IsComplexTypeName(name));

    public static bool IsFunctionsRawHalfConversion(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.Conversion } &&
        IsInFunctionsNamespace(method.ContainingType) &&
        IsFunctionsRawHalfConversionCore(method, method.ContainingType);

    private static bool IsFunctionsRawHalfConversionCore(IMethodSymbol method, INamedTypeSymbol? containingType) =>
        containingType is not null &&
        TryGetCudaNameCore(containingType, out var name) &&
        string.Equals(name, "__half_raw", StringComparison.Ordinal) &&
        (IsHalf(method.ReturnType) ||
         (method.Parameters.Length == 1 && IsHalf(method.Parameters[0].Type)));

    public static bool IsFunctionsBuiltInOperator(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.UserDefinedOperator } &&
        IsFunctionsBuiltInOperatorType(method.ContainingType);

    public static bool IsFunctionsBuiltInValueCtorType(ITypeSymbol? type, out string cudaTypeName)
    {
        cudaTypeName = string.Empty;
        if (type is not INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct, IsGenericType: false } named ||
            !IsFunctionsNamespaceSymbol(named.ContainingNamespace) ||
            !TryGetCudaNameCore(named, out var name))
        {
            return false;
        }
        if (name is "__nv_bfloat16" or "__half2" or "__nv_bfloat162" or "__nv_tf32" or "cuda::device::lane_mask" ||
            IsComplexTypeName(name) ||
            name.StartsWith("__nv_fp8", StringComparison.Ordinal) ||
            name.StartsWith("__nv_fp6", StringComparison.Ordinal) ||
            name.StartsWith("__nv_fp4", StringComparison.Ordinal))
        {
            cudaTypeName = name;
            return true;
        }
        return false;
    }

    public static bool IsConstevalMethod(IMethodSymbol? method)
    {
        if (method is null)
            return false;
        var attributes = NormalizeMethodSymbol(method).GetAttributes();
        if (attributes.IsEmpty)
            return false;
        foreach (var attribute in attributes)
        {
            if (MatchesFunctionsType(attribute.AttributeClass, "CudaConstevalAttribute"))
                return true;
        }
        return false;
    }

    public static void CollectHeadersForTypeName(string cudaName, CudaEmissionPlan plan)
    {
        if (cudaName.Length == 0)
            return;
        var first = cudaName[0];
        if (first == '_')
        {
            CollectUnderscoreTypeHeaders(cudaName, plan);
            return;
        }
        if (first == 'C')
        {
            if (IsCudaDriverHeaderName(cudaName))
                plan.RequireSystemHeader("<cuda.h>");
            return;
        }
        if (first == 'c')
        {
            if (IsComplexTypeName(cudaName))
                CollectComplexTypeHeaders(cudaName, plan);
            else if (IsCudaDriverHeaderName(cudaName))
                plan.RequireSystemHeader("<cuda.h>");
            else
                CollectNamespaceHeaders(cudaName, plan);
            return;
        }
        if (first == 'n')
            CollectNamespaceHeaders(cudaName, plan);
    }

    private static void CollectUnderscoreTypeHeaders(string cudaName, CudaEmissionPlan plan)
    {
        if (IsHalfHeaderTypeName(cudaName))
            plan.RequireHalfHeader();
        else if (IsBFloat16HeaderTypeName(cudaName))
            plan.RequireBFloat16Header();
        else if (string.Equals(cudaName, "__nv_saturation_t", StringComparison.Ordinal) ||
            cudaName.StartsWith("__nv_fp8", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp8.h>");
        else if (cudaName.StartsWith("__nv_fp6", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp6.h>");
        else if (cudaName.StartsWith("__nv_fp4", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda_fp4.h>");
        else if (cudaName is "__mbarrier_t" or "__mbarrier_token_t")
            plan.RequireSystemHeader("<cuda_awbarrier_primitives.h>");
    }

    private static void CollectComplexTypeHeaders(string cudaName, CudaEmissionPlan plan)
    {
        plan.RequireSystemHeader("<cuda/std/complex>");
        if (string.Equals(cudaName, "cuda::std::complex<__half>", StringComparison.Ordinal))
            plan.RequireHalfHeader();
        else if (string.Equals(cudaName, "cuda::std::complex<__nv_bfloat16>", StringComparison.Ordinal))
            plan.RequireBFloat16Header();
    }

    private static bool IsCudaDriverHeaderName(string cudaName) =>
        cudaName.Length >= 7 &&
        ((cudaName[0] == 'C' && cudaName[1] == 'U') ||
         (cudaName[0] == 'c' && cudaName[1] == 'u')) &&
        (cudaName is
            "CUtensorMap" or "CUtensorMapDataType" or "CUtensorMapFloatOOBfill" or
            "CUtensorMapInterleave" or "CUtensorMapL2promotion" or "CUtensorMapSwizzle" or
            "CUarrayMapInfo" or "CUarraySparseSubresourceType" or
            "CUmemHandleType" or "CUmemOperationType" or "CUresourcetype" or
            "cuTensorMapEncodeTiled" or "cuMemMapArrayAsync" ||
         cudaName.StartsWith("CU_TENSOR_MAP_", StringComparison.Ordinal) ||
         cudaName.StartsWith("CU_ARRAY_", StringComparison.Ordinal) ||
         cudaName.StartsWith("CU_MEM_", StringComparison.Ordinal) ||
         cudaName.StartsWith("CU_RESOURCE_", StringComparison.Ordinal));

    public static void CollectHeadersForCallName(string cudaName, IMethodSymbol method, CudaEmissionPlan plan)
    {
        CollectPrecisionAndLibraryHeaders(cudaName, method, plan);
        CollectNamespaceHeaders(cudaName, plan);
    }

    private static void CollectPrecisionAndLibraryHeaders(string cudaName, IMethodSymbol method, CudaEmissionPlan plan)
    {
        if (cudaName.Length > 0)
        {
            var first = cudaName[0];
            if (first == 'p' && string.Equals(cudaName, "printf", StringComparison.Ordinal))
                plan.RequireSystemHeader("<stdio.h>");
            else if (first == 'a' && string.Equals(cudaName, "assert", StringComparison.Ordinal))
                plan.RequireSystemHeader("<assert.h>");
            CollectPrecisionSubstringHeaders(cudaName, plan);
            if (first == '_' && cudaName.Length >= 11 && cudaName[1] == '_')
            {
                if (cudaName.StartsWith("__pipeline_", StringComparison.Ordinal))
                    plan.RequireSystemHeader("<cuda_pipeline.h>");
                else if (cudaName.StartsWith("__mbarrier_", StringComparison.Ordinal))
                    plan.RequireSystemHeader("<cuda_awbarrier_primitives.h>");
            }
            if (IsComplexHeaderFunction(cudaName))
                plan.RequireSystemHeader("<cuComplex.h>");
            if (IsCudaDriverHeaderName(cudaName))
                plan.RequireSystemHeader("<cuda.h>");
        }
        if ((cudaName.Length >= 11 && cudaName[0] == '_' && cudaName.StartsWith("__nv_fp128_", StringComparison.Ordinal)) ||
            IsFloat128Type(method.ReturnType) ||
            HasFloat128Parameter(method))
            plan.RequireSystemHeader("<crt/device_fp128_functions.h>");
        plan.RecordFunctionsTypeHeaders(method.ReturnType);
        foreach (var parameter in method.Parameters)
            plan.RecordFunctionsTypeHeaders(parameter.Type);
    }

    private static void CollectPrecisionSubstringHeaders(string cudaName, CudaEmissionPlan plan)
    {
        if (cudaName.Length < 3)
            return;
        var needsFp8 = false;
        if (cudaName.Contains("fp", StringComparison.Ordinal))
        {
            needsFp8 = cudaName.Contains("fp8", StringComparison.Ordinal);
            if (cudaName.Contains("fp6", StringComparison.Ordinal))
                plan.RequireSystemHeader("<cuda_fp6.h>");
            if (cudaName.Contains("fp4", StringComparison.Ordinal))
                plan.RequireSystemHeader("<cuda_fp4.h>");
        }
        if (cudaName.Length >= 4)
        {
            if (!needsFp8 &&
                (cudaName.Contains("e8m0", StringComparison.Ordinal) ||
                 cudaName.Contains("ue5m3", StringComparison.Ordinal)))
            {
                needsFp8 = true;
            }
            if (cudaName.Contains("bf", StringComparison.Ordinal) &&
                (cudaName.Contains("bf16", StringComparison.Ordinal) ||
                 cudaName.Contains("bfloat16", StringComparison.Ordinal)))
            {
                plan.RequireBFloat16Header();
            }
            if (cudaName.Contains("half", StringComparison.Ordinal))
                plan.RequireHalfHeader();
        }
        if (needsFp8)
            plan.RequireSystemHeader("<cuda_fp8.h>");
    }

    private static bool HasFloat128Parameter(IMethodSymbol method)
    {
        foreach (var parameter in method.Parameters)
        {
            if (IsFloat128Type(parameter.Type))
                return true;
        }
        return false;
    }

    private static void CollectNamespaceHeaders(string cudaName, CudaEmissionPlan plan)
    {
        if (cudaName.Length < 6 ||
            (cudaName[0] != 'c' && cudaName[0] != 'n') ||
            !cudaName.Contains(':', StringComparison.Ordinal))
        {
            return;
        }
        if (cudaName.StartsWith("cooperative_groups::", StringComparison.Ordinal))
            CollectCooperativeGroupsHeaders(cudaName, plan);
        if (IsBarrierHeaderName(cudaName))
            plan.RequireSystemHeader("<cuda/barrier>");
        if (cudaName.StartsWith("cuda::pipeline", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::make_pipeline", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/pipeline>");
        if (cudaName is "cuda::binary_semaphore" or "cuda::counting_semaphore")
            plan.RequireSystemHeader("<cuda/semaphore>");
        if (cudaName.StartsWith("cuda::ptx::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/ptx>");
        if (cudaName.StartsWith("cuda::device::warp_", StringComparison.Ordinal) ||
            string.Equals(cudaName, "cuda::device::lane_mask", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/warp>");
        if (string.Equals(cudaName, "cuda::atomic_thread_fence", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::thread_scope", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::std::memory_order", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/atomic>");
        CollectStdAndMemoryHeaders(cudaName, plan);
    }

    private static void CollectStdAndMemoryHeaders(string cudaName, CudaEmissionPlan plan)
    {
        if (cudaName.StartsWith("cuda::std::bit", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/std/bit>");
        else if (string.Equals(cudaName, "cuda::std::assume_aligned", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/std/memory>");
        else if (string.Equals(cudaName, "cuda::std::terminate", StringComparison.Ordinal))
            plan.RequireSystemHeader("<cuda/std/exception>");
        else if (IsStdComplexFunction(cudaName))
            plan.RequireSystemHeader("<cuda/std/complex>");
        if (cudaName.StartsWith("cuda::memory", StringComparison.Ordinal) ||
            cudaName.StartsWith("cuda::device::address_space", StringComparison.Ordinal) ||
            cudaName is "cuda::device::is_address_from" or "cuda::device::is_object_from")
            plan.RequireSystemHeader("<cuda/memory>");
        if (cudaName is "cuda::arch_traits" or "cuda::device::current_arch_traits")
            plan.RequireSystemHeader("<cuda/devices>");
        if (cudaName.StartsWith("cuda::tiles::", StringComparison.Ordinal))
            plan.RequireTileHeader();
        if (cudaName.StartsWith("nvcuda::wmma::", StringComparison.Ordinal))
            plan.RequireSystemHeader("<mma.h>");
    }

    private static bool IsBarrierHeaderName(string cudaName) =>
        cudaName.StartsWith("cuda::barrier", StringComparison.Ordinal) ||
        string.Equals(cudaName, "cuda::aligned_size_t", StringComparison.Ordinal) ||
        string.Equals(cudaName, "cuda::memcpy_async", StringComparison.Ordinal) ||
        cudaName.StartsWith("cuda::device::barrier_", StringComparison.Ordinal) ||
        cudaName.StartsWith("cuda::device::experimental::cp_async_bulk_tensor_", StringComparison.Ordinal) ||
        string.Equals(cudaName, "cuda::device::experimental::fence_proxy_async_shared_cta", StringComparison.Ordinal);

    private static void CollectCooperativeGroupsHeaders(string cudaName, CudaEmissionPlan plan)
    {
        plan.RequireSystemHeader("<cooperative_groups.h>");
        if (cudaName is
            "cooperative_groups::reduce" or
            "cooperative_groups::reduce_store_async" or
            "cooperative_groups::reduce_update_async" or
            "cooperative_groups::plus" or
            "cooperative_groups::less" or
            "cooperative_groups::greater" or
            "cooperative_groups::bit_and" or
            "cooperative_groups::bit_or" or
            "cooperative_groups::bit_xor")
        {
            plan.RequireSystemHeader("<cooperative_groups/reduce.h>");
        }
        else if (cudaName is
            "cooperative_groups::inclusive_scan" or
            "cooperative_groups::exclusive_scan" or
            "cooperative_groups::inclusive_scan_update" or
            "cooperative_groups::exclusive_scan_update")
        {
            plan.RequireSystemHeader("<cooperative_groups/scan.h>");
        }
        else if (cudaName is
            "cooperative_groups::memcpy_async" or
            "cooperative_groups::wait" or
            "cooperative_groups::wait_prior")
        {
            plan.RequireSystemHeader("<cooperative_groups/memcpy_async.h>");
        }
    }

    public static bool TryGetEnumValueCudaName(ITypeSymbol? enumType, object? constantValue, out string cudaName)
    {
        if (enumType is not INamedTypeSymbol { TypeKind: TypeKind.Enum } named ||
            constantValue is null ||
            !IsFunctionsNamespaceSymbol(named.ContainingNamespace))
        {
            cudaName = string.Empty;
            return false;
        }
        var definition = named.OriginalDefinition;
        var cached = GetCachedSymbolInfo(definition);
        var map = Volatile.Read(ref cached.EnumValueMap);
        if (map is null)
        {
            map = BuildEnumValueMap(definition);
            Volatile.Write(ref cached.EnumValueMap, map);
        }
        if (map.TryGetValue(constantValue, out var found))
        {
            cudaName = found;
            return true;
        }
        cudaName = string.Empty;
        return false;
    }

    private static Dictionary<object, string> BuildEnumValueMap(INamedTypeSymbol enumType)
    {
        Dictionary<object, string>? map = null;
        foreach (var member in enumType.GetMembers())
        {
            if (member is IFieldSymbol { IsConst: true, HasConstantValue: true, ConstantValue: { } value } field &&
                TryGetValidCudaNameCore(field, out var name))
            {
                map ??= [];
                _ = map.TryAdd(value, name);
            }
        }
        return map ?? EnumValueMapDefaults.Empty;
    }

    public static bool IsMarkerCallReceiver(IMethodSymbol method) =>
        method.MethodKind != MethodKind.Constructor &&
        !method.IsStatic &&
        IsInFunctionsNamespace(method.ContainingType) &&
        TryGetValidCudaNameCore(method, out _);

    public static bool IsFunctionsNonAtomicInstanceMethod(IMethodSymbol method) =>
        method.MethodKind == MethodKind.Ordinary &&
        !method.IsStatic &&
        IsInFunctionsNamespace(method.ContainingType) &&
        !IsAtomicRefTypeCore(method.ContainingType) &&
        TryGetValidCudaNameCore(method, out _);

    public static bool IsFunctionsLaunchKernelArgument(IDelegateCreationOperation creation) =>
        creation.Parent is IArgumentOperation argument &&
        argument.Parent is IInvocationOperation invocation &&
        TryGetMethodCallPlan(invocation.TargetMethod, out var plan) &&
        IsAnyFunctionsLaunch(plan.Kind) &&
        argument.Parameter?.Ordinal == FindLaunchKernelParameterOrdinal(invocation.TargetMethod);

    public static bool IsFunctionsDelegateArgument(IDelegateCreationOperation creation) =>
        creation.Parent is IArgumentOperation argument &&
        argument.Parent is IInvocationOperation invocation &&
        TryGetMethodCallPlan(invocation.TargetMethod, out var plan) &&
        plan.Kind == CudaCallKind.FunctionsCall;
}
