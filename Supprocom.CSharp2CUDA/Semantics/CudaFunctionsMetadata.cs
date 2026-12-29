using System.Collections.Concurrent;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

/// <summary>
/// Recognizes Supprocom.CSharp2CUDA.Functions types, fields, properties, and methods purely from Roslyn metadata
/// (<c>[CudaName]</c> attributes and namespace), with no assembly dependency and no compiler-flag emission.
/// </summary>
internal static partial class CudaFunctionsMetadata
{
    internal const string Namespace = "Supprocom.CSharp2CUDA.Functions";
    internal const string CudaNameAttributeName = "Supprocom.CSharp2CUDA.Functions.CudaNameAttribute";
    internal const string CudaTemplateArgumentAttributeName = "Supprocom.CSharp2CUDA.Functions.CudaTemplateArgumentAttribute";
    internal const string CudaConstevalAttributeName = "Supprocom.CSharp2CUDA.Functions.CudaConstevalAttribute";
    internal const string CLongTypeName = "System.Runtime.InteropServices.CLong";
    internal const string CULongTypeName = "System.Runtime.InteropServices.CULong";
    internal const string HalfTypeName = "System.Half";

    private const byte MethodParamFlagHasTemplateArg = 1;
    private const byte MethodParamFlagHasCallerInfo = 2;

    private sealed class CachedSymbolInfo
    {
        public int CudaNameState; // 0 = unknown, 1 = absent, 2 = present
        public string CudaName = string.Empty;
        public bool HasValidCudaName;
        public bool HasPlainIdentifierCudaName;
        public int BuiltInTypeNameState; // 0 = unknown, 1 = absent, 2 = present
        public string BuiltInTypeName = string.Empty;
        public int FunctionsNamedTypeState; // 0 = unknown, 1 = false, 2 = true
        public int VectorFieldNameState; // 0 = unknown, 1 = absent, 2 = present
        public string VectorFieldName = string.Empty;
        public int MethodCallPlanState; // 0 = unknown, 1 = absent, 2 = present
        public CudaCallPlan? MethodCallPlan;
        public int RefusedFunctionsCallState; // 0 = unknown, 1 = false, 2 = true
        public int BuiltInConversionState; // 0 = unknown, 1 = false, 2 = true
        public int GenericTypeArgMentionedState; // 0 = unknown, 1 = computed
        public ulong GenericTypeArgMentionedMask;
        public Dictionary<object, string>? EnumValueMap;
    }

    private sealed class ParameterFlags(bool isCallerInfo, bool isTemplateArgument)
    {
        public bool IsCallerInfo { get; } = isCallerInfo;
        public bool IsTemplateArgument { get; } = isTemplateArgument;
    }

    private sealed class AssemblyFunctionsCache
    {
        public ConcurrentDictionary<ISymbol, CachedSymbolInfo> SymbolInfos { get; } =
            new(SymbolEqualityComparer.Default);
        public ConcurrentDictionary<IMethodSymbol, byte> MethodParameterFlags { get; } =
            new(SymbolEqualityComparer.Default);
    }

    private static readonly Dictionary<object, string> EmptyEnumValueMap = [];
    private static readonly ParameterFlags ParameterFlagsNone = new(false, false);
    private static readonly ParameterFlags ParameterFlagsCallerInfo = new(true, false);
    private static readonly ParameterFlags ParameterFlagsTemplateArg = new(false, true);
    private static readonly ParameterFlags ParameterFlagsBoth = new(true, true);

    private static readonly ConditionalWeakTable<IAssemblySymbol, AssemblyFunctionsCache> AssemblyCaches = new();

    private static readonly HashSet<string> HostOnlyRuntimeApis = new(StringComparer.Ordinal)
    {
        "cudaMallocPitch", "cudaMalloc3D", "cudaMallocArray", "cudaMalloc3DArray",
        "cudaMallocMipmappedArray", "cudaFreeArray", "cudaFreeMipmappedArray", "cudaGetMipmappedArrayLevel",
        "cudaCreateChannelDesc", "cudaCreateChannelDescHalf", "cudaCreateChannelDescHalf1",
        "cudaCreateChannelDescHalf2", "cudaCreateChannelDescHalf4", "cudaCreateChannelDescNV12",
        "cudaGetChannelDesc", "cudaArrayGetInfo", "cudaArrayGetPlane",
        "cudaArrayGetSparseProperties", "cudaMipmappedArrayGetSparseProperties",
        "cudaCreateTextureObject", "cudaDestroyTextureObject",
        "cudaGetTextureObjectResourceDesc", "cudaGetTextureObjectTextureDesc", "cudaGetTextureObjectResourceViewDesc",
        "cudaCreateSurfaceObject", "cudaDestroySurfaceObject", "cudaGetSurfaceObjectResourceDesc",
        "cudaMemcpy", "cudaMemcpy2D", "cudaMemcpy3D",
        "cudaMemcpy2DToArray", "cudaMemcpy2DToArrayAsync",
        "cudaMemcpy2DFromArray", "cudaMemcpy2DFromArrayAsync",
        "cudaMemcpy2DArrayToArray", "cudaMemcpyToArray", "cudaMemcpyFromArray",
        "cudaMemset", "cudaMemset2D", "cudaMemset3D",
        "cudaDeviceSetLimit", "cudaDeviceSetCacheConfig",
        "cudaDeviceSynchronize", "cudaStreamSynchronize", "cudaEventSynchronize", "cudaRuntimeGetVersion",
        "cudaFuncSetAttribute", "cudaLaunchCooperativeKernel",
        "cuMemMapArrayAsync", "cuTensorMapEncodeTiled", "cuTensorMapEncodeIm2col",
        "cuMemAddressReserve", "cuMemCreate", "cuMemMap", "cuMemUnmap", "cuMemRelease", "cuMemAddressFree"
    };

    private static bool TryGetAssemblyCache(
        ISymbol symbol,
        [NotNullWhen(true)] out AssemblyFunctionsCache? cache)
    {
        if (symbol.ContainingAssembly is { } assembly)
        {
            cache = AssemblyCaches.GetValue(assembly, static _ => new AssemblyFunctionsCache());
            return true;
        }
        cache = null;
        return false;
    }

    private static ISymbol NormalizeSymbol(ISymbol symbol) => symbol switch
    {
        IMethodSymbol method => NormalizeMethodSymbol(method),
        _ => symbol.OriginalDefinition
    };

    private static IMethodSymbol NormalizeMethodSymbol(IMethodSymbol method) =>
        (method.ReducedFrom ?? method).OriginalDefinition;

    private static CachedSymbolInfo GetCachedSymbolInfo(ISymbol definition)
    {
        if (!TryGetAssemblyCache(definition, out var cache))
            return new CachedSymbolInfo();
        return cache.SymbolInfos.TryGetValue(definition, out var existing)
            ? existing
            : cache.SymbolInfos.GetOrAdd(definition, static _ => new CachedSymbolInfo());
    }

    public static bool TryGetCudaName(ISymbol? symbol, out string name)
    {
        if (symbol is null || !IsInFunctionsNamespace(symbol))
        {
            name = string.Empty;
            return false;
        }
        var definition = NormalizeSymbol(symbol);
        return TryGetCachedCudaName(definition, GetCachedSymbolInfo(definition), out name);
    }

    private static bool TryGetCudaNameCore(ISymbol symbol, out string name)
    {
        var definition = NormalizeSymbol(symbol);
        return TryGetCachedCudaName(definition, GetCachedSymbolInfo(definition), out name);
    }

    private static bool TryGetValidCudaNameCore(ISymbol symbol, out string name)
    {
        var definition = NormalizeSymbol(symbol);
        return TryGetCachedValidCudaName(definition, GetCachedSymbolInfo(definition), out name);
    }

    private static bool TryGetCachedValidCudaName(ISymbol symbol, CachedSymbolInfo cached, out string name)
    {
        if (TryGetCachedCudaName(symbol, cached, out var cudaName) && cached.HasValidCudaName)
        {
            name = cudaName;
            return true;
        }
        name = string.Empty;
        return false;
    }

    private static bool TryGetCachedCudaName(ISymbol symbol, CachedSymbolInfo cached, out string name)
    {
        var state = Volatile.Read(ref cached.CudaNameState);
        if (state == 0)
        {
            if (TryReadCudaNameAttribute(symbol, out var found))
            {
                cached.CudaName = found;
                var isValid = IsValidCudaName(found);
                cached.HasValidCudaName = isValid;
                cached.HasPlainIdentifierCudaName = isValid && IsPlainIdentifier(found);
                Volatile.Write(ref cached.CudaNameState, 2);
                state = 2;
            }
            else
            {
                Volatile.Write(ref cached.CudaNameState, 1);
                state = 1;
            }
        }
        name = state == 2 ? cached.CudaName : string.Empty;
        return state == 2;
    }

    private static bool TryReadCudaNameAttribute(ISymbol symbol, out string name)
    {
        var attributes = symbol.GetAttributes();
        if (!attributes.IsEmpty)
        {
            foreach (var attribute in attributes)
            {
                if (attribute.AttributeClass is { Name: "CudaNameAttribute", Arity: 0, ContainingType: null } attributeClass &&
                    IsFunctionsNamespaceSymbol(attributeClass.ContainingNamespace) &&
                    attribute.ConstructorArguments is [{ Kind: TypedConstantKind.Primitive, Value: string value }])
                {
                    name = value;
                    return true;
                }
            }
        }
        name = string.Empty;
        return false;
    }

    public static bool IsPlainIdentifier(string name)
    {
        if (name.Length == 0 || !IsIdentifierStart(name[0]))
            return false;
        for (var index = 1; index < name.Length; index++)
        {
            if (!IsIdentifierPart(name[index]))
                return false;
        }
        return true;
    }

    public static bool IsInFunctionsNamespace(ITypeSymbol? type) =>
        type is { SpecialType: SpecialType.None } &&
        IsFunctionsNamespaceSymbol(type.ContainingNamespace);

    public static bool IsInFunctionsNamespace(ISymbol? symbol) =>
        symbol is not null and not ITypeSymbol { SpecialType: not SpecialType.None } &&
        IsFunctionsNamespaceSymbol(symbol.ContainingNamespace);

    private static bool IsFunctionsNamespaceSymbol(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "Functions",
            ContainingNamespace:
            {
                Name: "CSharp2CUDA",
                ContainingNamespace:
                {
                    Name: "Supprocom",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsSystemNamespace(INamespaceSymbol? ns) =>
        ns is { Name: "System", ContainingNamespace.IsGlobalNamespace: true };

    private static bool IsSystemInteropServicesNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "InteropServices",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace:
                {
                    Name: "System",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    private static bool IsCompilerServicesNamespace(INamespaceSymbol? ns) =>
        ns is
        {
            Name: "CompilerServices",
            ContainingNamespace:
            {
                Name: "Runtime",
                ContainingNamespace:
                {
                    Name: "System",
                    ContainingNamespace.IsGlobalNamespace: true
                }
            }
        };

    public static bool IsCLong(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Name: "CLong", Arity: 0, ContainingType: null } named &&
        IsSystemInteropServicesNamespace(named.ContainingNamespace);

    public static bool IsCULong(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Name: "CULong", Arity: 0, ContainingType: null } named &&
        IsSystemInteropServicesNamespace(named.ContainingNamespace);

    public static bool IsCLongOrCULong(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Arity: 0, ContainingType: null, Name: "CLong" or "CULong" } named &&
        IsSystemInteropServicesNamespace(named.ContainingNamespace);

    public static bool IsHalf(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Name: "Half", Arity: 0, ContainingType: null } named &&
        IsSystemNamespace(named.ContainingNamespace);

    public static bool IsNativeInt(ITypeSymbol? type) =>
        type is { IsNativeIntegerType: true, SpecialType: SpecialType.System_IntPtr };

    public static bool IsNativeUInt(ITypeSymbol? type) =>
        type is { IsNativeIntegerType: true, SpecialType: SpecialType.System_UIntPtr };

    public static bool IsAtomicRefType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCudaNameCore(named, out var name) &&
        string.Equals(name, "cuda::atomic_ref", StringComparison.Ordinal);

    private static bool IsAtomicRefTypeCore(INamedTypeSymbol? named) =>
        named is { TypeKind: TypeKind.Struct, IsGenericType: true, TypeArguments.Length: 1 } &&
        TryGetCudaNameCore(named, out var name) &&
        string.Equals(name, "cuda::atomic_ref", StringComparison.Ordinal);

    public static bool IsAtomicRefCtor(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.Constructor } &&
        IsAtomicRefType(method.ContainingType);

    public static bool TryGetBuiltInTypeName(ITypeSymbol? type, out string cudaTypeName)
    {
        if (type is null)
        {
            cudaTypeName = string.Empty;
            return false;
        }
        var specialType = type.SpecialType;
        if (specialType != SpecialType.None)
            return TryGetSpecialBuiltInTypeName(type, specialType, out cudaTypeName);
        if (type is not INamedTypeSymbol named)
        {
            cudaTypeName = string.Empty;
            return false;
        }
        if (TryGetSystemBuiltInTypeName(named, out cudaTypeName))
            return true;
        if (!IsFunctionsNamespaceSymbol(named.ContainingNamespace))
        {
            cudaTypeName = string.Empty;
            return false;
        }
        var definition = named.OriginalDefinition;
        return TryGetCachedBuiltInTypeName(definition, GetCachedSymbolInfo(definition), out cudaTypeName);
    }

    private static bool TryGetSpecialBuiltInTypeName(
        ITypeSymbol type,
        SpecialType specialType,
        out string cudaTypeName)
    {
        if (specialType == SpecialType.System_IntPtr && type.IsNativeIntegerType)
        {
            cudaTypeName = "ptrdiff_t";
            return true;
        }
        if (specialType == SpecialType.System_UIntPtr && type.IsNativeIntegerType)
        {
            cudaTypeName = "size_t";
            return true;
        }
        cudaTypeName = string.Empty;
        return false;
    }

    private static bool TryGetSystemBuiltInTypeName(INamedTypeSymbol named, out string cudaTypeName)
    {
        if (named is { Arity: 0, ContainingType: null })
        {
            switch (named.Name)
            {
                case "Half" when IsSystemNamespace(named.ContainingNamespace):
                    cudaTypeName = "__half";
                    return true;
                case "CLong" when IsSystemInteropServicesNamespace(named.ContainingNamespace):
                    cudaTypeName = "long";
                    return true;
                case "CULong" when IsSystemInteropServicesNamespace(named.ContainingNamespace):
                    cudaTypeName = "unsigned long";
                    return true;
            }
        }
        cudaTypeName = string.Empty;
        return false;
    }

    private static bool IsSystemBuiltInNamedType(INamedTypeSymbol named) => named.Name switch
    {
        "Half" => IsSystemNamespace(named.ContainingNamespace),
        "CLong" or "CULong" => IsSystemInteropServicesNamespace(named.ContainingNamespace),
        _ => false
    };

    private static bool TryGetCachedBuiltInTypeName(
        INamedTypeSymbol named,
        CachedSymbolInfo cached,
        out string cudaTypeName)
    {
        var state = Volatile.Read(ref cached.BuiltInTypeNameState);
        if (state == 0)
        {
            if (TryComputeFunctionsBuiltInTypeName(named, cached, out var found))
            {
                cached.BuiltInTypeName = found;
                Volatile.Write(ref cached.BuiltInTypeNameState, 2);
                state = 2;
            }
            else
            {
                Volatile.Write(ref cached.BuiltInTypeNameState, 1);
                state = 1;
            }
        }
        cudaTypeName = state == 2 ? cached.BuiltInTypeName : string.Empty;
        return state == 2;
    }

    private static bool TryComputeFunctionsBuiltInTypeName(
        INamedTypeSymbol named,
        CachedSymbolInfo cached,
        out string cudaTypeName)
    {
        if (named is { TypeKind: TypeKind.Struct or TypeKind.Enum or TypeKind.Class, IsStatic: false } &&
            !(named.TypeKind == TypeKind.Class && (!named.IsSealed || IsAttributeClass(named))) &&
            TryGetCachedCudaName(named, cached, out var name) &&
            (cached.HasValidCudaName ||
             (named.TypeKind == TypeKind.Struct && (IsComplexTypeName(name) || IsNumericMarker(name) || name is "*"))))
        {
            cudaTypeName = name;
            return true;
        }
        cudaTypeName = string.Empty;
        return false;
    }

    public static bool IsFunctionsClassType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Class, IsStatic: false, IsSealed: true } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetCachedBuiltInTypeName(named.OriginalDefinition, GetCachedSymbolInfo(named.OriginalDefinition), out _);

    public static bool IsFunctionsNamedType(ITypeSymbol? type)
    {
        if (type is null)
            return false;
        var specialType = type.SpecialType;
        if (specialType != SpecialType.None)
            return specialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr && type.IsNativeIntegerType;
        if (type is not INamedTypeSymbol named)
            return false;
        if (named.ContainingType is null)
        {
            if (named.Arity == 0 && IsSystemBuiltInNamedType(named))
                return true;
            if (named.Arity == 1 &&
                named.TypeKind == TypeKind.Struct &&
                named.Name is "Memory" or "ReadOnlyMemory" &&
                IsSystemNamespace(named.ContainingNamespace))
            {
                return true;
            }
        }
        if (!IsFunctionsNamespaceSymbol(named.ContainingNamespace))
            return false;
        var definition = named.OriginalDefinition;
        return GetCachedIsFunctionsNamedType(definition, GetCachedSymbolInfo(definition));
    }

    private static bool GetCachedIsFunctionsNamedType(INamedTypeSymbol named, CachedSymbolInfo cached)
    {
        var state = Volatile.Read(ref cached.FunctionsNamedTypeState);
        if (state == 0)
        {
            var isFunctions = TryGetCachedBuiltInTypeName(named, cached, out _) ||
                IsFunctionsSpecialNamedType(named, cached);
            state = isFunctions ? 2 : 1;
            Volatile.Write(ref cached.FunctionsNamedTypeState, state);
        }
        return state == 2;
    }

    private static bool IsFunctionsSpecialNamedType(INamedTypeSymbol named, CachedSymbolInfo cached) =>
        named.TypeKind == TypeKind.Struct &&
        (string.Equals(named.Name, "CudaPipelineSharedState", StringComparison.Ordinal) ||
         (TryGetCachedCudaName(named, cached, out var name) &&
          (string.Equals(name, "cuda::barrier", StringComparison.Ordinal) ||
           string.Equals(name, "cuda::pipeline_shared_state", StringComparison.Ordinal) ||
           (named is { IsGenericType: true, TypeArguments.Length: 1 } &&
            (string.Equals(name, "cuda::atomic_ref", StringComparison.Ordinal) ||
             string.Equals(name, "*", StringComparison.Ordinal))))));

    public static bool IsFunctionsVectorOrDimType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, TypeKind: TypeKind.Struct } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace) &&
        TryGetValidCudaNameCore(named, out _);

    public static bool IsScalarOrCLongCastType(ITypeSymbol? type)
    {
        if (type is null)
            return false;
        var specialType = type.SpecialType;
        if (specialType != SpecialType.None)
        {
            return specialType is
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
                    SpecialType.System_Double ||
                (specialType is SpecialType.System_IntPtr or SpecialType.System_UIntPtr && type.IsNativeIntegerType);
        }
        return type is INamedTypeSymbol { Arity: 0, ContainingType: null } named &&
            IsSystemBuiltInNamedType(named);
    }

    public static bool IsHalfHeaderTypeName(string cudaTypeName) =>
        cudaTypeName is "__half" or "__half2" or "__half_raw" or "__half2_raw";

    public static bool IsBFloat16HeaderTypeName(string cudaTypeName) =>
        cudaTypeName is "__nv_bfloat16" or "__nv_bfloat162" or "__nv_bfloat16_raw" or "__nv_bfloat162_raw";

    public static bool TryGetConstFieldCudaName(IFieldSymbol field, out string name)
    {
        if (field.IsConst &&
            field.HasConstantValue &&
            IsInFunctionsNamespace(field.ContainingType) &&
            TryGetValidCudaNameCore(field, out name))
        {
            return true;
        }
        name = string.Empty;
        return false;
    }

    public static bool TryGetBuiltInPropertyName(IPropertySymbol property, out string name)
    {
        if (IsInFunctionsNamespace(property.ContainingType) &&
            TryGetValidCudaNameCore(property, out name))
        {
            return true;
        }
        name = string.Empty;
        return false;
    }

    public static bool IsCLongValueProperty(IPropertySymbol property) =>
        string.Equals(property.Name, "Value", StringComparison.Ordinal) &&
        IsCLongOrCULong(property.ContainingType);

    public static bool TryGetVectorFieldName(IFieldSymbol field, out string name)
    {
        if (field.IsStatic || !IsInFunctionsNamespace(field.ContainingType))
        {
            name = string.Empty;
            return false;
        }
        var definition = field.OriginalDefinition;
        var cached = GetCachedSymbolInfo(definition);
        var state = Volatile.Read(ref cached.VectorFieldNameState);
        if (state == 0)
        {
            if (IsFunctionsVectorOrDimType(definition.ContainingType))
            {
                cached.VectorFieldName = TryGetCachedCudaName(definition, cached, out var cudaName) &&
                    cached.HasPlainIdentifierCudaName
                    ? cudaName
                    : definition.Name;
                Volatile.Write(ref cached.VectorFieldNameState, 2);
                state = 2;
            }
            else
            {
                Volatile.Write(ref cached.VectorFieldNameState, 1);
                state = 1;
            }
        }
        name = state == 2 ? cached.VectorFieldName : string.Empty;
        return state == 2;
    }

    public static bool IsBuiltInConversion(IMethodSymbol? method)
    {
        if (method is null || method.MethodKind != MethodKind.Conversion)
            return false;
        var containingType = method.ContainingType;
        if (IsCLongOrCULong(containingType))
            return true;
        if (!IsInFunctionsNamespace(containingType))
            return false;
        var definition = method.OriginalDefinition;
        var cached = GetCachedSymbolInfo(definition);
        var state = Volatile.Read(ref cached.BuiltInConversionState);
        if (state == 0)
        {
            var defContainingType = definition.ContainingType;
            var isBuiltIn = IsFunctionsBuiltInOperatorTypeCore(defContainingType) ||
                IsFunctionsRawHalfConversionCore(definition, defContainingType) ||
                (TryGetCachedCudaName(definition, cached, out var name) &&
                 (string.Equals(name, "dim3", StringComparison.Ordinal) || TryParseOperatorConversionType(name, out _)));
            state = isBuiltIn ? 2 : 1;
            Volatile.Write(ref cached.BuiltInConversionState, state);
        }
        return state == 2;
    }

    public static bool IsFloatFtzType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, Name: "CudaFloatFtz", Arity: 0, ContainingType: null } named &&
        IsFunctionsNamespaceSymbol(named.ContainingNamespace);

    private static bool IsFloatFtzTypeCore(INamedTypeSymbol? type) =>
        type is { Name: "CudaFloatFtz", Arity: 0, ContainingType: null };

    public static bool IsHostOnlyRuntimeApi(string cudaName) =>
        cudaName.Length >= 8 &&
        cudaName[0] == 'c' &&
        cudaName[1] == 'u' &&
        HostOnlyRuntimeApis.Contains(cudaName);

    public static bool IsRefusedFunctionsCall(IMethodSymbol method)
    {
        var containingType = method.ContainingType;
        if (!IsInFunctionsNamespace(containingType))
            return false;
        var definition = NormalizeMethodSymbol(method);
        var cached = GetCachedSymbolInfo(definition);
        var state = Volatile.Read(ref cached.RefusedFunctionsCallState);
        if (state == 0)
        {
            var defContainingType = definition.ContainingType;
            var isRefused = IsFloatFtzTypeCore(defContainingType)
                ? !TryGetCachedCudaName(definition, cached, out var ftzName) || !CudaFloatFtzMetadata.IsSupported(ftzName)
                : TryGetCachedCudaName(definition, cached, out var name) && IsHostOnlyRuntimeApi(name);
            state = isRefused ? 2 : 1;
            Volatile.Write(ref cached.RefusedFunctionsCallState, state);
        }
        return state == 2;
    }

    public static bool TryGetMethodCallPlan(IMethodSymbol method, out CudaCallPlan plan)
    {
        if (method.MethodKind is MethodKind.Constructor or MethodKind.UserDefinedOperator or MethodKind.Conversion ||
            !IsInFunctionsNamespace(method.ContainingType))
        {
            plan = null!;
            return false;
        }
        var definition = NormalizeMethodSymbol(method);
        var cached = GetCachedSymbolInfo(definition);
        var state = Volatile.Read(ref cached.MethodCallPlanState);
        if (state == 0)
        {
            var computed = ComputeMethodCallPlan(definition, cached);
            if (computed is not null)
            {
                cached.MethodCallPlan = computed;
                Volatile.Write(ref cached.MethodCallPlanState, 2);
                state = 2;
            }
            else
            {
                Volatile.Write(ref cached.MethodCallPlanState, 1);
                state = 1;
            }
        }
        if (state == 2)
        {
            plan = cached.MethodCallPlan!;
            return true;
        }
        plan = null!;
        return false;
    }

    private static CudaCallPlan? ComputeMethodCallPlan(IMethodSymbol method, CachedSymbolInfo cached)
    {
        if (!TryGetCachedCudaName(method, cached, out var name))
            return null;
        var containingType = method.ContainingType;
        if (IsFloatFtzTypeCore(containingType))
        {
            return CudaFloatFtzMetadata.IsSupported(name)
                ? new CudaCallPlan(CudaCallKind.FunctionsFloatFtz, name)
                : null;
        }
        if (IsHostOnlyRuntimeApi(name))
            return null;
        if (IsAtomicRefTypeCore(containingType))
        {
            return cached.HasPlainIdentifierCudaName
                ? new CudaCallPlan(CudaCallKind.FunctionsAtomicRefMethod, name)
                : null;
        }
        var kind = ClassifyCallKind(method, name, cached.HasValidCudaName);
        return kind is not null ? new CudaCallPlan(kind.Value, name) : null;
    }

    public static int FindLaunchKernelParameterOrdinal(IMethodSymbol method)
    {
        foreach (var parameter in method.Parameters)
        {
            if (parameter.Type.TypeKind == TypeKind.Delegate)
                return parameter.Ordinal;
        }
        return method.Parameters.Length - 1;
    }

    public static bool IsLaunchKernelArgument(IDelegateCreationOperation creation) =>
        creation.Parent is IArgumentOperation argument &&
        argument.Parent is IInvocationOperation invocation &&
        TryGetMethodCallPlan(invocation.TargetMethod, out var plan) &&
        IsAnyFunctionsLaunch(plan.Kind) &&
        argument.Parameter?.Ordinal == FindLaunchKernelParameterOrdinal(invocation.TargetMethod);

    public static bool IsReadOnlyLoad(string cudaName) =>
        cudaName is "__ldg" or "__ldcg" or "__ldca" or "__ldcs" or "__ldlu" or "__ldcv";

    public static bool IsAddressSpacePredicate(string cudaName) =>
        cudaName is "__isGlobal" or "__isShared" or "__isConstant" or "__isGridConstant" or "__isLocal";

    public static bool IsAtomicLoad(string cudaName) =>
        cudaName is "__nv_atomic_load" or "__nv_atomic_load_n";

    public static bool IsAtomicTargetCall(string cudaName) =>
        cudaName.StartsWith("atomic", StringComparison.Ordinal) ||
        (cudaName.StartsWith("__nv_atomic_", StringComparison.Ordinal) &&
         !string.Equals(cudaName, "__nv_atomic_thread_fence", StringComparison.Ordinal));

    public static bool IsMutatingAtomicTargetCall(string cudaName) =>
        IsAtomicTargetCall(cudaName) && !IsAtomicLoad(cudaName);

    public static bool IsReadOnlyRefParameter(string cudaName, IParameterSymbol parameter)
    {
        if (parameter.RefKind == RefKind.In)
            return true;
        if (IsReadOnlyLoad(cudaName) || IsAddressSpacePredicate(cudaName))
            return true;
        if (IsAtomicLoad(cudaName) && parameter.Ordinal == 0)
            return true;
        if (cudaName is "__nv_atomic_store" or "__nv_atomic_exchange" && parameter.Ordinal == 1)
            return true;
        return string.Equals(cudaName, "__nv_atomic_compare_exchange", StringComparison.Ordinal) &&
            parameter.Ordinal == 2;
    }

    public static bool IsWrittenRefParameter(string cudaName, IParameterSymbol parameter) =>
        parameter.RefKind is RefKind.Ref or RefKind.Out &&
        !IsReadOnlyRefParameter(cudaName, parameter) &&
        !string.Equals(cudaName, "__builtin_assume_aligned", StringComparison.Ordinal);

    public static bool IsAtomicRefReadOnlyMethod(string methodName) =>
        string.Equals(methodName, "load", StringComparison.Ordinal);

    public static bool TryGetCudaScope(IOperation? operation, out string cudaScope)
    {
        cudaScope = operation?.ConstantValue switch
        {
            { HasValue: true, Value: 0 } => "cuda::thread_scope_thread",
            { HasValue: true, Value: 1 } => "cuda::thread_scope_block",
            { HasValue: true, Value: 2 } => "cuda::thread_scope_cluster",
            { HasValue: true, Value: 3 } => "cuda::thread_scope_device",
            { HasValue: true, Value: 4 } => "cuda::thread_scope_system",
            _ => string.Empty
        };
        return cudaScope.Length > 0;
    }

    public static bool TryGetCudaMemoryOrder(IOperation? operation, out string cudaOrder)
    {
        cudaOrder = operation?.ConstantValue switch
        {
            { HasValue: true, Value: 0 } => "cuda::memory_order_relaxed",
            { HasValue: true, Value: 1 } => "cuda::memory_order_consume",
            { HasValue: true, Value: 2 } => "cuda::memory_order_acquire",
            { HasValue: true, Value: 3 } => "cuda::memory_order_release",
            { HasValue: true, Value: 4 } => "cuda::memory_order_acq_rel",
            { HasValue: true, Value: 5 } => "cuda::memory_order_seq_cst",
            _ => string.Empty
        };
        return cudaOrder.Length > 0;
    }

    public static bool IsAtomicRefOrderParameter(IParameterSymbol parameter) =>
        parameter.Type.SpecialType == SpecialType.System_Int32 &&
        parameter.Name is "order" or "success" or "failure";

    public static bool IsFunctionsCallKind(CudaCallKind kind) => kind is
        CudaCallKind.FunctionsCall or
        CudaCallKind.FunctionsFloatFtz or
        CudaCallKind.FunctionsLaunch or
        CudaCallKind.FunctionsClusterLaunch or
        CudaCallKind.FunctionsTileLaunch or
        CudaCallKind.FunctionsShared or
        CudaCallKind.FunctionsSharedArray or
        CudaCallKind.FunctionsSharedDynamic or
        CudaCallKind.FunctionsVolatileLoad or
        CudaCallKind.FunctionsVolatileStore or
        CudaCallKind.FunctionsAtomicRefMethod or
        CudaCallKind.FunctionsNewArray or
        CudaCallKind.FunctionsDeleteArray;

    private static CudaCallKind? ClassifyCallKind(IMethodSymbol method, string cudaName, bool hasValidCudaName)
    {
        if (string.Equals(method.Name, "launchCluster", StringComparison.Ordinal))
            return CudaCallKind.FunctionsClusterLaunch;
        return cudaName switch
        {
            "<<<grid, block, sharedBytes>>>" => CudaCallKind.FunctionsLaunch,
            "<<<grid, block, sharedBytes, stream>>>" => CudaCallKind.FunctionsLaunch,
            "cudaLaunchAttributeClusterDimension" => CudaCallKind.FunctionsClusterLaunch,
            "<<<grid, 1>>>" => CudaCallKind.FunctionsTileLaunch,
            "__shared__" when string.Equals(method.Name, "shared", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsShared,
            "__shared__" when string.Equals(method.Name, "sharedArray", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsSharedArray,
            "extern __shared__" when string.Equals(method.Name, "sharedDynamic", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsSharedDynamic,
            "volatile" when string.Equals(method.Name, "volatileLoad", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsVolatileLoad,
            "volatile" when string.Equals(method.Name, "volatileStore", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsVolatileStore,
            "new" when string.Equals(method.Name, "new_array", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsNewArray,
            "delete[]" when string.Equals(method.Name, "delete_array", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsDeleteArray,
            "&" when string.Equals(method.Name, "make_ptr", StringComparison.Ordinal) =>
                CudaCallKind.FunctionsCall,
            _ when hasValidCudaName => CudaCallKind.FunctionsCall,
            _ => null
        };
    }

    private static bool IsIdentifierStart(char ch) =>
        ch is (>= 'A' and <= 'Z') or (>= 'a' and <= 'z') or '_';

    private static bool IsIdentifierPart(char ch) =>
        IsIdentifierStart(ch) || ch is >= '0' and <= '9';
}
