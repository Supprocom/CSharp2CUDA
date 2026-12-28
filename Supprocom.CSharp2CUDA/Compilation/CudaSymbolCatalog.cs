using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaSymbolCatalog
{
    private const string PackageAssemblyName = "Supprocom.CSharp2CUDA";
    private const string MemoryAssemblyName = "System.Memory";
    private const string NoSource =
        ".NET has no C# source for it, and CUDA's function differs from it in the last digits";

    private static readonly RefusedMathEntry[] RefusedMathEntries = CreateRefusedMathEntries();

    private static readonly string[] PackageAttributeNames =
    [
        CudaEmissionPlan.ExternalAttributeName,
        CudaEmissionPlan.ExternalDeviceAttributeName,
        CudaEmissionPlan.ConstantAttributeName,
        CudaEmissionPlan.ParameterAttributeName,
        CudaEmissionPlan.InlineHintAttributeName,
        CudaEmissionPlan.DeviceAttributeName,
        CudaEmissionPlan.GlobalAttributeName,
        CudaEmissionPlan.ReadOnlyAttributeName,
        CudaEmissionPlan.RestrictAttributeName,
        CudaEmissionPlan.LaunchBoundsAttributeName,
        CudaEmissionPlan.MaxRegistersAttributeName,
        CudaEmissionPlan.DeviceMemoryAttributeName,
        CudaEmissionPlan.ManagedAttributeName,
        CudaEmissionPlan.TileMemoryAttributeName,
        CudaEmissionPlan.NvPureAttributeName,
        CudaEmissionPlan.NvAbiAttributeName,
        CudaEmissionPlan.MmaThroughputAttributeName,
        CudaEmissionPlan.AsmAttributeName,
        CudaEmissionPlan.AsmOperandAttributeName
    ];

    private static readonly string[] FloatConstantNames =
    [
        "Epsilon", "MaxValue", "MinValue", "NaN", "NegativeInfinity",
        "NegativeZero", "PositiveInfinity"
    ];

    private static readonly string[] IntegralBoundTypeNames =
    [
        "System.SByte", "System.Byte", "System.Int16", "System.UInt16",
        "System.Char", "System.Int32", "System.UInt32", "System.Int64", "System.UInt64"
    ];

    private static readonly ConditionalWeakTable<IAssemblySymbol, CoreLibCacheEntry> SnapshotCache = new();

    private readonly Dictionary<IMethodSymbol, string> runtimeMethods;
    private readonly Dictionary<IMethodSymbol, CudaRefusedMethod> refusedMethods;
    private readonly Dictionary<IFieldSymbol, string?> runtimeFields;
    private readonly Dictionary<string, INamedTypeSymbol> packageAttributes;
    private readonly ConcurrentDictionary<(ISymbol Symbol, string MetadataName), AttributeData?> attributeCache =
        new(SymbolStringKeyComparer.Instance);

    public CudaSymbolCatalog(CSharpCompilation compilation)
    {
        var snapshot = ResolveSnapshot(compilation);
        CudaType = snapshot.CudaType;
        SpanType = snapshot.SpanType;
        ReadOnlySpanType = snapshot.ReadOnlySpanType;
        IndexType = snapshot.IndexType;
        MemoryExtensionsType = snapshot.MemoryExtensionsType;
        StructLayoutAttributeType = snapshot.StructLayoutAttributeType;
        FieldOffsetAttributeType = snapshot.FieldOffsetAttributeType;
        InlineArrayStructAttributeType = snapshot.InlineArrayStructAttributeType;
        MethodImplAttributeType = snapshot.MethodImplAttributeType;
        runtimeMethods = snapshot.RuntimeMethods;
        refusedMethods = snapshot.RefusedMethods;
        runtimeFields = snapshot.RuntimeFields;
        packageAttributes = snapshot.PackageAttributes;
    }

    public INamedTypeSymbol? CudaType { get; }

    public INamedTypeSymbol? SpanType { get; }

    public INamedTypeSymbol? ReadOnlySpanType { get; }

    public INamedTypeSymbol? IndexType { get; }

    public INamedTypeSymbol? MemoryExtensionsType { get; }

    public INamedTypeSymbol? StructLayoutAttributeType { get; }

    public INamedTypeSymbol? FieldOffsetAttributeType { get; }

    public INamedTypeSymbol? InlineArrayStructAttributeType { get; }

    public INamedTypeSymbol? MethodImplAttributeType { get; }

    public bool IsCudaType(ITypeSymbol? type) => IsType(type, CudaType);

    public bool IsSpanType(ITypeSymbol? type, out bool readOnly)
    {
        readOnly = false;
        if (type is not INamedTypeSymbol named)
            return false;
        if (SymbolEqualityComparer.Default.Equals(named.OriginalDefinition, SpanType))
            return true;
        readOnly = SymbolEqualityComparer.Default.Equals(
            named.OriginalDefinition,
            ReadOnlySpanType);
        return readOnly;
    }

    public bool IsMemoryExtensionsType(ITypeSymbol? type) =>
        IsType(type, MemoryExtensionsType);

    public bool IsIndexType(ITypeSymbol? type) => IsType(type, IndexType);

    public bool TryGetRuntimeMethod(IMethodSymbol method, out string name) =>
        runtimeMethods.TryGetValue(method.OriginalDefinition, out name!);

    public bool TryGetRefusedMethod(IMethodSymbol method, out CudaRefusedMethod refused) =>
        refusedMethods.TryGetValue(method.OriginalDefinition, out refused!);

    public bool TryGetRuntimeField(IFieldSymbol field, out string? code) =>
        runtimeFields.TryGetValue(field.OriginalDefinition, out code);

    public AttributeData? GetAttribute(ISymbol symbol, string metadataName)
    {
        var key = (symbol, metadataName);
        if (attributeCache.TryGetValue(key, out var cached))
            return cached;
        var resolved = ResolveAttribute(symbol, metadataName);
        attributeCache.TryAdd(key, resolved);
        return resolved;
    }

    public bool IsAttributeType(ITypeSymbol? type, string metadataName)
    {
        if (type is null)
            return false;
        if (packageAttributes.TryGetValue(metadataName, out var attributeType))
            return IsType(type, attributeType);
        return metadataName switch
        {
            "System.Runtime.InteropServices.StructLayoutAttribute" => IsType(type, StructLayoutAttributeType),
            "System.Runtime.InteropServices.FieldOffsetAttribute" => IsType(type, FieldOffsetAttributeType),
            CudaEmissionPlan.InlineArrayStructAttributeName => IsType(type, InlineArrayStructAttributeType),
            CudaEmissionPlan.MethodImplAttributeName => IsType(type, MethodImplAttributeType),
            CudaEmissionPlan.FunctionsAlignAttributeName => MatchesAttributeFullName(type, "CudaAlignAttribute", metadataName),
            CudaEmissionPlan.FunctionsNoUniqueAddressAttributeName => MatchesAttributeFullName(type, "CudaNoUniqueAddressAttribute", metadataName),
            CudaEmissionPlan.FunctionsTemplateArgumentAttributeName => MatchesAttributeFullName(type, "CudaTemplateArgumentAttribute", metadataName),
            CudaFunctionQualifiers.ClusterDimsAttributeName => MatchesAttributeFullName(type, "ClusterDimsAttribute", metadataName),
            CudaFunctionQualifiers.CutileHintAttributeName => MatchesAttributeFullName(type, "CutileHintAttribute", metadataName),
            "System.ObsoleteAttribute" => MatchesAttributeFullName(type, "ObsoleteAttribute", metadataName),
            "System.Diagnostics.CodeAnalysis.SuppressMessageAttribute" => MatchesAttributeFullName(type, "SuppressMessageAttribute", metadataName),
            _ => false
        };
    }

    public AttributeData? GetStructLayoutAttribute(INamedTypeSymbol type) =>
        GetExactAttribute(type, StructLayoutAttributeType);

    public AttributeData? GetFieldOffsetAttribute(IFieldSymbol field) =>
        GetExactAttribute(field, FieldOffsetAttributeType);

    public AttributeData? GetInlineArrayStructAttribute(INamedTypeSymbol type) =>
        GetExactAttribute(type, InlineArrayStructAttributeType);

    private AttributeData? ResolveAttribute(ISymbol symbol, string metadataName)
    {
        if (IsFunctionsLayoutAttribute(metadataName))
            return CudaFunctionQualifiers.TryGetAttributeByFullName(symbol, metadataName);
        if (string.Equals(metadataName, CudaEmissionPlan.MethodImplAttributeName, StringComparison.Ordinal))
            return GetExactAttribute(symbol, MethodImplAttributeType);
        if (packageAttributes.TryGetValue(metadataName, out var attributeType))
            return GetExactAttribute(symbol, attributeType);
        return null;
    }

    private static CatalogSnapshot ResolveSnapshot(CSharpCompilation compilation)
    {
        var sourceAssembly = compilation.Assembly;
        var coreLib = compilation.GetSpecialType(SpecialType.System_Object).ContainingAssembly;
        var (packageAssembly, memoryAssembly) = FindKnownReferencedAssemblies(compilation);
        packageAssembly ??= compilation.GetTypeByMetadataName(CudaEmissionPlan.GlobalAttributeName)?.ContainingAssembly;

        var sourceHasSystem = HasNamespace(sourceAssembly.GlobalNamespace, "System");
        var sourceHasPackageTypes = HasDirectTypeMembers(sourceAssembly.GlobalNamespace, "Supprocom", "CSharp2CUDA");
        if (coreLib is not null &&
            !SymbolEqualityComparer.Default.Equals(coreLib, sourceAssembly) &&
            (packageAssembly is null || !SymbolEqualityComparer.Default.Equals(packageAssembly, sourceAssembly)) &&
            !sourceHasSystem &&
            !sourceHasPackageTypes)
        {
            var entry = SnapshotCache.GetValue(coreLib, static _ => new CoreLibCacheEntry());
            if (entry.TryGet(packageAssembly, out var cached) &&
                cached.MatchesCompilation(compilation, memoryAssembly))
            {
                return cached;
            }
            var built = BuildSnapshot(
                compilation,
                sourceAssembly,
                coreLib,
                packageAssembly,
                memoryAssembly,
                sourceHasSystem: false);
            if (built.IsCacheable)
                entry.TryStore(packageAssembly, built);
            return built;
        }

        return BuildSnapshot(
            compilation,
            sourceAssembly,
            coreLib,
            packageAssembly,
            memoryAssembly,
            sourceHasSystem);
    }

    private static CatalogSnapshot BuildSnapshot(
        CSharpCompilation compilation,
        IAssemblySymbol sourceAssembly,
        IAssemblySymbol? coreLib,
        IAssemblySymbol? packageAssembly,
        IAssemblySymbol? memoryAssembly,
        bool sourceHasSystem)
    {
        var builder = new SnapshotBuilder(
            compilation,
            sourceAssembly,
            coreLib,
            packageAssembly,
            memoryAssembly,
            sourceHasSystem);

        var cudaType = builder.ResolvePackageType("Supprocom.CSharp2CUDA.Cuda");
        var spanType = builder.ResolveCoreType("System.Span`1");
        var readOnlySpanType = builder.ResolveCoreType("System.ReadOnlySpan`1");
        var indexType = builder.ResolveCoreType("System.Index");
        var memoryExtensionsType = builder.ResolveMemoryExtensionsType();
        var structLayoutType = builder.ResolveCoreType("System.Runtime.InteropServices.StructLayoutAttribute");
        var fieldOffsetType = builder.ResolveCoreType("System.Runtime.InteropServices.FieldOffsetAttribute");
        var inlineArrayType = builder.ResolveCoreType(CudaEmissionPlan.InlineArrayStructAttributeName);
        var methodImplType = builder.ResolveCoreType(CudaEmissionPlan.MethodImplAttributeName);

        RegisterPackageAttributes(builder);

        var mathType = builder.ResolveCoreType("System.Math");
        var mathFType = builder.ResolveCoreType("System.MathF");
        var doubleType = builder.ResolveCoreType("System.Double");
        var singleType = builder.ResolveCoreType("System.Single");
        var bitConverterType = builder.ResolveCoreType("System.BitConverter");
        var bitOperationsType = builder.ResolveCoreType("System.Numerics.BitOperations");

        RegisterMathMethods(builder.RuntimeMethods, mathType);
        RegisterMathFMethods(builder.RuntimeMethods, mathFType);
        RegisterFloatPredicates(builder.RuntimeMethods, doubleType, SpecialType.System_Double);
        RegisterFloatPredicates(builder.RuntimeMethods, singleType, SpecialType.System_Single);
        RegisterBitConverterMethods(builder.RuntimeMethods, bitConverterType);
        RegisterBitOperationsMethods(builder.RuntimeMethods, bitOperationsType);
        RegisterRuntimeFields(builder, mathType, mathFType, doubleType, singleType);
        RegisterRefusedMath(builder.RefusedMethods, mathType, doubleType, mathFType, singleType);

        return builder.Build(
            cudaType,
            spanType,
            readOnlySpanType,
            indexType,
            memoryExtensionsType,
            structLayoutType,
            fieldOffsetType,
            inlineArrayType,
            methodImplType);
    }

    private static (IAssemblySymbol? PackageAssembly, IAssemblySymbol? MemoryAssembly) FindKnownReferencedAssemblies(
        CSharpCompilation compilation)
    {
        IAssemblySymbol? packageAssembly = null;
        IAssemblySymbol? memoryAssembly = null;
        foreach (var assembly in compilation.SourceModule.ReferencedAssemblySymbols)
        {
            var name = assembly.Identity.Name;
            if (packageAssembly is null && string.Equals(name, PackageAssemblyName, StringComparison.Ordinal))
                packageAssembly = assembly;
            else if (memoryAssembly is null && string.Equals(name, MemoryAssemblyName, StringComparison.Ordinal))
                memoryAssembly = assembly;
            if (packageAssembly is not null && memoryAssembly is not null)
                break;
        }
        return (packageAssembly, memoryAssembly);
    }

    private static bool HasNamespace(INamespaceSymbol parent, string name) =>
        FindNamespace(parent, name) is not null;

    private static bool HasDirectTypeMembers(INamespaceSymbol globalNamespace, string root, string child)
    {
        var rootNs = FindNamespace(globalNamespace, root);
        if (rootNs is null)
            return false;
        var childNs = FindNamespace(rootNs, child);
        return childNs is not null && !childNs.GetTypeMembers().IsDefaultOrEmpty;
    }

    private static INamespaceSymbol? FindNamespace(INamespaceSymbol parent, string name)
    {
        foreach (var member in parent.GetMembers(name))
        {
            if (member is INamespaceSymbol ns)
                return ns;
        }
        return null;
    }

    private static bool ContainsReferencedAssembly(CSharpCompilation compilation, IAssemblySymbol target)
    {
        foreach (var assembly in compilation.SourceModule.ReferencedAssemblySymbols)
        {
            if (SymbolEqualityComparer.Default.Equals(assembly, target))
                return true;
        }
        return false;
    }

    private static RefusedMathEntry[] CreateRefusedMathEntries()
    {
        (string Name, string Function, string[] Parameters)[] specs =
        [
            ("Acos", "acos", ["x"]), ("Acosh", "acosh", ["x"]), ("Asin", "asin", ["x"]), ("Asinh", "asinh", ["x"]),
            ("Atan", "atan", ["x"]), ("Atan2", "atan2", ["y", "x"]), ("Atanh", "atanh", ["x"]), ("Cbrt", "cbrt", ["x"]),
            ("Cos", "cos", ["x"]), ("Cosh", "cosh", ["x"]), ("Exp", "exp", ["x"]), ("Log", "log", ["x"]),
            ("Log10", "log10", ["x"]), ("Log2", "log2", ["x"]), ("Pow", "pow", ["x", "y"]), ("Sin", "sin", ["x"]),
            ("Sinh", "sinh", ["x"]), ("Tan", "tan", ["x"]), ("Tanh", "tanh", ["x"])
        ];
        var entries = new RefusedMathEntry[specs.Length];
        var index = 0;
        foreach (var (name, function, parameters) in specs)
        {
            var doubleAdvice = DeclareExternal("double", function, parameters);
            var floatAdvice = DeclareExternal("float", function + "f", parameters);
            entries[index++] = new RefusedMathEntry(
                name,
                parameters.Length,
                new CudaRefusedMethod($"Math.{name}", NoSource, doubleAdvice),
                new CudaRefusedMethod($"double.{name}", NoSource, doubleAdvice),
                new CudaRefusedMethod($"MathF.{name}", NoSource, floatAdvice),
                new CudaRefusedMethod($"float.{name}", NoSource, floatAdvice));
        }
        return entries;
    }

    private static string DeclareExternal(string type, string function, string[] parameterNames)
    {
        var formatted = new string[parameterNames.Length];
        var index = 0;
        foreach (var parameterName in parameterNames)
            formatted[index++] = $"{type} {parameterName}";
        var parameters = string.Join(", ", formatted);
        return $"To use CUDA's function, declare '{function}' with [CudaExternal] and call that, as in " +
            $"'[CudaExternal] static {type} {function}({parameters}) => throw new System.NotSupportedException();'";
    }

    private static void RegisterPackageAttributes(SnapshotBuilder builder)
    {
        foreach (var metadataName in PackageAttributeNames)
        {
            if (builder.ResolvePackageType(metadataName) is { } type)
                builder.PackageAttributes[metadataName] = type;
        }
    }

    // .NET has no C# source for these, and CUDA's functions of the same names can differ in the last digits.
    private static void RegisterRefusedMath(
        Dictionary<IMethodSymbol, CudaRefusedMethod> refusedMethods,
        INamedTypeSymbol? mathType,
        INamedTypeSymbol? doubleType,
        INamedTypeSymbol? mathFType,
        INamedTypeSymbol? singleType)
    {
        foreach (var entry in RefusedMathEntries)
        {
            AddRefused(refusedMethods, mathType, entry.Name, SpecialType.System_Double, entry.ParameterCount, entry.MathRefused);
            AddRefused(refusedMethods, doubleType, entry.Name, SpecialType.System_Double, entry.ParameterCount, entry.DoubleRefused);
            AddRefused(refusedMethods, mathFType, entry.Name, SpecialType.System_Single, entry.ParameterCount, entry.MathFRefused);
            AddRefused(refusedMethods, singleType, entry.Name, SpecialType.System_Single, entry.ParameterCount, entry.SingleRefused);
        }
    }

    private static void AddRefused(
        Dictionary<IMethodSymbol, CudaRefusedMethod> refusedMethods,
        INamedTypeSymbol? type,
        string methodName,
        SpecialType parameterType,
        int parameterCount,
        CudaRefusedMethod refused)
    {
        var method = parameterCount == 1
            ? ResolveMethod(type, methodName, parameterType)
            : ResolveMethod(type, methodName, parameterType, parameterType);
        if (method is not null)
            refusedMethods[method.OriginalDefinition] = refused;
    }

    private static void RegisterMathMethods(Dictionary<IMethodSymbol, string> runtimeMethods, INamedTypeSymbol? mathType)
    {
        if (mathType is null)
            return;
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Abs", 1, MapMathAbs);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Sign", 1, MapMathSign);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Min", 2, MapMathMin);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Max", 2, MapMathMax);
        RegisterSameTypeOverloads(runtimeMethods, mathType, "Clamp", 3, MapMathClamp);
        AddRuntime(runtimeMethods, mathType, "Ceiling", "ceil", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "CopySign", "copysign", SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Floor", "floor", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "FusedMultiplyAdd", "fma", SpecialType.System_Double, SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "IEEERemainder", "csharp2cuda_net_f64_ieee_remainder", SpecialType.System_Double, SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "ILogB", "csharp2cuda_net_f64_ilogb", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Round", "nearbyint", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "ScaleB", "csharp2cuda_net_f64_scale_b", SpecialType.System_Double, SpecialType.System_Int32);
        AddRuntime(runtimeMethods, mathType, "Sqrt", "sqrt", SpecialType.System_Double);
        AddRuntime(runtimeMethods, mathType, "Truncate", "trunc", SpecialType.System_Double);
    }

    private static void RegisterMathFMethods(Dictionary<IMethodSymbol, string> runtimeMethods, INamedTypeSymbol? mathFType)
    {
        if (mathFType is null)
            return;
        AddRuntime(runtimeMethods, mathFType, "Abs", "fabsf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Ceiling", "ceilf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "CopySign", "copysignf", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Floor", "floorf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "FusedMultiplyAdd", "fmaf", SpecialType.System_Single, SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "IEEERemainder", "csharp2cuda_net_f32_ieee_remainder", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "ILogB", "csharp2cuda_net_f32_ilogb", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Max", "csharp2cuda_f32_maximum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Min", "csharp2cuda_f32_minimum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Round", "nearbyintf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "ScaleB", "csharp2cuda_net_f32_scale_b", SpecialType.System_Single, SpecialType.System_Int32);
        AddRuntime(runtimeMethods, mathFType, "Sign", "csharp2cuda_f32_sign", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Sqrt", "sqrtf", SpecialType.System_Single);
        AddRuntime(runtimeMethods, mathFType, "Truncate", "truncf", SpecialType.System_Single);
    }

    private static void RegisterFloatPredicates(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol? type,
        SpecialType specialType)
    {
        if (type is null)
            return;
        AddRuntime(runtimeMethods, type, "IsFinite", "isfinite", specialType);
        AddRuntime(runtimeMethods, type, "IsInfinity", "isinf", specialType);
        AddRuntime(runtimeMethods, type, "IsNaN", "isnan", specialType);
    }

    private static void RegisterBitConverterMethods(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol? bitConverterType)
    {
        if (bitConverterType is null)
            return;
        AddRuntime(runtimeMethods, bitConverterType, "DoubleToInt64Bits", "__double_as_longlong", SpecialType.System_Double);
        AddRuntime(runtimeMethods, bitConverterType, "Int64BitsToDouble", "__longlong_as_double", SpecialType.System_Int64);
        AddRuntime(runtimeMethods, bitConverterType, "SingleToInt32Bits", "__float_as_int", SpecialType.System_Single);
        AddRuntime(runtimeMethods, bitConverterType, "Int32BitsToSingle", "__int_as_float", SpecialType.System_Int32);
        AddRuntime(runtimeMethods, bitConverterType, "SingleToUInt32Bits", "__float_as_uint", SpecialType.System_Single);
        AddRuntime(runtimeMethods, bitConverterType, "UInt32BitsToSingle", "__uint_as_float", SpecialType.System_UInt32);
    }

    private static void RegisterBitOperationsMethods(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol? bitOperationsType)
    {
        if (bitOperationsType is null)
            return;
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "LeadingZeroCount", 1, MapLeadingZeroCount);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "PopCount", 1, MapPopCount);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "TrailingZeroCount", 1, MapTrailingZeroCount);
        RegisterRotateOverloads(runtimeMethods, bitOperationsType, "RotateLeft", "csharp2cuda_u32_rotate_left", "csharp2cuda_u64_rotate_left");
        RegisterRotateOverloads(runtimeMethods, bitOperationsType, "RotateRight", "csharp2cuda_u32_rotate_right", "csharp2cuda_u64_rotate_right");
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "Log2", 1, MapLog2);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "IsPow2", 1, MapIsPow2);
        RegisterSameTypeOverloads(runtimeMethods, bitOperationsType, "RoundUpToPowerOf2", 1, MapRoundUpToPowerOf2);
    }

    private static void RegisterRuntimeFields(
        SnapshotBuilder builder,
        INamedTypeSymbol? mathType,
        INamedTypeSymbol? mathFType,
        INamedTypeSymbol? doubleType,
        INamedTypeSymbol? singleType)
    {
        var fieldMap = builder.RuntimeFields;
        AddRuntimeField(fieldMap, mathType, "E");
        AddRuntimeField(fieldMap, mathType, "PI");
        AddRuntimeField(fieldMap, mathType, "Tau");
        AddRuntimeField(fieldMap, mathFType, "E");
        AddRuntimeField(fieldMap, mathFType, "PI");
        AddRuntimeField(fieldMap, mathFType, "Tau");
        foreach (var name in FloatConstantNames)
        {
            AddRuntimeField(fieldMap, doubleType, name);
            AddRuntimeField(fieldMap, singleType, name);
        }
        foreach (var typeName in IntegralBoundTypeNames)
        {
            var boundType = builder.ResolveCoreType(typeName);
            AddRuntimeField(fieldMap, boundType, "MinValue");
            AddRuntimeField(fieldMap, boundType, "MaxValue");
        }
    }

    private static string? MapMathAbs(SpecialType type) => type switch
    {
        SpecialType.System_Double => "fabs",
        SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64 =>
            "csharp2cuda_integral_abs",
        _ => null
    };

    private static string? MapMathSign(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_sign",
        SpecialType.System_Single => "csharp2cuda_f32_sign",
        SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 or SpecialType.System_Int64 =>
            "csharp2cuda_integral_sign",
        _ => null
    };

    private static string? MapMathMin(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_minimum",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_minimum",
        _ => null
    };

    private static string? MapMathMax(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_maximum",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_maximum",
        _ => null
    };

    private static string? MapMathClamp(SpecialType type) => type switch
    {
        SpecialType.System_Double => "csharp2cuda_f64_clamp",
        SpecialType.System_Single => "csharp2cuda_f32_clamp",
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 =>
            "csharp2cuda_integral_clamp",
        _ => null
    };

    private static string? MapLeadingZeroCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "__clz",
        SpecialType.System_UInt64 => "__clzll",
        _ => null
    };

    private static string? MapPopCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "__popc",
        SpecialType.System_UInt64 => "__popcll",
        _ => null
    };

    private static string? MapTrailingZeroCount(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_trailing_zero_count",
        SpecialType.System_UInt64 => "csharp2cuda_u64_trailing_zero_count",
        _ => null
    };

    private static string? MapLog2(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_log2",
        SpecialType.System_UInt64 => "csharp2cuda_u64_log2",
        _ => null
    };

    private static string? MapIsPow2(SpecialType type) => type switch
    {
        SpecialType.System_Int32 or SpecialType.System_Int64 or
        SpecialType.System_UInt32 or SpecialType.System_UInt64 => "csharp2cuda_is_pow2",
        _ => null
    };

    private static string? MapRoundUpToPowerOf2(SpecialType type) => type switch
    {
        SpecialType.System_UInt32 => "csharp2cuda_u32_round_up_to_power_of_two",
        SpecialType.System_UInt64 => "csharp2cuda_u64_round_up_to_power_of_two",
        _ => null
    };

    private static void RegisterSameTypeOverloads(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string name,
        int parameterCount,
        Func<SpecialType, string?> mapEmittedName)
    {
        var seenTypes = 0UL;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != parameterCount)
            {
                continue;
            }
            var firstType = method.Parameters[0].Type.SpecialType;
            if (!AllParametersMatch(method, firstType))
                continue;
            var emittedName = mapEmittedName(firstType);
            if (emittedName is null)
                continue;
            var bit = 1UL << (int)firstType;
            if ((seenTypes & bit) != 0)
                throw CreateDuplicateOverloadException(type, name);
            seenTypes |= bit;
            runtimeMethods[method.OriginalDefinition] = emittedName;
        }
    }

    private static void RegisterRotateOverloads(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string name,
        string u32EmittedName,
        string u64EmittedName)
    {
        var seenU32 = false;
        var seenU64 = false;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 2 ||
                method.Parameters[1].Type.SpecialType != SpecialType.System_Int32)
            {
                continue;
            }
            var firstType = method.Parameters[0].Type.SpecialType;
            if (firstType == SpecialType.System_UInt32)
            {
                if (seenU32)
                    throw CreateDuplicateOverloadException(type, name);
                seenU32 = true;
                runtimeMethods[method.OriginalDefinition] = u32EmittedName;
            }
            else if (firstType == SpecialType.System_UInt64)
            {
                if (seenU64)
                    throw CreateDuplicateOverloadException(type, name);
                seenU64 = true;
                runtimeMethods[method.OriginalDefinition] = u64EmittedName;
            }
        }
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0)
    {
        if (ResolveMethod(type, methodName, parameter0) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0,
        SpecialType parameter1)
    {
        if (ResolveMethod(type, methodName, parameter0, parameter1) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntime(
        Dictionary<IMethodSymbol, string> runtimeMethods,
        INamedTypeSymbol type,
        string methodName,
        string emittedName,
        SpecialType parameter0,
        SpecialType parameter1,
        SpecialType parameter2)
    {
        if (ResolveMethod(type, methodName, parameter0, parameter1, parameter2) is { } method)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private static void AddRuntimeField(
        Dictionary<IFieldSymbol, string?> runtimeFields,
        INamedTypeSymbol? type,
        string fieldName)
    {
        if (type is null)
            return;
        IFieldSymbol? field = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(fieldName))
        {
            if (member is not IFieldSymbol { IsStatic: true } candidate)
                continue;
            matchCount++;
            if (matchCount > 1)
                throw new InvalidOperationException($"More than one static field '{fieldName}' found on '{type.ToDisplayString()}'.");
            field = candidate;
        }
        if (field is { HasConstantValue: true })
            runtimeFields[field.OriginalDefinition] = null;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol? type,
        string name,
        SpecialType parameter0)
    {
        if (type is null)
            return null;
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 1 ||
                method.Parameters[0].Type.SpecialType != parameter0)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol? type,
        string name,
        SpecialType parameter0,
        SpecialType parameter1)
    {
        if (type is null)
            return null;
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 2 ||
                method.Parameters[0].Type.SpecialType != parameter0 ||
                method.Parameters[1].Type.SpecialType != parameter1)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol? type,
        string name,
        SpecialType parameter0,
        SpecialType parameter1,
        SpecialType parameter2)
    {
        if (type is null)
            return null;
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in type.GetMembers(name))
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != 3 ||
                method.Parameters[0].Type.SpecialType != parameter0 ||
                method.Parameters[1].Type.SpecialType != parameter1 ||
                method.Parameters[2].Type.SpecialType != parameter2)
            {
                continue;
            }
            matchCount++;
            if (matchCount > 1)
                throw CreateDuplicateOverloadException(type, name);
            match = method;
        }
        return match;
    }

    private static bool AllParametersMatch(IMethodSymbol method, SpecialType expectedType)
    {
        foreach (var parameter in method.Parameters)
        {
            if (parameter.Type.SpecialType != expectedType)
                return false;
        }
        return true;
    }

    private static InvalidOperationException CreateDuplicateOverloadException(INamedTypeSymbol type, string name) =>
        new($"More than one matching overload found for '{type.ToDisplayString()}.{name}'.");

    private static bool MatchesAttributeFullName(ITypeSymbol type, string shortName, string metadataName) =>
        string.Equals(type.MetadataName, shortName, StringComparison.Ordinal) &&
        CudaFunctionQualifiers.MatchesFullName(type, metadataName);

    private static bool IsFunctionsLayoutAttribute(string metadataName) =>
        string.Equals(metadataName, CudaEmissionPlan.FunctionsAlignAttributeName, StringComparison.Ordinal) ||
        string.Equals(metadataName, CudaEmissionPlan.FunctionsNoUniqueAddressAttributeName, StringComparison.Ordinal) ||
        string.Equals(metadataName, CudaEmissionPlan.FunctionsTemplateArgumentAttributeName, StringComparison.Ordinal);

    private static bool IsType(ITypeSymbol? candidate, INamedTypeSymbol? expected) =>
        candidate is INamedTypeSymbol named &&
        expected is not null &&
        SymbolEqualityComparer.Default.Equals(named.OriginalDefinition, expected);

    private static AttributeData? GetExactAttribute(
        ISymbol symbol,
        INamedTypeSymbol? expected)
    {
        if (expected is null)
            return null;
        var attributes = symbol.GetAttributes();
        foreach (var attribute in attributes)
        {
            if (IsType(attribute.AttributeClass, expected))
                return attribute;
        }
        return null;
    }

    private readonly record struct RefusedMathEntry(
        string Name,
        int ParameterCount,
        CudaRefusedMethod MathRefused,
        CudaRefusedMethod DoubleRefused,
        CudaRefusedMethod MathFRefused,
        CudaRefusedMethod SingleRefused);

    private sealed class CoreLibCacheEntry
    {
        private readonly ConditionalWeakTable<IAssemblySymbol, CatalogSnapshot> byPackageAssembly = new();
        private CatalogSnapshot? withoutPackage;

        public bool TryGet(IAssemblySymbol? packageAssembly, [NotNullWhen(true)] out CatalogSnapshot? snapshot)
        {
            if (packageAssembly is null)
            {
                snapshot = Volatile.Read(ref withoutPackage);
                return snapshot is not null;
            }
            return byPackageAssembly.TryGetValue(packageAssembly, out snapshot);
        }

        public void TryStore(IAssemblySymbol? packageAssembly, CatalogSnapshot snapshot)
        {
            if (packageAssembly is null)
            {
                Interlocked.CompareExchange(ref withoutPackage, snapshot, null);
                return;
            }
            byPackageAssembly.TryAdd(packageAssembly, snapshot);
        }
    }

    private sealed class CatalogSnapshot
    {
        public required INamedTypeSymbol? CudaType { get; init; }

        public required INamedTypeSymbol? SpanType { get; init; }

        public required INamedTypeSymbol? ReadOnlySpanType { get; init; }

        public required INamedTypeSymbol? IndexType { get; init; }

        public required INamedTypeSymbol? MemoryExtensionsType { get; init; }

        public required INamedTypeSymbol? StructLayoutAttributeType { get; init; }

        public required INamedTypeSymbol? FieldOffsetAttributeType { get; init; }

        public required INamedTypeSymbol? InlineArrayStructAttributeType { get; init; }

        public required INamedTypeSymbol? MethodImplAttributeType { get; init; }

        public required Dictionary<IMethodSymbol, string> RuntimeMethods { get; init; }

        public required Dictionary<IMethodSymbol, CudaRefusedMethod> RefusedMethods { get; init; }

        public required Dictionary<IFieldSymbol, string?> RuntimeFields { get; init; }

        public required Dictionary<string, INamedTypeSymbol> PackageAttributes { get; init; }

        public required IAssemblySymbol? MemoryAssembly { get; init; }

        public required ImmutableArray<IAssemblySymbol> ExtraAssemblies { get; init; }

        public required int ReferencedAssemblyCount { get; init; }

        public required bool HasUnresolvedType { get; init; }

        public required bool IsCacheable { get; init; }

        public bool MatchesCompilation(CSharpCompilation compilation, IAssemblySymbol? memoryAssembly)
        {
            if (MemoryAssembly is not null &&
                !SymbolEqualityComparer.Default.Equals(MemoryAssembly, memoryAssembly) &&
                !ContainsReferencedAssembly(compilation, MemoryAssembly))
            {
                return false;
            }
            if (MemoryExtensionsType is null && memoryAssembly is not null)
                return false;
            foreach (var extraAssembly in ExtraAssemblies)
            {
                if (!ContainsReferencedAssembly(compilation, extraAssembly))
                    return false;
            }
            return !HasUnresolvedType ||
                compilation.SourceModule.ReferencedAssemblySymbols.Length == ReferencedAssemblyCount;
        }
    }

    private sealed class SnapshotBuilder(
        CSharpCompilation compilation,
        IAssemblySymbol sourceAssembly,
        IAssemblySymbol? coreLib,
        IAssemblySymbol? packageAssembly,
        IAssemblySymbol? memoryAssembly,
        bool sourceHasSystem)
    {
        private List<IAssemblySymbol>? extraAssemblies;
        private bool usedMemoryAssembly;
        private bool hasSourceSymbol;
        private bool hasUnresolvedType;

        public Dictionary<IMethodSymbol, string> RuntimeMethods { get; } =
            new(112, SymbolEqualityComparer.Default);

        public Dictionary<IMethodSymbol, CudaRefusedMethod> RefusedMethods { get; } =
            new(96, SymbolEqualityComparer.Default);

        public Dictionary<IFieldSymbol, string?> RuntimeFields { get; } =
            new(48, SymbolEqualityComparer.Default);

        public Dictionary<string, INamedTypeSymbol> PackageAttributes { get; } =
            new(24, StringComparer.Ordinal);

        public INamedTypeSymbol? ResolveCoreType(string metadataName) =>
            ResolveCoreType(metadataName, fallbackAssembly: null);

        public INamedTypeSymbol? ResolveMemoryExtensionsType() =>
            ResolveCoreType("System.MemoryExtensions", memoryAssembly);

        public INamedTypeSymbol? ResolvePackageType(string metadataName)
        {
            var type = packageAssembly?.GetTypeByMetadataName(metadataName)
                ?? compilation.GetTypeByMetadataName(metadataName);
            RecordResolvedType(type);
            return type;
        }

        public CatalogSnapshot Build(
            INamedTypeSymbol? cudaType,
            INamedTypeSymbol? spanType,
            INamedTypeSymbol? readOnlySpanType,
            INamedTypeSymbol? indexType,
            INamedTypeSymbol? memoryExtensionsType,
            INamedTypeSymbol? structLayoutAttributeType,
            INamedTypeSymbol? fieldOffsetAttributeType,
            INamedTypeSymbol? inlineArrayStructAttributeType,
            INamedTypeSymbol? methodImplAttributeType)
        {
            return new CatalogSnapshot
            {
                CudaType = cudaType,
                SpanType = spanType,
                ReadOnlySpanType = readOnlySpanType,
                IndexType = indexType,
                MemoryExtensionsType = memoryExtensionsType,
                StructLayoutAttributeType = structLayoutAttributeType,
                FieldOffsetAttributeType = fieldOffsetAttributeType,
                InlineArrayStructAttributeType = inlineArrayStructAttributeType,
                MethodImplAttributeType = methodImplAttributeType,
                RuntimeMethods = RuntimeMethods,
                RefusedMethods = RefusedMethods,
                RuntimeFields = RuntimeFields,
                PackageAttributes = PackageAttributes,
                MemoryAssembly = usedMemoryAssembly ? memoryAssembly : null,
                ExtraAssemblies = extraAssemblies is null ? [] : [.. extraAssemblies],
                ReferencedAssemblyCount = compilation.SourceModule.ReferencedAssemblySymbols.Length,
                HasUnresolvedType = hasUnresolvedType,
                IsCacheable = !hasSourceSymbol
            };
        }

        private INamedTypeSymbol? ResolveCoreType(string metadataName, IAssemblySymbol? fallbackAssembly)
        {
            INamedTypeSymbol? type = null;
            if (sourceHasSystem)
                type = compilation.Assembly.GetTypeByMetadataName(metadataName);
            type ??= coreLib?.GetTypeByMetadataName(metadataName);
            type ??= fallbackAssembly?.GetTypeByMetadataName(metadataName);
            type ??= compilation.GetTypeByMetadataName(metadataName);
            RecordResolvedType(type);
            return type;
        }

        private void RecordResolvedType(INamedTypeSymbol? type)
        {
            if (type is null)
            {
                hasUnresolvedType = true;
                return;
            }
            var assembly = type.ContainingAssembly;
            if (assembly is null || SymbolEqualityComparer.Default.Equals(assembly, sourceAssembly))
            {
                hasSourceSymbol = true;
                return;
            }
            if (SymbolEqualityComparer.Default.Equals(assembly, coreLib) ||
                SymbolEqualityComparer.Default.Equals(assembly, packageAssembly))
            {
                return;
            }
            if (SymbolEqualityComparer.Default.Equals(assembly, memoryAssembly))
            {
                usedMemoryAssembly = true;
                return;
            }
            extraAssemblies ??= [];
            foreach (ref readonly var existing in CollectionsMarshal.AsSpan(extraAssemblies))
            {
                if (SymbolEqualityComparer.Default.Equals(existing, assembly))
                    return;
            }
            extraAssemblies.Add(assembly);
        }
    }

    private sealed class SymbolStringKeyComparer : IEqualityComparer<(ISymbol Symbol, string MetadataName)>
    {
        public static readonly SymbolStringKeyComparer Instance = new();

        public bool Equals(
            (ISymbol Symbol, string MetadataName) x,
            (ISymbol Symbol, string MetadataName) y) =>
            SymbolEqualityComparer.Default.Equals(x.Symbol, y.Symbol) &&
            string.Equals(x.MetadataName, y.MetadataName, StringComparison.Ordinal);

        public int GetHashCode((ISymbol Symbol, string MetadataName) obj) =>
            HashCode.Combine(
                SymbolEqualityComparer.Default.GetHashCode(obj.Symbol),
                StringComparer.Ordinal.GetHashCode(obj.MetadataName));
    }
}
