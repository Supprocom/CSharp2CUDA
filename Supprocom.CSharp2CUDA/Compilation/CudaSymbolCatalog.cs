using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaSymbolCatalog
{
    private static readonly (string Name, string Function, string[] Parameters)[] RefusedMathEntries =
    [
        ("Acos", "acos", ["x"]), ("Acosh", "acosh", ["x"]), ("Asin", "asin", ["x"]), ("Asinh", "asinh", ["x"]),
        ("Atan", "atan", ["x"]), ("Atan2", "atan2", ["y", "x"]), ("Atanh", "atanh", ["x"]), ("Cbrt", "cbrt", ["x"]),
        ("Cos", "cos", ["x"]), ("Cosh", "cosh", ["x"]), ("Exp", "exp", ["x"]), ("Log", "log", ["x"]),
        ("Log10", "log10", ["x"]), ("Log2", "log2", ["x"]), ("Pow", "pow", ["x", "y"]), ("Sin", "sin", ["x"]),
        ("Sinh", "sinh", ["x"]), ("Tan", "tan", ["x"]), ("Tanh", "tanh", ["x"])
    ];

    private static readonly SpecialType[] SignedMathTypes =
    [
        SpecialType.System_SByte,
        SpecialType.System_Int16,
        SpecialType.System_Int32,
        SpecialType.System_Int64
    ];

    private static readonly SpecialType[] IntegralMathTypes =
    [
        SpecialType.System_SByte,
        SpecialType.System_Byte,
        SpecialType.System_Int16,
        SpecialType.System_UInt16,
        SpecialType.System_Int32,
        SpecialType.System_UInt32,
        SpecialType.System_Int64,
        SpecialType.System_UInt64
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

    private const string PackageAssemblyName = "Supprocom.CSharp2CUDA";
    private readonly Dictionary<IMethodSymbol, string> runtimeMethods =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IMethodSymbol, CudaRefusedMethod> refusedMethods =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<IFieldSymbol, string?> runtimeFields =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<string, INamedTypeSymbol> packageAttributes =
        new(StringComparer.Ordinal);
    private readonly Dictionary<(ISymbol Symbol, string MetadataName), AttributeData?> attributeCache =
        new(SymbolStringKeyComparer.Instance);

    public CudaSymbolCatalog(CSharpCompilation compilation)
    {
        CudaType = ResolvePackageType(compilation, "Supprocom.CSharp2CUDA.Cuda");
        CudaDimensionType = ResolvePackageType(
            compilation,
            "Supprocom.CSharp2CUDA.CudaDimension");
        CudaInt32Type = ResolvePackageType(compilation, "Supprocom.CSharp2CUDA.CudaInt32");
        SpanType = compilation.GetTypeByMetadataName("System.Span`1");
        ReadOnlySpanType = compilation.GetTypeByMetadataName("System.ReadOnlySpan`1");
        IndexType = compilation.GetTypeByMetadataName("System.Index");
        MemoryExtensionsType = compilation.GetTypeByMetadataName("System.MemoryExtensions");
        StructLayoutAttributeType = compilation.GetTypeByMetadataName(
            "System.Runtime.InteropServices.StructLayoutAttribute");
        FieldOffsetAttributeType = compilation.GetTypeByMetadataName(
            "System.Runtime.InteropServices.FieldOffsetAttribute");
        InlineArrayStructAttributeType = compilation.GetTypeByMetadataName(
            CudaEmissionPlan.InlineArrayStructAttributeName);
        MethodImplAttributeType = compilation.GetTypeByMetadataName(
            CudaEmissionPlan.MethodImplAttributeName);
        CudaLogMethod = ResolveMethod(
            CudaType,
            nameof(Cuda.Log),
            SpecialType.System_Double);

        RegisterPackageAttributes(compilation);

        RegisterSystemMathAbsThroughSystemMathFusedMultiplyAdd(compilation);
        RegisterDoubleMathExtended(compilation);
        RegisterDoubleMathRemaining(compilation);
        RegisterSystemMathTanhThroughSystemMathFTruncate(compilation);
        RegisterSystemMathAbsThroughSystemMathSign(compilation);
        RegisterSystemMathMinThroughSystemBitConverterInt64BitsToDouble(compilation);
        RegisterSystemBitConverterSingleToInt32BitsThroughSystemMathFTau(compilation);
        RegisterSystemDoublenameThroughSystemSinglename(compilation);
        RegistertypeNameMinValueThroughtypeNameMaxValue(compilation);
        RegisterRefusedMath(compilation);
    }

    private void RegisterPackageAttributes(CSharpCompilation compilation)
    {
        AddPackageAttribute(compilation, CudaEmissionPlan.ExternalAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.ExternalDeviceAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.InlineArrayAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.ConstantAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.ParameterAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.InlineHintAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.DeviceAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.GlobalAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.ReadOnlyAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.RestrictAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.LaunchBoundsAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.MaxRegistersAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.DeviceMemoryAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.ManagedAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.TileMemoryAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.NvPureAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.NvAbiAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.MmaThroughputAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.AsmAttributeName);
        AddPackageAttribute(compilation, CudaEmissionPlan.AsmOperandAttributeName);
    }

    // .NET has no C# source for these, and CUDA's functions of the same names can differ in the last digits.
    private void RegisterRefusedMath(CSharpCompilation compilation)
    {
        foreach (var (name, function, names) in RefusedMathEntries)
        {
            var cudaMethod = name is "Exp" or "Log" or "Pow" ? $"Write Cuda.{name} to use CUDA's function" : null;
            AddRefused(compilation, "System.Math", "Math", name, SpecialType.System_Double,
                names.Length, cudaMethod ?? DeclareExternal("double", function, names));
            AddRefused(compilation, "System.Double", "double", name, SpecialType.System_Double,
                names.Length, cudaMethod ?? DeclareExternal("double", function, names));
            AddRefused(compilation, "System.MathF", "MathF", name, SpecialType.System_Single,
                names.Length, DeclareExternal("float", function + "f", names));
            AddRefused(compilation, "System.Single", "float", name, SpecialType.System_Single,
                names.Length, DeclareExternal("float", function + "f", names));
        }
    }

    private const string NoSource =
        ".NET has no C# source for it, and CUDA's function differs from it in the last digits";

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

    private void AddRefused(
        CSharpCompilation compilation,
        string metadataType,
        string displayType,
        string methodName,
        SpecialType parameterType,
        int parameterCount,
        string advice)
    {
        var parameterTypes = new SpecialType[parameterCount];
        Array.Fill(parameterTypes, parameterType);
        if (ResolveMethod(compilation.GetTypeByMetadataName(metadataType), methodName, parameterTypes) is { } method)
            refusedMethods[method] = new CudaRefusedMethod($"{displayType}.{methodName}", NoSource, advice);
    }

    private void RegisterSystemMathAbsThroughSystemMathFusedMultiplyAdd(CSharpCompilation compilation)
    {
        AddRuntime(compilation, "System.Math", "Abs", "fabs", SpecialType.System_Double);
        AddRuntime(compilation, "System.Math", "Ceiling", "ceil", SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "Clamp",
            "csharp2cuda_f64_clamp",
            SpecialType.System_Double,
            SpecialType.System_Double,
            SpecialType.System_Double);
    }

    private void RegisterDoubleMathExtended(CSharpCompilation compilation)
    {
        AddRuntime(
            compilation,
            "System.Math",
            "CopySign",
            "copysign",
            SpecialType.System_Double,
            SpecialType.System_Double);
        AddRuntime(compilation, "System.Math", "Floor", "floor", SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "FusedMultiplyAdd",
            "fma",
            SpecialType.System_Double,
            SpecialType.System_Double,
            SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "IEEERemainder",
            "csharp2cuda_net_f64_ieee_remainder",
            SpecialType.System_Double,
            SpecialType.System_Double);
        AddRuntime(compilation, "System.Math", "ILogB", "csharp2cuda_net_f64_ilogb", SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "Max",
            "csharp2cuda_f64_maximum",
            SpecialType.System_Double,
            SpecialType.System_Double);
    }

    private void RegisterDoubleMathRemaining(CSharpCompilation compilation)
    {
        AddRuntime(compilation, "System.Math", "Round", "nearbyint", SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "Min",
            "csharp2cuda_f64_minimum",
            SpecialType.System_Double,
            SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Math",
            "ScaleB",
            "csharp2cuda_net_f64_scale_b",
            SpecialType.System_Double,
            SpecialType.System_Int32);
        AddRuntime(compilation, "System.Math", "Truncate", "trunc", SpecialType.System_Double);
        AddRuntime(compilation, "System.Math", "Sign", "csharp2cuda_f64_sign", SpecialType.System_Double);
        AddRuntime(compilation, "System.Math", "Sign", "csharp2cuda_f32_sign", SpecialType.System_Single);
        AddRuntime(compilation, "System.Math", "Sqrt", "sqrt", SpecialType.System_Double);
    }

    private void RegisterSystemMathTanhThroughSystemMathFTruncate(CSharpCompilation compilation)
    {
        AddRuntime(compilation, "System.MathF", "Abs", "fabsf", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Ceiling", "ceilf", SpecialType.System_Single);
        AddRuntime(compilation, "System.Math", "Clamp", "csharp2cuda_f32_clamp", SpecialType.System_Single, SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "CopySign", "copysignf", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Floor", "floorf", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "FusedMultiplyAdd", "fmaf", SpecialType.System_Single, SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "IEEERemainder", "csharp2cuda_net_f32_ieee_remainder", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "ILogB", "csharp2cuda_net_f32_ilogb", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Max", "csharp2cuda_f32_maximum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Min", "csharp2cuda_f32_minimum", SpecialType.System_Single, SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Round", "nearbyintf", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "ScaleB", "csharp2cuda_net_f32_scale_b", SpecialType.System_Single, SpecialType.System_Int32);
        AddRuntime(compilation, "System.MathF", "Sign", "csharp2cuda_f32_sign", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Sqrt", "sqrtf", SpecialType.System_Single);
        AddRuntime(compilation, "System.MathF", "Truncate", "truncf", SpecialType.System_Single);
    }

    private void RegisterSystemMathAbsThroughSystemMathSign(CSharpCompilation compilation)
    {
        foreach (var type in SignedMathTypes)
        {
            AddRuntime(compilation, "System.Math", "Abs", "csharp2cuda_integral_abs", type);
            AddRuntime(compilation, "System.Math", "Sign", "csharp2cuda_integral_sign", type);
        }
    }

    private void RegisterSystemMathMinThroughSystemBitConverterInt64BitsToDouble(CSharpCompilation compilation)
    {
        foreach (var type in IntegralMathTypes)
        {
            AddRuntime(compilation, "System.Math", "Min", "csharp2cuda_integral_minimum", type, type);
            AddRuntime(compilation, "System.Math", "Max", "csharp2cuda_integral_maximum", type, type);
            AddRuntime(
                compilation,
                "System.Math",
                "Clamp",
                "csharp2cuda_integral_clamp",
                type,
                type,
                type);
        }
        AddRuntime(compilation, "System.Double", "IsFinite", "isfinite", SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.Double",
            "IsInfinity",
            "isinf",
            SpecialType.System_Double);
        AddRuntime(compilation, "System.Double", "IsNaN", "isnan", SpecialType.System_Double);
        AddRuntime(compilation, "System.Single", "IsFinite", "isfinite", SpecialType.System_Single);
        AddRuntime(compilation, "System.Single", "IsInfinity", "isinf", SpecialType.System_Single);
        AddRuntime(compilation, "System.Single", "IsNaN", "isnan", SpecialType.System_Single);
        AddRuntime(
            compilation,
            "System.BitConverter",
            "DoubleToInt64Bits",
            "__double_as_longlong",
            SpecialType.System_Double);
        AddRuntime(
            compilation,
            "System.BitConverter",
            "Int64BitsToDouble",
            "__longlong_as_double",
            SpecialType.System_Int64);
    }

    private void RegisterSystemBitConverterSingleToInt32BitsThroughSystemMathFTau(CSharpCompilation compilation)
    {
        AddRuntime(
            compilation,
            "System.BitConverter",
            "SingleToInt32Bits",
            "__float_as_int",
            SpecialType.System_Single);
        AddRuntime(
            compilation,
            "System.BitConverter",
            "Int32BitsToSingle",
            "__int_as_float",
            SpecialType.System_Int32);
        AddRuntime(
            compilation,
            "System.BitConverter",
            "SingleToUInt32Bits",
            "__float_as_uint",
            SpecialType.System_Single);
        AddRuntime(
            compilation,
            "System.BitConverter",
            "UInt32BitsToSingle",
            "__uint_as_float",
            SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "LeadingZeroCount", "__clz", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "LeadingZeroCount", "__clzll", SpecialType.System_UInt64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "PopCount", "__popc", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "PopCount", "__popcll", SpecialType.System_UInt64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "TrailingZeroCount", "csharp2cuda_u32_trailing_zero_count", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "TrailingZeroCount", "csharp2cuda_u64_trailing_zero_count", SpecialType.System_UInt64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RotateLeft", "csharp2cuda_u32_rotate_left", SpecialType.System_UInt32, SpecialType.System_Int32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RotateLeft", "csharp2cuda_u64_rotate_left", SpecialType.System_UInt64, SpecialType.System_Int32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RotateRight", "csharp2cuda_u32_rotate_right", SpecialType.System_UInt32, SpecialType.System_Int32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RotateRight", "csharp2cuda_u64_rotate_right", SpecialType.System_UInt64, SpecialType.System_Int32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "Log2", "csharp2cuda_u32_log2", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "Log2", "csharp2cuda_u64_log2", SpecialType.System_UInt64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "IsPow2", "csharp2cuda_is_pow2", SpecialType.System_Int32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "IsPow2", "csharp2cuda_is_pow2", SpecialType.System_Int64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "IsPow2", "csharp2cuda_is_pow2", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "IsPow2", "csharp2cuda_is_pow2", SpecialType.System_UInt64);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RoundUpToPowerOf2", "csharp2cuda_u32_round_up_to_power_of_two", SpecialType.System_UInt32);
        AddRuntime(compilation, "System.Numerics.BitOperations", "RoundUpToPowerOf2", "csharp2cuda_u64_round_up_to_power_of_two", SpecialType.System_UInt64);
        AddRuntimeField(compilation, "System.Math", "E");
        AddRuntimeField(compilation, "System.Math", "PI");
        AddRuntimeField(compilation, "System.Math", "Tau");
        AddRuntimeField(compilation, "System.MathF", "E");
        AddRuntimeField(compilation, "System.MathF", "PI");
        AddRuntimeField(compilation, "System.MathF", "Tau");
    }

    private void RegisterSystemDoublenameThroughSystemSinglename(CSharpCompilation compilation)
    {
        foreach (var name in FloatConstantNames)
        {
            AddRuntimeField(compilation, "System.Double", name);
            AddRuntimeField(compilation, "System.Single", name);
        }
    }

    private void RegistertypeNameMinValueThroughtypeNameMaxValue(CSharpCompilation compilation)
    {
        foreach (var typeName in IntegralBoundTypeNames)
        {
            AddRuntimeField(compilation, typeName, "MinValue");
            AddRuntimeField(compilation, typeName, "MaxValue");
        }
    }

    public INamedTypeSymbol? CudaType { get; }

    public INamedTypeSymbol? CudaDimensionType { get; }

    public INamedTypeSymbol? CudaInt32Type { get; }

    public INamedTypeSymbol? SpanType { get; }

    public INamedTypeSymbol? ReadOnlySpanType { get; }

    public INamedTypeSymbol? IndexType { get; }

    public INamedTypeSymbol? MemoryExtensionsType { get; }

    public INamedTypeSymbol? StructLayoutAttributeType { get; }

    public INamedTypeSymbol? FieldOffsetAttributeType { get; }

    public INamedTypeSymbol? InlineArrayStructAttributeType { get; }

    public INamedTypeSymbol? MethodImplAttributeType { get; }

    public IMethodSymbol? CudaLogMethod { get; }

    public bool IsCudaType(ITypeSymbol? type) => IsType(type, CudaType);

    public bool IsCudaDimensionType(ITypeSymbol? type) =>
        IsType(type, CudaDimensionType);

    public bool IsCudaInt32Type(ITypeSymbol? type) => IsType(type, CudaInt32Type);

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
        AttributeData? resolved = null;
        if (IsFunctionsLayoutAttribute(metadataName))
            resolved = CudaFunctionQualifiers.TryGetAttributeByFullName(symbol, metadataName);
        else if (string.Equals(metadataName, CudaEmissionPlan.MethodImplAttributeName, StringComparison.Ordinal))
            resolved = GetExactAttribute(symbol, MethodImplAttributeType);
        else if (packageAttributes.TryGetValue(metadataName, out var attributeType))
            resolved = GetExactAttribute(symbol, attributeType);
        attributeCache[key] = resolved;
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

    private static bool MatchesAttributeFullName(ITypeSymbol type, string shortName, string metadataName) =>
        string.Equals(type.Name, shortName, StringComparison.Ordinal) &&
        string.Equals(type.ToDisplayString(), metadataName, StringComparison.Ordinal);

    private static bool IsFunctionsLayoutAttribute(string metadataName) =>
        string.Equals(metadataName, CudaEmissionPlan.FunctionsAlignAttributeName, StringComparison.Ordinal) ||
        string.Equals(metadataName, CudaEmissionPlan.FunctionsNoUniqueAddressAttributeName, StringComparison.Ordinal) ||
        string.Equals(metadataName, CudaEmissionPlan.FunctionsTemplateArgumentAttributeName, StringComparison.Ordinal);

    public AttributeData? GetStructLayoutAttribute(INamedTypeSymbol type) =>
        GetExactAttribute(type, StructLayoutAttributeType);

    public AttributeData? GetFieldOffsetAttribute(IFieldSymbol field) =>
        GetExactAttribute(field, FieldOffsetAttributeType);

    public AttributeData? GetInlineArrayStructAttribute(INamedTypeSymbol type) =>
        GetExactAttribute(type, InlineArrayStructAttributeType);

    private void AddRuntime(
        CSharpCompilation compilation,
        string metadataType,
        string methodName,
        string emittedName,
        params SpecialType[] parameterTypes)
    {
        var type = compilation.GetTypeByMetadataName(metadataType);
        var method = ResolveMethod(type, methodName, parameterTypes);
        if (method is not null)
            runtimeMethods[method.OriginalDefinition] = emittedName;
    }

    private void AddPackageAttribute(CSharpCompilation compilation, string metadataName)
    {
        if (ResolvePackageType(compilation, metadataName) is { } type)
            packageAttributes.Add(metadataName, type);
    }

    private void AddRuntimeField(
        CSharpCompilation compilation,
        string metadataType,
        string fieldName,
        string? emittedCode = null)
    {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var field = compilation.GetTypeByMetadataName(metadataType)?
            .GetMembers(fieldName)
            .OfType<IFieldSymbol>()
            .SingleOrDefault(static candidate => candidate.IsStatic);
#pragma warning restore HLQ005
        if (field is not null && (field.HasConstantValue || emittedCode is not null))
            runtimeFields[field.OriginalDefinition] = emittedCode;
    }

    private static IMethodSymbol? ResolveMethod(
        INamedTypeSymbol? type,
        string name,
        params SpecialType[] parameterTypes)
    {
        if (type is null)
            return null;
        var members = type.GetMembers(name);
        IMethodSymbol? match = null;
        var matchCount = 0;
        foreach (var member in members)
        {
            if (member is not IMethodSymbol { IsStatic: true, Arity: 0 } method ||
                method.Parameters.Length != parameterTypes.Length)
            {
                continue;
            }
            if (!MatchesParameterTypes(method, parameterTypes))
                continue;
            matchCount++;
            if (matchCount > 1)
                throw new InvalidOperationException($"More than one matching overload found for '{type.ToDisplayString()}.{name}'.");
            match = method;
        }
        return match;
    }

    private static bool MatchesParameterTypes(IMethodSymbol method, SpecialType[] parameterTypes)
    {
        var index = 0;
        foreach (var parameterType in parameterTypes)
        {
            if (method.Parameters[index++].Type.SpecialType != parameterType)
                return false;
        }
        return true;
    }

    private static INamedTypeSymbol? ResolvePackageType(
        CSharpCompilation compilation,
        string metadataName)
    {
        var assemblies = compilation.SourceModule.ReferencedAssemblySymbols;
        foreach (var assembly in assemblies)
        {
            if (string.Equals(assembly.Identity.Name, PackageAssemblyName, StringComparison.Ordinal))
                return assembly.GetTypeByMetadataName(metadataName);
        }
        return null;
    }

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
