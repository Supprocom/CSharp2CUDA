using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.FastPath;

internal enum FastPrimitiveKind
{
    None,
    Void,
    Bool,
    SByte,
    Byte,
    Short,
    UShort,
    Char,
    Int,
    UInt,
    Long,
    ULong,
    Float,
    Double,
    Struct,
    ReadOnlySpan,
    CudaUint3,
    CudaDim3
}

internal sealed record FastType(
    FastPrimitiveKind Kind,
    int PointerDepth = 0,
    string? StructName = null,
    bool IsReadOnlyPointee = false,
    FastType? ElementType = null)
{
    public static readonly FastType VoidType = new(FastPrimitiveKind.Void);
    public static readonly FastType BoolType = new(FastPrimitiveKind.Bool);
    public static readonly FastType SByteType = new(FastPrimitiveKind.SByte);
    public static readonly FastType ByteType = new(FastPrimitiveKind.Byte);
    public static readonly FastType ShortType = new(FastPrimitiveKind.Short);
    public static readonly FastType UShortType = new(FastPrimitiveKind.UShort);
    public static readonly FastType CharType = new(FastPrimitiveKind.Char);
    public static readonly FastType IntType = new(FastPrimitiveKind.Int);
    public static readonly FastType UIntType = new(FastPrimitiveKind.UInt);
    public static readonly FastType LongType = new(FastPrimitiveKind.Long);
    public static readonly FastType ULongType = new(FastPrimitiveKind.ULong);
    public static readonly FastType FloatType = new(FastPrimitiveKind.Float);
    public static readonly FastType DoubleType = new(FastPrimitiveKind.Double);
    public static readonly FastType CudaUint3Type = new(FastPrimitiveKind.CudaUint3);
    public static readonly FastType CudaDim3Type = new(FastPrimitiveKind.CudaDim3);

    public bool IsPointer => PointerDepth > 0;

    public bool IsReadOnlySpan => PointerDepth == 0 && Kind == FastPrimitiveKind.ReadOnlySpan;

    public bool IsStruct => PointerDepth == 0 && Kind == FastPrimitiveKind.Struct;

    public bool IsSignedInteger => PointerDepth == 0 &&
        Kind is FastPrimitiveKind.SByte or FastPrimitiveKind.Short or FastPrimitiveKind.Int or FastPrimitiveKind.Long;

    public bool IsUnsignedInteger => PointerDepth == 0 &&
        Kind is FastPrimitiveKind.Byte or FastPrimitiveKind.UShort or FastPrimitiveKind.Char or FastPrimitiveKind.UInt or FastPrimitiveKind.ULong;

    public bool IsInteger => IsSignedInteger || IsUnsignedInteger;

    public bool IsFloatingPoint => PointerDepth == 0 &&
        Kind is FastPrimitiveKind.Float or FastPrimitiveKind.Double;

    public bool IsNumeric => IsInteger || IsFloatingPoint;

    public FastType Dereference() =>
        PointerDepth > 0
            ? this with { PointerDepth = PointerDepth - 1, IsReadOnlyPointee = PointerDepth > 1 && IsReadOnlyPointee }
            : throw new InvalidOperationException("Cannot dereference non-pointer FastType.");

    public FastType MakePointer(bool isReadOnlyPointee = false) =>
        this with { PointerDepth = PointerDepth + 1, IsReadOnlyPointee = isReadOnlyPointee || IsReadOnlyPointee };

    public string FormatCudaType()
    {
        if (IsReadOnlySpan && ElementType is not null)
            return $"csharp2cuda_readonly_array_view<{ElementType.FormatCudaType()}>";

        var baseName = Kind switch
        {
            FastPrimitiveKind.Void => "void",
            FastPrimitiveKind.Bool => "bool",
            FastPrimitiveKind.SByte => "signed char",
            FastPrimitiveKind.Byte => "unsigned char",
            FastPrimitiveKind.Short => "short",
            FastPrimitiveKind.UShort or FastPrimitiveKind.Char => "unsigned short",
            FastPrimitiveKind.Int => "int",
            FastPrimitiveKind.UInt => "unsigned int",
            FastPrimitiveKind.Long => "long long",
            FastPrimitiveKind.ULong => "unsigned long long",
            FastPrimitiveKind.Float => "float",
            FastPrimitiveKind.Double => "double",
            FastPrimitiveKind.Struct => StructName ?? string.Empty,
            FastPrimitiveKind.CudaUint3 => "uint3",
            FastPrimitiveKind.CudaDim3 => "dim3",
            _ => string.Empty
        };

        if (PointerDepth == 0)
            return baseName;
        if (PointerDepth == 1)
            return IsReadOnlyPointee ? $"const {baseName}*" : $"{baseName}*";
        if (PointerDepth == 2)
            return IsReadOnlyPointee ? $"const {baseName}* const*" : $"{baseName}**";
        var stars = new string('*', PointerDepth);
        return IsReadOnlyPointee ? $"const {baseName}{stars}" : $"{baseName}{stars}";
    }
}

internal sealed record FastFieldSymbol(
    string Name,
    FastType Type,
    int Line);

internal sealed record FastStructSymbol(
    string Name,
    string EmittedName,
    FastFieldSymbol[] Fields,
    Dictionary<string, FastFieldSymbol> FieldsByName,
    FastStructDecl Declaration,
    string FilePath);

internal sealed record FastParamSymbol(
    string Name,
    FastType Type,
    FastParamRefKind RefKind,
    bool IsReadOnly,
    bool IsRestrict,
    int Ordinal);

internal sealed class FastMethodSymbol(
    string name,
    string emittedName,
    CudaFunctionKind kind,
    bool isExternal,
    bool emitsDeclaration,
    bool externC,
    bool isPure,
    FastType returnType,
    FastParamSymbol[] parameters,
    FastMethodDecl declaration,
    string filePath,
    string? launchBounds,
    int? maxRegisters,
    bool forceInline,
    bool noInline)
{
    public string Name { get; } = name;

    public string EmittedName { get; } = emittedName;

    public CudaFunctionKind Kind { get; } = kind;

    public bool IsExternal { get; } = isExternal;

    public bool EmitsDeclaration { get; } = emitsDeclaration;

    public bool ExternC { get; } = externC;

    public bool IsPure { get; set; } = isPure;

    public FastType ReturnType { get; } = returnType;

    public FastParamSymbol[] Parameters { get; } = parameters;

    public FastMethodDecl Declaration { get; } = declaration;

    public string FilePath { get; } = filePath;

    public string? LaunchBounds { get; } = launchBounds;

    public int? MaxRegisters { get; } = maxRegisters;

    public bool ForceInline { get; } = forceInline;

    public bool NoInline { get; } = noInline;
}

internal sealed class FastModulePlan(
    FastCompilationUnit[] units,
    FastStructSymbol[] orderedStructs,
    Dictionary<string, FastStructSymbol> structsByName,
    FastMethodSymbol[] orderedFunctions,
    FastMethodSymbol[] orderedPrototypes,
    Dictionary<string, FastMethodSymbol> functionsByName,
    HashSet<string> overloadedNames,
    ImmutableArray<CudaEntryPoint> entryPoints,
    bool hasStaticCudaCallsUsing,
    bool hasFunctionsUsing)
{
    public FastCompilationUnit[] Units { get; } = units;

    public FastStructSymbol[] OrderedStructs { get; } = orderedStructs;

    public Dictionary<string, FastStructSymbol> StructsByName { get; } = structsByName;

    public FastMethodSymbol[] OrderedFunctions { get; } = orderedFunctions;

    public FastMethodSymbol[] OrderedPrototypes { get; } = orderedPrototypes;

    public Dictionary<string, FastMethodSymbol> FunctionsByName { get; } = functionsByName;

    public HashSet<string> OverloadedNames { get; } = overloadedNames;

    public ImmutableArray<CudaEntryPoint> EntryPoints { get; } = entryPoints;

    public bool HasStaticCudaCallsUsing { get; } = hasStaticCudaCallsUsing;

    public bool HasFunctionsUsing { get; } = hasFunctionsUsing;
}
