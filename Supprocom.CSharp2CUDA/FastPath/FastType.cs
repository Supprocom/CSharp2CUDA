namespace Supprocom.CSharp2CUDA.FastPath;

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
