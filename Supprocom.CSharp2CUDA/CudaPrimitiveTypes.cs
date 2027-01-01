using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA;

/// <summary>
/// The CUDA name of each C# primitive type. Every writer of CUDA text reads this one table; the names of a pointer to
/// a primitive type are made from it once.
/// </summary>
internal static class CudaPrimitiveTypes
{
    private static readonly Forms?[] Primitives = CreatePrimitives();
    private static readonly Forms NativeInt = new("ptrdiff_t");
    private static readonly Forms NativeUInt = new("size_t");

    /// <summary>The CUDA type of a C# primitive type. Null for every other type, and for nint and nuint.</summary>
    public static string? Name(SpecialType type) => FindPrimitive(type)?.Name;

    /// <summary>The CUDA type of a C# primitive type, nint or nuint. Null for every other type.</summary>
    public static string? Name(ITypeSymbol type) => Find(type)?.Name;

    /// <summary>ptrdiff_t for nint and size_t for nuint. Null for IntPtr, UIntPtr and every other type.</summary>
    public static string? NativeIntegerName(ITypeSymbol type) => FindNativeInteger(type)?.Name;

    /// <summary>The CUDA type of a pointer to a C# primitive type, nint or nuint. Null for every other pointed type.</summary>
    public static string? PointerName(ITypeSymbol pointed, bool readOnly) =>
        Find(pointed) is { } forms ? (readOnly ? forms.ReadOnlyPointer : forms.Pointer) : null;

    private static Forms? Find(ITypeSymbol type) => FindPrimitive(type.SpecialType) ?? FindNativeInteger(type);

    private static Forms? FindPrimitive(SpecialType type) =>
        (uint)type < (uint)Primitives.Length ? Primitives[(int)type] : null;

    private static Forms? FindNativeInteger(ITypeSymbol type) => type.SpecialType switch
    {
        SpecialType.System_IntPtr when type.IsNativeIntegerType => NativeInt,
        SpecialType.System_UIntPtr when type.IsNativeIntegerType => NativeUInt,
        _ => null
    };

    private static Forms?[] CreatePrimitives()
    {
        ReadOnlySpan<(SpecialType Type, string Name)> names =
        [
            (SpecialType.System_Void, "void"),
            (SpecialType.System_Boolean, "bool"),
            (SpecialType.System_SByte, "signed char"),
            (SpecialType.System_Byte, "unsigned char"),
            (SpecialType.System_Int16, "short"),
            (SpecialType.System_UInt16, "unsigned short"),
            (SpecialType.System_Char, "unsigned short"),
            (SpecialType.System_Int32, "int"),
            (SpecialType.System_UInt32, "unsigned int"),
            (SpecialType.System_Int64, "long long"),
            (SpecialType.System_UInt64, "unsigned long long"),
            (SpecialType.System_Single, "float"),
            (SpecialType.System_Double, "double"),
        ];
        var last = 0;
        foreach (var (type, _) in names)
            last = Math.Max(last, (int)type);
        var primitives = new Forms?[last + 1];
        foreach (var (type, name) in names)
            primitives[(int)type] = new Forms(name);
        return primitives;
    }

    private sealed class Forms(string name)
    {
        public string Name { get; } = name;

        public string Pointer { get; } = name + "*";

        public string ReadOnlyPointer { get; } = "const " + name + "*";
    }
}
