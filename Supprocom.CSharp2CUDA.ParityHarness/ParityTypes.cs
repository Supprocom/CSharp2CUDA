using System.Buffers.Binary;
using System.Globalization;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Facts about each <see cref="ParityType"/>: names, sizes, and the raw-bits representation the harness compares.</summary>
/// <remarks>Every value travels as its raw bits in a <see cref="ulong"/>, zero-extended. A bool is 0 or 1, a char is its 16-bit code unit.</remarks>
public static class ParityTypes
{
    public static IReadOnlyList<ParityType> All { get; } = Enum.GetValues<ParityType>();

    public static string Keyword(ParityType type) => type switch
    {
        ParityType.Bool => "bool",
        ParityType.U8 => "byte",
        ParityType.I8 => "sbyte",
        ParityType.I16 => "short",
        ParityType.U16 => "ushort",
        ParityType.Char16 => "char",
        ParityType.I32 => "int",
        ParityType.U32 => "uint",
        ParityType.I64 => "long",
        ParityType.U64 => "ulong",
        ParityType.F32 => "float",
        ParityType.F64 => "double",
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    /// <summary>The type the generated wrapper kernel stores in device memory. Bool and char travel as byte and ushort.</summary>
    public static string StorageKeyword(ParityType type) => type switch
    {
        ParityType.Bool => "byte",
        ParityType.Char16 => "ushort",
        _ => Keyword(type),
    };

    public static int Size(ParityType type) => type switch
    {
        ParityType.Bool or ParityType.U8 or ParityType.I8 => 1,
        ParityType.I16 or ParityType.U16 or ParityType.Char16 => 2,
        ParityType.I32 or ParityType.U32 or ParityType.F32 => 4,
        _ => 8,
    };

    public static bool IsFloating(ParityType type) => type is ParityType.F32 or ParityType.F64;

    public static bool IsIntegral(ParityType type) => type is not (ParityType.Bool or ParityType.F32 or ParityType.F64);

    public static bool IsSigned(ParityType type) =>
        type is ParityType.I8 or ParityType.I16 or ParityType.I32 or ParityType.I64;

    public static ParityType FromClr(Type type)
    {
        ArgumentNullException.ThrowIfNull(type);
        foreach (var candidate in All)
        {
            if (ClrType(candidate) == type)
                return candidate;
        }
        throw new ArgumentException($"{type} is not a parity type.", nameof(type));
    }

    public static bool TryFromClr(Type type, out ParityType result)
    {
        foreach (var candidate in All)
        {
            if (ClrType(candidate) == type)
            {
                result = candidate;
                return true;
            }
        }
        result = default;
        return false;
    }

    public static Type ClrType(ParityType type) => type switch
    {
        ParityType.Bool => typeof(bool),
        ParityType.U8 => typeof(byte),
        ParityType.I8 => typeof(sbyte),
        ParityType.I16 => typeof(short),
        ParityType.U16 => typeof(ushort),
        ParityType.Char16 => typeof(char),
        ParityType.I32 => typeof(int),
        ParityType.U32 => typeof(uint),
        ParityType.I64 => typeof(long),
        ParityType.U64 => typeof(ulong),
        ParityType.F32 => typeof(float),
        ParityType.F64 => typeof(double),
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    /// <summary>Masks raw bits to the width of the type.</summary>
    public static ulong Mask(ParityType type, ulong bits) => Size(type) switch
    {
        1 => bits & 0xFFUL,
        2 => bits & 0xFFFFUL,
        4 => bits & 0xFFFF_FFFFUL,
        _ => bits,
    };

    public static object FromBits(ParityType type, ulong bits) => type switch
    {
        ParityType.Bool => (bits & 1UL) != 0,
        ParityType.U8 => (byte)bits,
        ParityType.I8 => unchecked((sbyte)bits),
        ParityType.I16 => unchecked((short)bits),
        ParityType.U16 => (ushort)bits,
        ParityType.Char16 => (char)bits,
        ParityType.I32 => unchecked((int)bits),
        ParityType.U32 => (uint)bits,
        ParityType.I64 => unchecked((long)bits),
        ParityType.U64 => bits,
        ParityType.F32 => BitConverter.UInt32BitsToSingle((uint)bits),
        ParityType.F64 => BitConverter.UInt64BitsToDouble(bits),
        _ => throw new ArgumentOutOfRangeException(nameof(type)),
    };

    public static ulong ToBits(ParityType type, object value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return type switch
        {
            ParityType.Bool => (bool)value ? 1UL : 0UL,
            ParityType.U8 => (byte)value,
            ParityType.I8 => (byte)(sbyte)value,
            ParityType.I16 => (ushort)(short)value,
            ParityType.U16 => (ushort)value,
            ParityType.Char16 => (char)value,
            ParityType.I32 => (uint)(int)value,
            ParityType.U32 => (uint)value,
            ParityType.I64 => unchecked((ulong)(long)value),
            ParityType.U64 => (ulong)value,
            ParityType.F32 => BitConverter.SingleToUInt32Bits((float)value),
            ParityType.F64 => BitConverter.DoubleToUInt64Bits((double)value),
            _ => throw new ArgumentOutOfRangeException(nameof(type)),
        };
    }

    /// <summary>Reads the bits as a signed 64-bit integer, sign-extending signed types.</summary>
    public static long ToSigned(ParityType type, ulong bits) => type switch
    {
        ParityType.I8 => unchecked((sbyte)bits),
        ParityType.I16 => unchecked((short)bits),
        ParityType.I32 => unchecked((int)bits),
        _ => unchecked((long)bits),
    };

    /// <summary>Formats a value for a person: the decimal value (round-trip for floats) and the hex bits.</summary>
    public static string Describe(ParityType type, ulong bits)
    {
        var width = Size(type) * 2;
        var hex = "0x" + bits.ToString("X" + width.ToString(CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);
        var value = FromBits(type, bits);
        var text = value switch
        {
            float single => single.ToString("R", CultureInfo.InvariantCulture),
            double number => number.ToString("R", CultureInfo.InvariantCulture),
            char character => ((int)character).ToString(CultureInfo.InvariantCulture),
            IFormattable formattable => formattable.ToString(null, CultureInfo.InvariantCulture),
            _ => value.ToString() ?? string.Empty,
        };
        return text + " (" + hex + ")";
    }

    /// <summary>Writes the little-endian bytes of one value (the low <see cref="Size"/> bytes).</summary>
    public static void WritePacked(ParityType type, ulong bits, Span<byte> destination)
    {
        Span<byte> full = stackalloc byte[8];
        BinaryPrimitives.WriteUInt64LittleEndian(full, bits);
        full[..Size(type)].CopyTo(destination);
    }

    public static ulong ReadPacked(ParityType type, ReadOnlySpan<byte> source)
    {
        Span<byte> full = stackalloc byte[8];
        full.Clear();
        source[..Size(type)].CopyTo(full);
        return BinaryPrimitives.ReadUInt64LittleEndian(full);
    }

    public static byte[] Pack(ParityType type, ReadOnlySpan<ulong> values)
    {
        var size = Size(type);
        var bytes = new byte[values.Length * size];
        for (var index = 0; index < values.Length; index++)
            WritePacked(type, values[index], bytes.AsSpan(index * size, size));
        return bytes;
    }

    public static ulong[] Unpack(ParityType type, ReadOnlySpan<byte> bytes)
    {
        var size = Size(type);
        var values = new ulong[bytes.Length / size];
        for (var index = 0; index < values.Length; index++)
            values[index] = ReadPacked(type, bytes.Slice(index * size, size));
        return values;
    }

    /// <summary>
    /// The distance in representable values between two floats (or doubles), or null when either is NaN or the type is not
    /// floating. +0 and -0 are one apart.
    /// </summary>
    public static ulong? UlpDistance(ParityType type, ulong left, ulong right)
    {
        if (type == ParityType.F32)
        {
            var a = BitConverter.UInt32BitsToSingle((uint)left);
            var b = BitConverter.UInt32BitsToSingle((uint)right);
            if (float.IsNaN(a) || float.IsNaN(b))
                return null;
            var orderedA = OrderedSingle((uint)left);
            var orderedB = OrderedSingle((uint)right);
            return orderedA > orderedB ? orderedA - orderedB : orderedB - orderedA;
        }
        if (type == ParityType.F64)
        {
            if (double.IsNaN(BitConverter.UInt64BitsToDouble(left)) || double.IsNaN(BitConverter.UInt64BitsToDouble(right)))
                return null;
            var orderedA = OrderedDouble(left);
            var orderedB = OrderedDouble(right);
            return orderedA > orderedB ? orderedA - orderedB : orderedB - orderedA;
        }
        return null;
    }

    public static bool IsNaN(ParityType type, ulong bits) => type switch
    {
        ParityType.F32 => float.IsNaN(BitConverter.UInt32BitsToSingle((uint)bits)),
        ParityType.F64 => double.IsNaN(BitConverter.UInt64BitsToDouble(bits)),
        _ => false,
    };

    private static ulong OrderedSingle(uint bits) => (bits & 0x8000_0000U) == 0 ? bits | 0x8000_0000UL : (~bits) & 0xFFFF_FFFFUL;

    private static ulong OrderedDouble(ulong bits) => (bits & 0x8000_0000_0000_0000UL) == 0 ? bits | 0x8000_0000_0000_0000UL : ~bits;
}
