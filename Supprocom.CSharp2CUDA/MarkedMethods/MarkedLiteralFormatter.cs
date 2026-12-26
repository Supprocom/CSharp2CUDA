using System.Globalization;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Single exact C++ literal formatter shared by literal expressions, constant member accesses,
/// and <c>__device__ const</c> static initializers in marked methods.
/// </summary>
internal static class MarkedLiteralFormatter
{
    public static string Format(object? value, ITypeSymbol? targetType)
    {
        if (value is null)
            return "nullptr";

        var special = targetType?.SpecialType ?? SpecialType.None;
        return special switch
        {
            SpecialType.System_Boolean => FormatBool(value),
            SpecialType.System_Char => FormatChar(value),
            SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32 =>
                FormatInt32(Convert.ToInt32(value, CultureInfo.InvariantCulture)),
            SpecialType.System_Byte or SpecialType.System_UInt16 or SpecialType.System_UInt32 =>
                Convert.ToUInt32(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "u",
            SpecialType.System_Int64 =>
                FormatInt64(Convert.ToInt64(value, CultureInfo.InvariantCulture)),
            SpecialType.System_UInt64 =>
                Convert.ToUInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "ull",
            SpecialType.System_Single =>
                FormatSingle(Convert.ToSingle(value, CultureInfo.InvariantCulture)),
            SpecialType.System_Double =>
                FormatDouble(Convert.ToDouble(value, CultureInfo.InvariantCulture)),
            _ => FormatByRuntimeType(value)
        };
    }

    private static string FormatByRuntimeType(object value) => value switch
    {
        bool b => b ? "true" : "false",
        char c => ((int)c).ToString(CultureInfo.InvariantCulture),
        sbyte sb => FormatInt32(sb),
        short s => FormatInt32(s),
        int i => FormatInt32(i),
        byte bt => bt.ToString(CultureInfo.InvariantCulture) + "u",
        ushort us => us.ToString(CultureInfo.InvariantCulture) + "u",
        uint ui => ui.ToString(CultureInfo.InvariantCulture) + "u",
        long l => FormatInt64(l),
        ulong ul => ul.ToString(CultureInfo.InvariantCulture) + "ull",
        float f => FormatSingle(f),
        double d => FormatDouble(d),
        _ => Convert.ToString(value, CultureInfo.InvariantCulture) ?? "0"
    };

    private static string FormatBool(object value) => value is true ? "true" : "false";

    private static string FormatChar(object value)
    {
        var code = value is char c ? (int)c : Convert.ToInt32(value, CultureInfo.InvariantCulture);
        return code.ToString(CultureInfo.InvariantCulture);
    }

    private static string FormatInt32(int value) =>
        value == int.MinValue
            ? "(-2147483647 - 1)"
            : value.ToString(CultureInfo.InvariantCulture);

    private static string FormatInt64(long value) =>
        value == long.MinValue
            ? "(-9223372036854775807LL - 1LL)"
            : value.ToString(CultureInfo.InvariantCulture) + "LL";

    private static string FormatSingle(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        if (float.IsNaN(value) || float.IsInfinity(value) || bits == 0x80000000u)
            return $"__int_as_float(0x{bits.ToString("x8", CultureInfo.InvariantCulture)})";

        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (text.IndexOf('.', StringComparison.Ordinal) < 0 &&
            text.IndexOf('e', StringComparison.Ordinal) < 0 &&
            text.IndexOf('E', StringComparison.Ordinal) < 0)
        {
            text += ".0";
        }
        return text + "f";
    }

    private static string FormatDouble(double value)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        if (double.IsNaN(value) || double.IsInfinity(value) || bits == 0x8000000000000000ul)
            return $"__longlong_as_double(0x{bits.ToString("x16", CultureInfo.InvariantCulture)}ULL)";

        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (text.IndexOf('.', StringComparison.Ordinal) < 0 &&
            text.IndexOf('e', StringComparison.Ordinal) < 0 &&
            text.IndexOf('E', StringComparison.Ordinal) < 0)
        {
            text += ".0";
        }
        return text;
    }
}
