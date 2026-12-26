using System.Globalization;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Single exact C++ literal formatter shared by literal expressions, constant member accesses,
/// and <c>__device__ const</c> static initializers in marked methods.
/// </summary>
internal static class MarkedLiteralFormatter
{
    public static string Format(object? value, ITypeSymbol? targetType) =>
        TryFormat(value, targetType, forStaticInitializer: false, out var text) ? text : "0";

    public static bool TryFormatStatic(object? value, ITypeSymbol? targetType, out string literal) =>
        TryFormat(value, targetType, forStaticInitializer: true, out literal);

    private static bool TryFormat(object? value, ITypeSymbol? targetType, bool forStaticInitializer, out string literal)
    {
        if (value is null)
        {
            literal = "nullptr";
            return true;
        }

        var special = targetType?.SpecialType ?? SpecialType.None;
        switch (special)
        {
            case SpecialType.System_Boolean:
                literal = FormatBool(value);
                return true;
            case SpecialType.System_Char:
                literal = FormatChar(value);
                return true;
            case SpecialType.System_SByte or SpecialType.System_Int16 or SpecialType.System_Int32:
                literal = FormatInt32(Convert.ToInt32(value, CultureInfo.InvariantCulture));
                return true;
            case SpecialType.System_Byte or SpecialType.System_UInt16 or SpecialType.System_UInt32:
                literal = Convert.ToUInt32(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "u";
                return true;
            case SpecialType.System_Int64:
                literal = FormatInt64(Convert.ToInt64(value, CultureInfo.InvariantCulture));
                return true;
            case SpecialType.System_UInt64:
                literal = Convert.ToUInt64(value, CultureInfo.InvariantCulture).ToString(CultureInfo.InvariantCulture) + "ull";
                return true;
            case SpecialType.System_Single:
                return TryFormatSingle(Convert.ToSingle(value, CultureInfo.InvariantCulture), forStaticInitializer, out literal);
            case SpecialType.System_Double:
                return TryFormatDouble(Convert.ToDouble(value, CultureInfo.InvariantCulture), forStaticInitializer, out literal);
            default:
                return TryFormatByRuntimeType(value, forStaticInitializer, out literal);
        }
    }

    private static bool TryFormatByRuntimeType(object value, bool forStaticInitializer, out string literal)
    {
        switch (value)
        {
            case bool b: literal = b ? "true" : "false"; return true;
            case char c: literal = ((int)c).ToString(CultureInfo.InvariantCulture); return true;
            case sbyte sb: literal = FormatInt32(sb); return true;
            case short s: literal = FormatInt32(s); return true;
            case int i: literal = FormatInt32(i); return true;
            case byte bt: literal = bt.ToString(CultureInfo.InvariantCulture) + "u"; return true;
            case ushort us: literal = us.ToString(CultureInfo.InvariantCulture) + "u"; return true;
            case uint ui: literal = ui.ToString(CultureInfo.InvariantCulture) + "u"; return true;
            case long l: literal = FormatInt64(l); return true;
            case ulong ul: literal = ul.ToString(CultureInfo.InvariantCulture) + "ull"; return true;
            case float f: return TryFormatSingle(f, forStaticInitializer, out literal);
            case double d: return TryFormatDouble(d, forStaticInitializer, out literal);
            default: literal = Convert.ToString(value, CultureInfo.InvariantCulture) ?? "0"; return true;
        }
    }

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

    private static bool TryFormatSingle(float value, bool forStaticInitializer, out string literal)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        if (forStaticInitializer)
        {
            if (float.IsNaN(value) || float.IsInfinity(value))
            {
                literal = string.Empty;
                return false;
            }
            if (bits == 0x80000000u)
            {
                literal = "-0.0f";
                return true;
            }
        }
        else if (float.IsNaN(value) || float.IsInfinity(value) || bits == 0x80000000u)
        {
            literal = $"__int_as_float(0x{bits.ToString("x8", CultureInfo.InvariantCulture)})";
            return true;
        }

        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (text.IndexOf('.', StringComparison.Ordinal) < 0 &&
            text.IndexOf('e', StringComparison.Ordinal) < 0 &&
            text.IndexOf('E', StringComparison.Ordinal) < 0)
        {
            text += ".0";
        }
        literal = text + "f";
        return true;
    }

    private static bool TryFormatDouble(double value, bool forStaticInitializer, out string literal)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        if (forStaticInitializer)
        {
            if (double.IsNaN(value) || double.IsInfinity(value))
            {
                literal = string.Empty;
                return false;
            }
            if (bits == 0x8000000000000000ul)
            {
                literal = "-0.0";
                return true;
            }
        }
        else if (double.IsNaN(value) || double.IsInfinity(value) || bits == 0x8000000000000000ul)
        {
            literal = $"__longlong_as_double(0x{bits.ToString("x16", CultureInfo.InvariantCulture)}ULL)";
            return true;
        }

        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (text.IndexOf('.', StringComparison.Ordinal) < 0 &&
            text.IndexOf('e', StringComparison.Ordinal) < 0 &&
            text.IndexOf('E', StringComparison.Ordinal) < 0)
        {
            text += ".0";
        }
        literal = text;
        return true;
    }
}
