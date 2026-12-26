using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal static class CudaIdentifier
{
    private static readonly HashSet<string> Keywords = new(StringComparer.Ordinal)
    {
        "alignas", "alignof", "and", "and_eq", "asm", "atomic_cancel",
        "atomic_commit", "atomic_noexcept", "auto", "bitand", "bitor", "bool",
        "break", "case", "catch", "char", "char8_t", "char16_t", "char32_t",
        "class", "compl", "concept", "const", "consteval", "constexpr", "constinit",
        "const_cast", "continue", "co_await", "co_return", "co_yield", "decltype",
        "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
        "explicit", "export", "extern", "false", "final", "float", "for", "friend",
        "goto", "if", "import", "inline", "int", "long", "module", "mutable",
        "namespace", "new", "noexcept", "not", "not_eq", "nullptr", "operator",
        "or", "or_eq", "override", "private", "protected", "public", "reflexpr",
        "register", "reinterpret_cast", "requires", "return", "short", "signed",
        "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
        "synchronized", "template", "this", "thread_local", "throw", "transaction_safe",
        "transaction_safe_dynamic", "true", "try", "typedef", "typeid", "typename",
        "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t",
        "while", "xor", "xor_eq"
    };

    private static readonly HashSet<string> RuntimeIdentifiers = new(StringComparer.Ordinal)
    {
        "CSHARP2CUDA_GLOBAL_TIMER_0_1",
        "CSHARP2CUDA_ILOGB_0_3_7",
        "CSHARP2CUDA_IS_NEGATIVE_0_3_7",
        "CSHARP2CUDA_IS_NORMAL_0_3_7",
        "CSHARP2CUDA_IEEE_REMAINDER_0_3_7",
        "CSHARP2CUDA_INTEGER_SEMANTICS_0_1",
        "CSHARP2CUDA_SCALE_B_0_3_7",
        "CSHARP2CUDA_VOLATILE_MAPPED_MEMORY_0_1",
        "atomicAdd",
        "atomicCAS",
        "atomicExch",
        "atomicMin",
        "atomicXor",
        "blockDim",
        "blockIdx",
        "ceil",
        "copysign",
        "fabs",
        "exp",
        "floor",
        "fmax",
        "fmin",
        "fmod",
        "gridDim",
        "ilogb",
        "isfinite",
        "isinf",
        "isnan",
        "ldexp",
        "log1p",
        "nan",
        "nearbyint",
        "pow",
        "signbit",
        "sqrt",
        "threadIdx",
        "trunc"
    };

    // The functions of CUDA's math library that work on double or integers, and of C's math library. A function of the
    // same name in the module can lose to CUDA's in overload resolution.
    private static readonly HashSet<string> MathNames = new(
        (
            "acos acosh asin asinh atan atan2 atanh cbrt ceil copysign cos cosh cospi cyl_bessel_i0 cyl_bessel_i1 " +
            "erf erfc erfcinv erfcx erfinv exp exp10 exp2 expm1 fabs fdim floor fma fmax fmin fmod frexp gamma hypot " +
            "ilogb isfinite isinf isnan j0 j1 jn ldexp lgamma llrint llround log log10 log1p log2 logb lrint lround " +
            "modf nan nearbyint nextafter norm3d norm4d normcdf normcdfinv pow powi rcbrt remainder remquo rhypot " +
            "rint rnorm3d rnorm4d round rsqrt scalbln scalbn signbit sin sincos sincospi sinh sinpi sqrt tan tanh " +
            "tgamma trunc y0 y1 yn"
        ).Split(' '),
        StringComparer.Ordinal);

    // Integer functions and classification macros, which have no float form with an "f".
    private static readonly HashSet<string> OtherMathNames = new(
        (
            "abs div drem finite fpclassify isgreater isgreaterequal isless islessequal islessgreater isnormal " +
            "isunordered labs ldiv llabs lldiv llmax llmin max min significand ullmax ullmin umax umin"
        ).Split(' '),
        StringComparer.Ordinal);

    public static bool IsCudaMathName(string name) =>
        MathNames.Contains(name) ||
        OtherMathNames.Contains(name) ||
        (name.EndsWith('f') && MathNames.Contains(name[..^1]));

    // CUDA's own name, which only a declaration of CUDA's function takes.
    public static bool IsForExternalDeclarationsOnly(string name) =>
        string.Equals(name, "asin", StringComparison.Ordinal);

    public static bool IsValid(string name)
    {
        if (name.Length == 0 ||
            !IsAsciiLetter(name[0]) ||
            Keywords.Contains(name) ||
            RuntimeIdentifiers.Contains(name) ||
            name.Contains("__", StringComparison.Ordinal) ||
            name.StartsWith("csharp2cuda_", StringComparison.Ordinal))
        {
            return false;
        }

        for (var index = 1; index < name.Length; index++)
        {
            var character = name[index];
            if (!IsAsciiLetter(character) && !char.IsAsciiDigit(character) && character != '_')
                return false;
        }
        return true;
    }

    // The element field of an [InlineArray] structure is usually named with a leading underscore,
    // which IsValid rejects. Translated code never names that field, so a leading underscore is
    // accepted when the rest is a valid identifier that starts with a lowercase letter.
    public static bool IsValidInlineArrayElement(string name) =>
        name.Length > 1 &&
        name[0] == '_' &&
        char.IsAsciiLetterLower(name[1]) &&
        IsValid(name[1..]);

    public static bool ContainsNonAscii(string name)
    {
        foreach (var character in name)
        {
            if (character > 127)
                return true;
        }
        return false;
    }

    // Deterministically and injectively encodes a valid non-ASCII C# identifier into a valid ASCII C++ identifier
    // with no "__" sequence and without colliding with the "csharp2cuda_" runtime prefix.
    public static string MangleUnicode(string name)
    {
        var builder = new StringBuilder(name.Length + 8);
        builder.Append("cs2cu");
        foreach (var character in name)
        {
            if (IsAsciiLetter(character) || char.IsAsciiDigit(character))
            {
                builder.Append(character);
            }
            else
            {
                builder.Append("_x");
                builder.Append(((int)character).ToString("x4", System.Globalization.CultureInfo.InvariantCulture));
            }
        }
        return builder.ToString();
    }

    private static bool IsAsciiLetter(char character) =>
        character is >= 'A' and <= 'Z' or >= 'a' and <= 'z';
}
