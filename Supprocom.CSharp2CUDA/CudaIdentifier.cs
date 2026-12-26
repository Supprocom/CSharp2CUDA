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

    private static bool IsAsciiLetter(char character) =>
        character is >= 'A' and <= 'Z' or >= 'a' and <= 'z';
}
