using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedStringHelpers
{
    [Flags]
    internal enum StringHelperKind
    {
        None = 0,
        Core = 1 << 0,
        Equals = 1 << 1,
        CompareOrdinal = 1 << 2,
        StartsWith = 1 << 3,
        EndsWith = 1 << 4,
        IndexOfChar = 1 << 5,
        IndexOfString = 1 << 6,
        Contains = 1 << 7,
        Substring = 1 << 8,
        Concat = 1 << 9,
        WhiteSpace = 1 << 10,
        Trim = 1 << 11,
        IsNullOrEmpty = 1 << 12,
        IsNullOrWhiteSpace = 1 << 13,
        All = Core | Equals | CompareOrdinal | StartsWith | EndsWith | IndexOfChar |
              IndexOfString | Contains | Substring | Concat | WhiteSpace | Trim |
              IsNullOrEmpty | IsNullOrWhiteSpace
    }

    internal enum StringOperationKind
    {
        None,
        Equals,
        CompareOrdinal,
        StartsWith,
        StartsWithChar,
        EndsWith,
        EndsWithChar,
        IndexOfChar,
        IndexOfString,
        ContainsChar,
        ContainsString,
        Substring,
        SubstringFrom,
        Concat2,
        Concat3,
        Trim,
        TrimStart,
        TrimEnd,
        IsNullOrEmpty,
        IsNullOrWhiteSpace
    }

    internal sealed record StringLiteralEntry(
        int Id,
        string Value,
        string ArrayName,
        int Length,
        string Declaration,
        string ValueExpression);

    internal sealed class StringLiteralPool
    {
        private readonly Dictionary<string, StringLiteralEntry> map = new(StringComparer.Ordinal);
        private readonly List<StringLiteralEntry> entries = [];

        public IReadOnlyList<StringLiteralEntry> Entries => entries;

        public StringLiteralEntry GetOrAdd(string value)
        {
            if (map.TryGetValue(value, out var existing))
                return existing;

            var entry = EncodeLiteral(value, entries.Count);
            map[value] = entry;
            entries.Add(entry);
            return entry;
        }

        public string EmitDeclarations(string newLine = "\n")
        {
            if (entries.Count == 0)
                return string.Empty;

            var sb = new StringBuilder();
            for (var i = 0; i < entries.Count; i++)
                sb.Append(entries[i].Declaration).Append(newLine);
            return sb.ToString();
        }
    }

    public const string CoreHelper = """
        struct csharp2cuda_string
        {
            const unsigned short* data;
            int length;
        };
        static __device__ const unsigned short csharp2cuda_empty_str_data[1] = { 0 };
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_string_null()
        {
            return { nullptr, 0 };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_string_empty()
        {
            return { csharp2cuda_empty_str_data, 0 };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_string_from_param(const unsigned short* data, int length)
        {
            if (data == nullptr) return csharp2cuda_string_null();
            if (length <= 0) return csharp2cuda_string_empty();
            return { data, length };
        }
        static __device__ __forceinline__ bool csharp2cuda_str_check_not_null(csharp2cuda_string value, csharp2cuda_error* error, int null_code)
        {
            if (value.data == nullptr)
            {
                csharp2cuda_throw(error, null_code);
                return false;
            }
            return true;
        }
        static __device__ __forceinline__ int csharp2cuda_str_length(csharp2cuda_string value, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(value, error, null_code)) return 0;
            return value.length;
        }
        static __device__ __forceinline__ unsigned short csharp2cuda_str_get_char(csharp2cuda_string value, int index, csharp2cuda_error* error, int null_code, int oob_code)
        {
            if (!csharp2cuda_str_check_not_null(value, error, null_code)) return 0;
            if (index < 0 || index >= value.length)
            {
                csharp2cuda_throw(error, oob_code);
                return 0;
            }
            return value.data[index];
        }
        """;

    public const string EqualsHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_equals(csharp2cuda_string a, csharp2cuda_string b)
        {
            if (a.data == nullptr || b.data == nullptr) return a.data == b.data;
            if (a.length != b.length) return false;
            for (int c2c_i = 0; c2c_i < a.length; c2c_i++)
            {
                if (a.data[c2c_i] != b.data[c2c_i]) return false;
            }
            return true;
        }
        """;

    public const string CompareOrdinalHelper = """
        static __device__ __forceinline__ int csharp2cuda_str_compare_ordinal(csharp2cuda_string a, csharp2cuda_string b)
        {
            if (a.data == nullptr) return b.data == nullptr ? 0 : -1;
            if (b.data == nullptr) return 1;
            int min_len = a.length < b.length ? a.length : b.length;
            for (int c2c_i = 0; c2c_i < min_len; c2c_i++)
            {
                if (a.data[c2c_i] != b.data[c2c_i]) return (int)a.data[c2c_i] - (int)b.data[c2c_i];
            }
            return a.length - b.length;
        }
        """;

    public const string StartsWithHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_starts_with(csharp2cuda_string text, csharp2cuda_string value, csharp2cuda_error* error, int null_code, int arg_null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return false;
            if (value.data == nullptr)
            {
                csharp2cuda_throw(error, arg_null_code);
                return false;
            }
            if (value.length > text.length) return false;
            for (int c2c_i = 0; c2c_i < value.length; c2c_i++)
            {
                if (text.data[c2c_i] != value.data[c2c_i]) return false;
            }
            return true;
        }
        static __device__ __forceinline__ bool csharp2cuda_str_starts_with_char(csharp2cuda_string text, unsigned short ch, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return false;
            return text.length > 0 && text.data[0] == ch;
        }
        """;

    public const string EndsWithHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_ends_with(csharp2cuda_string text, csharp2cuda_string value, csharp2cuda_error* error, int null_code, int arg_null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return false;
            if (value.data == nullptr)
            {
                csharp2cuda_throw(error, arg_null_code);
                return false;
            }
            if (value.length > text.length) return false;
            int offset = text.length - value.length;
            for (int c2c_i = 0; c2c_i < value.length; c2c_i++)
            {
                if (text.data[offset + c2c_i] != value.data[c2c_i]) return false;
            }
            return true;
        }
        static __device__ __forceinline__ bool csharp2cuda_str_ends_with_char(csharp2cuda_string text, unsigned short ch, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return false;
            return text.length > 0 && text.data[text.length - 1] == ch;
        }
        """;

    public const string IndexOfCharHelper = """
        static __device__ __forceinline__ int csharp2cuda_str_index_of_char(csharp2cuda_string text, unsigned short ch, int start_index, csharp2cuda_error* error, int null_code, int oor_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return -1;
            if (start_index < 0 || start_index > text.length)
            {
                csharp2cuda_throw(error, oor_code);
                return -1;
            }
            for (int c2c_i = start_index; c2c_i < text.length; c2c_i++)
            {
                if (text.data[c2c_i] == ch) return c2c_i;
            }
            return -1;
        }
        """;

    public const string IndexOfStringHelper = """
        static __device__ __forceinline__ int csharp2cuda_str_index_of_str(csharp2cuda_string text, csharp2cuda_string value, int start_index, csharp2cuda_error* error, int null_code, int arg_null_code, int oor_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return -1;
            if (value.data == nullptr)
            {
                csharp2cuda_throw(error, arg_null_code);
                return -1;
            }
            if (start_index < 0 || start_index > text.length)
            {
                csharp2cuda_throw(error, oor_code);
                return -1;
            }
            if (value.length == 0) return start_index;
            int limit = text.length - value.length;
            for (int c2c_i = start_index; c2c_i <= limit; c2c_i++)
            {
                bool matched = true;
                for (int c2c_j = 0; c2c_j < value.length; c2c_j++)
                {
                    if (text.data[c2c_i + c2c_j] != value.data[c2c_j])
                    {
                        matched = false;
                        break;
                    }
                }
                if (matched) return c2c_i;
            }
            return -1;
        }
        """;

    public const string ContainsHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_contains(csharp2cuda_string text, csharp2cuda_string value, csharp2cuda_error* error, int null_code, int arg_null_code)
        {
            return csharp2cuda_str_index_of_str(text, value, 0, error, null_code, arg_null_code, 0) >= 0;
        }
        static __device__ __forceinline__ bool csharp2cuda_str_contains_char(csharp2cuda_string text, unsigned short ch, csharp2cuda_error* error, int null_code)
        {
            return csharp2cuda_str_index_of_char(text, ch, 0, error, null_code, 0) >= 0;
        }
        """;

    public const string SubstringHelper = """
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_substring(csharp2cuda_string text, int start_index, int length, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int null_code, int oor_code, int oom_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return csharp2cuda_string_null();
            if (start_index < 0 || length < 0 || start_index > text.length || length > text.length - start_index)
            {
                csharp2cuda_throw(error, oor_code);
                return csharp2cuda_string_null();
            }
            if (length == 0) return csharp2cuda_string_empty();
            unsigned short* buf = csharp2cuda_new<unsigned short>(memory, memory_length, memory_used, length, error, oom_code);
            if (buf == nullptr) return csharp2cuda_string_null();
            for (int c2c_i = 0; c2c_i < length; c2c_i++)
            {
                buf[c2c_i] = text.data[start_index + c2c_i];
            }
            return { buf, length };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_substring_from(csharp2cuda_string text, int start_index, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int null_code, int oor_code, int oom_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return csharp2cuda_string_null();
            if (start_index < 0 || start_index > text.length)
            {
                csharp2cuda_throw(error, oor_code);
                return csharp2cuda_string_null();
            }
            return csharp2cuda_str_substring(text, start_index, text.length - start_index, memory, memory_length, memory_used, error, null_code, oor_code, oom_code);
        }
        """;

    public const string ConcatHelper = """
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_concat(csharp2cuda_string a, csharp2cuda_string b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int len_a = a.data == nullptr ? 0 : a.length;
            int len_b = b.data == nullptr ? 0 : b.length;
            long long total = (long long)len_a + (long long)len_b;
            if (total == 0) return csharp2cuda_string_empty();
            if (total > 2147483647LL)
            {
                csharp2cuda_throw(error, oom_code);
                return csharp2cuda_string_null();
            }
            unsigned short* buf = csharp2cuda_new<unsigned short>(memory, memory_length, memory_used, total, error, oom_code);
            if (buf == nullptr) return csharp2cuda_string_null();
            for (int c2c_i = 0; c2c_i < len_a; c2c_i++) buf[c2c_i] = a.data[c2c_i];
            for (int c2c_i = 0; c2c_i < len_b; c2c_i++) buf[len_a + c2c_i] = b.data[c2c_i];
            return { buf, (int)total };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_concat3(csharp2cuda_string a, csharp2cuda_string b, csharp2cuda_string c, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int len_a = a.data == nullptr ? 0 : a.length;
            int len_b = b.data == nullptr ? 0 : b.length;
            int len_c = c.data == nullptr ? 0 : c.length;
            long long total = (long long)len_a + (long long)len_b + (long long)len_c;
            if (total == 0) return csharp2cuda_string_empty();
            if (total > 2147483647LL)
            {
                csharp2cuda_throw(error, oom_code);
                return csharp2cuda_string_null();
            }
            unsigned short* buf = csharp2cuda_new<unsigned short>(memory, memory_length, memory_used, total, error, oom_code);
            if (buf == nullptr) return csharp2cuda_string_null();
            for (int c2c_i = 0; c2c_i < len_a; c2c_i++) buf[c2c_i] = a.data[c2c_i];
            for (int c2c_i = 0; c2c_i < len_b; c2c_i++) buf[len_a + c2c_i] = b.data[c2c_i];
            int offset_c = len_a + len_b;
            for (int c2c_i = 0; c2c_i < len_c; c2c_i++) buf[offset_c + c2c_i] = c.data[c2c_i];
            return { buf, (int)total };
        }
        """;

    public const string WhiteSpaceHelper = """
        static __device__ __forceinline__ bool csharp2cuda_char_is_whitespace(unsigned short c)
        {
            if (c <= 0x0020u) return c == 0x0020u || (c >= 0x0009u && c <= 0x000Du);
            if (c < 0x1680u) return c == 0x0085u || c == 0x00A0u;
            if (c >= 0x2000u && c <= 0x200Au) return true;
            return c == 0x1680u || c == 0x2028u || c == 0x2029u || c == 0x202Fu || c == 0x205Fu || c == 0x3000u;
        }
        """;

    public const string TrimHelper = """
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_trim_start(csharp2cuda_string text, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return csharp2cuda_string_null();
            int start = 0;
            while (start < text.length && csharp2cuda_char_is_whitespace(text.data[start])) start++;
            int len = text.length - start;
            if (len <= 0) return csharp2cuda_string_empty();
            return { text.data + start, len };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_trim_end(csharp2cuda_string text, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return csharp2cuda_string_null();
            int end = text.length;
            while (end > 0 && csharp2cuda_char_is_whitespace(text.data[end - 1])) end--;
            if (end <= 0) return csharp2cuda_string_empty();
            return { text.data, end };
        }
        static __device__ __forceinline__ csharp2cuda_string csharp2cuda_str_trim(csharp2cuda_string text, csharp2cuda_error* error, int null_code)
        {
            if (!csharp2cuda_str_check_not_null(text, error, null_code)) return csharp2cuda_string_null();
            int start = 0;
            while (start < text.length && csharp2cuda_char_is_whitespace(text.data[start])) start++;
            int end = text.length;
            while (end > start && csharp2cuda_char_is_whitespace(text.data[end - 1])) end--;
            int len = end - start;
            if (len <= 0) return csharp2cuda_string_empty();
            return { text.data + start, len };
        }
        """;

    public const string IsNullOrEmptyHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_is_null_or_empty(csharp2cuda_string text)
        {
            return text.data == nullptr || text.length == 0;
        }
        """;

    public const string IsNullOrWhiteSpaceHelper = """
        static __device__ __forceinline__ bool csharp2cuda_str_is_null_or_whitespace(csharp2cuda_string text)
        {
            if (text.data == nullptr) return true;
            for (int c2c_i = 0; c2c_i < text.length; c2c_i++)
            {
                if (!csharp2cuda_char_is_whitespace(text.data[c2c_i])) return false;
            }
            return true;
        }
        """;

    public static bool IsStringType(ITypeSymbol? type) =>
        type?.SpecialType == SpecialType.System_String;

    public static bool IsStringComparisonType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, ContainingType: null, Arity: 0, Name: "StringComparison" } named &&
        MarkedContext.IsNamespaceSystem(named.ContainingNamespace);

    public static ImmutableArray<(string Type, string Name)> GetKernelStringParameters(string paramName) =>
        [("const unsigned short*", paramName), ("int", paramName + "_length")];

    public static string FormatKernelStringBinding(string paramName, string? localName = null)
    {
        var target = string.IsNullOrEmpty(localName) ? paramName + "_str" : localName;
        return $"csharp2cuda_string {target} = csharp2cuda_string_from_param({paramName}, {paramName}_length);";
    }

    public static string FormatNullCheckGuard(string stringExpr, int nullErrorCode, string? returnExpr = null)
    {
        var codeText = nullErrorCode.ToString(CultureInfo.InvariantCulture);
        return string.IsNullOrEmpty(returnExpr)
            ? $"if (!csharp2cuda_str_check_not_null({stringExpr}, error, {codeText})) return;"
            : $"if (!csharp2cuda_str_check_not_null({stringExpr}, error, {codeText})) return {returnExpr};";
    }

    public static StringLiteralEntry EncodeLiteral(string value, int id)
    {
        var arrayName = string.Create(CultureInfo.InvariantCulture, $"c2c_str_{id}");
        var sb = new StringBuilder();
        sb.Append("static __device__ const unsigned short ")
            .Append(arrayName)
            .Append("[] = { ");
        if (value.Length == 0)
        {
            sb.Append('0');
        }
        else
        {
            for (var i = 0; i < value.Length; i++)
            {
                if (i > 0)
                    sb.Append(", ");
                sb.Append(((int)value[i]).ToString(CultureInfo.InvariantCulture));
            }
        }
        sb.Append(" };");
        var valueExpr = string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_string{{ {arrayName}, {value.Length} }}");
        return new StringLiteralEntry(id, value, arrayName, value.Length, sb.ToString(), valueExpr);
    }

    public static StringHelperKind ExpandDependencies(StringHelperKind requested)
    {
        if (requested == StringHelperKind.None)
            return StringHelperKind.None;

        var expanded = requested | StringHelperKind.Core;
        if ((expanded & StringHelperKind.Contains) != StringHelperKind.None)
            expanded |= StringHelperKind.IndexOfChar | StringHelperKind.IndexOfString;
        if ((expanded & (StringHelperKind.Trim | StringHelperKind.IsNullOrWhiteSpace)) != StringHelperKind.None)
            expanded |= StringHelperKind.WhiteSpace;
        return expanded;
    }

    public static string EmitRequestedHelpers(StringHelperKind requested, string newLine = "\n")
    {
        var flags = ExpandDependencies(requested);
        if (flags == StringHelperKind.None)
            return string.Empty;

        var sb = new StringBuilder();
        AppendIfSet(sb, flags, StringHelperKind.Core, CoreHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.Equals, EqualsHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.CompareOrdinal, CompareOrdinalHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.StartsWith, StartsWithHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.EndsWith, EndsWithHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.IndexOfChar, IndexOfCharHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.IndexOfString, IndexOfStringHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.Contains, ContainsHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.Substring, SubstringHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.Concat, ConcatHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.WhiteSpace, WhiteSpaceHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.Trim, TrimHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.IsNullOrEmpty, IsNullOrEmptyHelper, newLine);
        AppendIfSet(sb, flags, StringHelperKind.IsNullOrWhiteSpace, IsNullOrWhiteSpaceHelper, newLine);
        return sb.ToString();
    }

    public static StringHelperKind GetRequiredHelpers(StringOperationKind operation) => operation switch
    {
        StringOperationKind.Equals => ExpandDependencies(StringHelperKind.Equals),
        StringOperationKind.CompareOrdinal => ExpandDependencies(StringHelperKind.CompareOrdinal),
        StringOperationKind.StartsWith or StringOperationKind.StartsWithChar => ExpandDependencies(StringHelperKind.StartsWith),
        StringOperationKind.EndsWith or StringOperationKind.EndsWithChar => ExpandDependencies(StringHelperKind.EndsWith),
        StringOperationKind.IndexOfChar => ExpandDependencies(StringHelperKind.IndexOfChar),
        StringOperationKind.IndexOfString => ExpandDependencies(StringHelperKind.IndexOfString),
        StringOperationKind.ContainsChar or StringOperationKind.ContainsString => ExpandDependencies(StringHelperKind.Contains),
        StringOperationKind.Substring or StringOperationKind.SubstringFrom => ExpandDependencies(StringHelperKind.Substring),
        StringOperationKind.Concat2 or StringOperationKind.Concat3 => ExpandDependencies(StringHelperKind.Concat),
        StringOperationKind.Trim or StringOperationKind.TrimStart or StringOperationKind.TrimEnd => ExpandDependencies(StringHelperKind.Trim),
        StringOperationKind.IsNullOrEmpty => ExpandDependencies(StringHelperKind.IsNullOrEmpty),
        StringOperationKind.IsNullOrWhiteSpace => ExpandDependencies(StringHelperKind.IsNullOrWhiteSpace),
        _ => StringHelperKind.None
    };

    public static bool RequiresMemoryArena(StringOperationKind operation) =>
        operation is StringOperationKind.Substring or StringOperationKind.SubstringFrom or
            StringOperationKind.Concat2 or StringOperationKind.Concat3;

    public static bool TryRefuseUnsupportedStringCall(
        IInvocationOperation invocation,
        IMethodSymbol caller,
        MarkedContext context)
    {
        var method = invocation.TargetMethod;
        if (!IsStringType(method.ContainingType))
            return false;

        if (string.Equals(method.Name, "GetHashCode", StringComparison.Ordinal))
        {
            context.RefuseMethod(
                method,
                caller,
                invocation.Syntax.GetLocation(),
                "string.GetHashCode() produces a randomized value per process run in .NET",
                "Compare the strings directly or pass a deterministic hash value as a parameter");
            return true;
        }

        if (TryRefuseStringComparisonArgument(invocation, caller, context))
            return true;

        return TryRefuseImplicitCultureOverload(invocation, caller, context);
    }

    public static bool TryClassifyStringCall(
        IInvocationOperation invocation,
        IMethodSymbol caller,
        MarkedContext context,
        out StringOperationKind operation)
    {
        operation = StringOperationKind.None;
        var method = invocation.TargetMethod;
        if (!IsStringType(method.ContainingType))
            return false;

        if (TryRefuseUnsupportedStringCall(invocation, caller, context))
            return false;

        operation = ClassifySupportedMethod(method);
        return operation != StringOperationKind.None;
    }

    private static bool TryRefuseStringComparisonArgument(
        IInvocationOperation invocation,
        IMethodSymbol caller,
        MarkedContext context)
    {
        foreach (var arg in invocation.Arguments)
        {
            if (!IsStringComparisonType(arg.Parameter?.Type))
                continue;

            var constant = arg.Value.ConstantValue;
            if (constant.HasValue && constant.Value is int raw && raw == (int)StringComparison.Ordinal)
                continue;

            var modeName = constant.HasValue && constant.Value is int mode
                ? FormatComparisonName(mode)
                : "non-constant StringComparison";
            context.RefuseMethod(
                invocation.TargetMethod,
                caller,
                invocation.Syntax.GetLocation(),
                $"culture-sensitive or non-ordinal string comparison '{modeName}' has no exact CUDA translation",
                "Use StringComparison.Ordinal");
            return true;
        }
        return false;
    }

    private static bool TryRefuseImplicitCultureOverload(
        IInvocationOperation invocation,
        IMethodSymbol caller,
        MarkedContext context)
    {
        var method = invocation.TargetMethod;
        if (HasStringComparisonParameter(method))
            return false;

        var isImplicitCulture = method.Name switch
        {
            "Compare" or "CompareTo" => true,
            "StartsWith" or "EndsWith" => method.Parameters.Length == 1 && IsStringType(method.Parameters[0].Type),
            "IndexOf" => method.Parameters.Length is 1 or 2 && IsStringType(method.Parameters[0].Type),
            _ => false
        };
        if (!isImplicitCulture)
            return false;

        context.RefuseMethod(
            method,
            caller,
            invocation.Syntax.GetLocation(),
            $"string.{method.Name} without StringComparison uses CurrentCulture in .NET",
            "Use StringComparison.Ordinal or string.CompareOrdinal");
        return true;
    }

    private static bool HasStringComparisonParameter(IMethodSymbol method)
    {
        foreach (var param in method.Parameters)
        {
            if (IsStringComparisonType(param.Type))
                return true;
        }
        return false;
    }

    private static StringOperationKind ClassifySupportedMethod(IMethodSymbol method)
    {
        var p = method.Parameters;
        return method.Name switch
        {
            "Equals" => ClassifyEquals(method, p),
            "CompareOrdinal" when method.IsStatic && p.Length == 2 && IsStringType(p[0].Type) && IsStringType(p[1].Type) =>
                StringOperationKind.CompareOrdinal,
            "Compare" when method.IsStatic && p.Length == 3 && IsStringType(p[0].Type) && IsStringType(p[1].Type) && IsStringComparisonType(p[2].Type) =>
                StringOperationKind.CompareOrdinal,
            "StartsWith" => ClassifyStartsOrEnds(p, StringOperationKind.StartsWith, StringOperationKind.StartsWithChar),
            "EndsWith" => ClassifyStartsOrEnds(p, StringOperationKind.EndsWith, StringOperationKind.EndsWithChar),
            "IndexOf" => ClassifyIndexOf(p),
            "Contains" => ClassifyContains(p),
            "Substring" => ClassifySubstring(p),
            "Concat" => ClassifyConcat(method, p),
            "Trim" when !method.IsStatic && p.Length == 0 => StringOperationKind.Trim,
            "TrimStart" when !method.IsStatic && p.Length == 0 => StringOperationKind.TrimStart,
            "TrimEnd" when !method.IsStatic && p.Length == 0 => StringOperationKind.TrimEnd,
            "IsNullOrEmpty" when method.IsStatic && p.Length == 1 && IsStringType(p[0].Type) => StringOperationKind.IsNullOrEmpty,
            "IsNullOrWhiteSpace" when method.IsStatic && p.Length == 1 && IsStringType(p[0].Type) => StringOperationKind.IsNullOrWhiteSpace,
            _ => StringOperationKind.None
        };
    }

    private static StringOperationKind ClassifyEquals(IMethodSymbol method, ImmutableArray<IParameterSymbol> p)
    {
        if (method.IsStatic)
        {
            if (p.Length == 2 && IsStringType(p[0].Type) && IsStringType(p[1].Type))
                return StringOperationKind.Equals;
            if (p.Length == 3 && IsStringType(p[0].Type) && IsStringType(p[1].Type) && IsStringComparisonType(p[2].Type))
                return StringOperationKind.Equals;
            return StringOperationKind.None;
        }
        if (p.Length == 1 && IsStringType(p[0].Type))
            return StringOperationKind.Equals;
        if (p.Length == 2 && IsStringType(p[0].Type) && IsStringComparisonType(p[1].Type))
            return StringOperationKind.Equals;
        return StringOperationKind.None;
    }

    private static StringOperationKind ClassifyStartsOrEnds(
        ImmutableArray<IParameterSymbol> p,
        StringOperationKind stringOp,
        StringOperationKind charOp)
    {
        if (p.Length == 1 && p[0].Type.SpecialType == SpecialType.System_Char)
            return charOp;
        if (p.Length == 2 && IsStringType(p[0].Type) && IsStringComparisonType(p[1].Type))
            return stringOp;
        return StringOperationKind.None;
    }

    private static StringOperationKind ClassifyIndexOf(ImmutableArray<IParameterSymbol> p)
    {
        if (p.Length == 1 && p[0].Type.SpecialType == SpecialType.System_Char)
            return StringOperationKind.IndexOfChar;
        if (p.Length == 2 && p[0].Type.SpecialType == SpecialType.System_Char && p[1].Type.SpecialType == SpecialType.System_Int32)
            return StringOperationKind.IndexOfChar;
        if (p.Length == 2 && IsStringType(p[0].Type) && IsStringComparisonType(p[1].Type))
            return StringOperationKind.IndexOfString;
        if (p.Length == 3 && IsStringType(p[0].Type) && p[1].Type.SpecialType == SpecialType.System_Int32 && IsStringComparisonType(p[2].Type))
            return StringOperationKind.IndexOfString;
        return StringOperationKind.None;
    }

    private static StringOperationKind ClassifyContains(ImmutableArray<IParameterSymbol> p)
    {
        if (p.Length == 1 && p[0].Type.SpecialType == SpecialType.System_Char)
            return StringOperationKind.ContainsChar;
        if (p.Length == 1 && IsStringType(p[0].Type))
            return StringOperationKind.ContainsString;
        if (p.Length == 2 && IsStringType(p[0].Type) && IsStringComparisonType(p[1].Type))
            return StringOperationKind.ContainsString;
        return StringOperationKind.None;
    }

    private static StringOperationKind ClassifySubstring(ImmutableArray<IParameterSymbol> p)
    {
        if (p.Length == 1 && p[0].Type.SpecialType == SpecialType.System_Int32)
            return StringOperationKind.SubstringFrom;
        if (p.Length == 2 && p[0].Type.SpecialType == SpecialType.System_Int32 && p[1].Type.SpecialType == SpecialType.System_Int32)
            return StringOperationKind.Substring;
        return StringOperationKind.None;
    }

    private static StringOperationKind ClassifyConcat(IMethodSymbol method, ImmutableArray<IParameterSymbol> p)
    {
        if (!method.IsStatic)
            return StringOperationKind.None;
        if (p.Length == 2 && IsStringType(p[0].Type) && IsStringType(p[1].Type))
            return StringOperationKind.Concat2;
        if (p.Length == 3 && IsStringType(p[0].Type) && IsStringType(p[1].Type) && IsStringType(p[2].Type))
            return StringOperationKind.Concat3;
        return StringOperationKind.None;
    }

    private static string FormatComparisonName(int mode) => mode switch
    {
        (int)StringComparison.CurrentCulture => "StringComparison.CurrentCulture",
        (int)StringComparison.CurrentCultureIgnoreCase => "StringComparison.CurrentCultureIgnoreCase",
        (int)StringComparison.InvariantCulture => "StringComparison.InvariantCulture",
        (int)StringComparison.InvariantCultureIgnoreCase => "StringComparison.InvariantCultureIgnoreCase",
        (int)StringComparison.OrdinalIgnoreCase => "StringComparison.OrdinalIgnoreCase",
        _ => string.Create(CultureInfo.InvariantCulture, $"StringComparison({mode})")
    };

    private static void AppendIfSet(
        StringBuilder sb,
        StringHelperKind flags,
        StringHelperKind flag,
        string snippet,
        string newLine)
    {
        if ((flags & flag) == StringHelperKind.None)
            return;
        if (sb.Length > 0)
            sb.Append(newLine);
        var normalized = snippet.Replace("\r\n", "\n", StringComparison.Ordinal).Replace("\n", newLine, StringComparison.Ordinal);
        sb.Append(normalized).Append(newLine);
    }
}
