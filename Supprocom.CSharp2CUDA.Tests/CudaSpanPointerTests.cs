using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// new Span<T>(pointer, length): C# takes the pointer as void*, which must not lose that it may only be read.
// Translations/CudaSpanPointerTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaSpanPointerTests
{
    private const string Pairs = nameof(CudaSpanPointerTests);

    [Theory]
    [InlineData("var s = new Span<int>(input, 2);")]
    [InlineData("var s = new Span<int>(input + 1, 1);")]
    [InlineData("var s = new Span<int>((void*)input, 2);")]
    [InlineData("var s = new Span<byte>((byte*)input, 8);")]
    [InlineData("int* q = input; var s = new Span<int>(q, 2);")]
    [InlineData("var s = new Span<int>(result[0] == 0 ? input : input + 1, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { 0 => input, _ => input + 1 }, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { < 1 => input, _ => input + 1 }, 1);")]
    public void TranspileRefusesAWritableSpanOverAReadOnlyPointer(string declaration)
    {
        var result = CudaTestCompiler.Transpile(Source(declaration + " result[0] = s.Length;"));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    public static TheoryData<string> CaseNames() => new(Cases.Keys);

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranslatesASpanOverAPointerToTheExpectedCuda(string name)
    {
        var body = Cases[name];

        CudaTranslationPairs.AssertPair(Pairs, name, body, CudaTestCompiler.Transpile(Source(body)));
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, Template);
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Cases.Keys);
    }

    private static string Source(string body) => Template.Replace("{{body}}", body, StringComparison.Ordinal);

    private const string Template = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class SpanModule
        {
            [CudaGlobal(Name = "k")]
            private static void K([CudaReadOnly] int* input, int* result)
            {
                {{body}}
            }
        }
        """;

    private static readonly Dictionary<string, string> Cases = new(StringComparer.Ordinal)
    {
        ["read_only_span_over_a_pointer"] =
            "var s = new ReadOnlySpan<int>(input, 2); result[0] = s[0] * 10 + s[1];",
        ["read_only_span_over_a_void_pointer_offset"] =
            "var s = new ReadOnlySpan<int>((void*)(input + 1), 1); result[0] = s[0];",
        ["read_only_span_over_a_conditional_pointer"] =
            "var s = new ReadOnlySpan<int>(result[0] == 0 ? input : input + 1, 1); result[0] = s[0];",
        ["read_only_span_over_a_switch_of_pointers"] =
            "var s = new ReadOnlySpan<int>(result[0] switch { 0 => input, _ => input + 1 }, 1); result[0] = s[0];",
        ["read_only_span_over_a_relational_switch_of_pointers"] =
            "var s = new ReadOnlySpan<int>(result[0] switch { < 1 => input + 1, _ => input }, 1); result[0] = s[0];",
        ["writable_span_over_a_byte_pointer"] =
            "byte* bytes = (byte*)result; var s = new Span<int>(bytes, 1); s[0] = input[0] + 1;",
    };
}
