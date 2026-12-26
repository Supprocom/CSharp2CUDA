using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// An inline array is one pointer in C# and an array inside each struct in CUDA, so the addresses of two inline arrays
// are compared only when both surely come from the same struct value.
public sealed class CudaInlineArrayComparisonTests
{
    private const string Pairs = nameof(CudaInlineArrayComparisonTests);

    private const string Types =
        "internal unsafe struct P { [CudaInlineArray(4)] public int* V; public int N; public void Clear() { for (int* p = this.V; p != this.V + 4; p++) *p = 0; } }";

    private const string Values = "P x = default; x.N = a; P y = x; ";

    public static TheoryData<string> RefusedCases() => new()
    {
        "int* p = x.V; int* q = y.V; result[0] = p == q ? 1 : 0;",
        "int* p = x.V; int* q = y.V; result[0] = p != q ? 1 : 0;",
        "int* p = x.V; int* q = y.V; result[0] = p < q ? 1 : 0;",
        "int* p = x.V; int* q = y.V; result[0] = p >= q ? 1 : 0;",
        "result[0] = x.V + 1 == y.V + 1 ? 1 : 0;",
        "result[0] = &x.V[0] == &y.V[0] ? 1 : 0;",
        "result[0] = ((long)x.V, 1) == ((long)y.V, 1) ? 1 : 0;",
        "result[0] = (long)x.V - (long)y.V == 0 ? 1 : 0;",
        "long i = (long)x.V; long j = (long)y.V; result[0] = i == j ? 1 : 0;",
        "int i = (int)(long)x.V; int j = (int)(long)y.V; result[0] = i - j;",
        "long i = (long)x.V; i -= (long)y.V; result[0] = (int)i;",
        "result[0] = Same(x.V, y.V); static int Same(int* p, int* q) => p == q ? 1 : 0;",
        "result[0] = Id(x.V) == Id(y.V) ? 1 : 0; static int* Id(int* p) => p;",
        "int* p = a > 0 ? x.V : y.V; result[0] = p == x.V + 0 ? 1 : 0;",
        "int* p = x.V; x = y; int* q = x.V; result[0] = p == q ? 1 : 0;",
        "int* p = x.V; Reset(ref x); int* q = x.V; result[0] = p == q ? 1 : 0; static void Reset(ref P v) => v = default;",
        "int* p = x.V; P* at = &x; *at = y; result[0] = p == x.V + 0 ? 1 : 0;",
        "int* p = null; for (int i = 0; i < 2; i++) { x = y; if (i > 0) result[0] = p == x.V + 0 ? 1 : 0; p = x.V; }",
        "int** held = stackalloc int*[2]; held[0] = x.V; held[1] = y.V; result[0] = held[0] == held[1] ? 1 : 0;",
        "(long, long) both = ((long)x.V, (long)y.V); result[0] = both.Item1 == both.Item2 ? 1 : 0;",
        "P* cells = (P*)result; result[0] = cells[0].V + 0 == cells[1].V + 0 ? 1 : 0;",
        "int* p = x.V; int* q = y.V; bool Test() => p == q; result[0] = Test() ? 1 : 0;",
        "result[0] = x.V == y.V ? 1 : 0;",
        "ref P r = ref x; int* p = r.V; r = ref y; result[0] = p == r.V ? 1 : 0;",
        "ref P r = ref x; int* p = r.V; x = y; result[0] = p == r.V ? 1 : 0;",
        "int* p = x.V; P* cells = (P*)result; int i = 0; int* q = cells[i].V; int* at = &i; *at = 1; result[0] = q == cells[i].V ? 1 : 0;",
        "P* cells = (P*)result; int* p = cells[0].V; cells[0] = y; result[0] = p == cells[0].V ? 1 : 0;",
        "P* s = &x; int* p = s->V; x = y; result[0] = p == s->V ? 1 : 0;",
        "int* p = x.V; (x, y) = (y, x); result[0] = p == x.V + 0 ? 1 : 0;",
        "int* p = x.V; Copy(&x, &y); result[0] = p == x.V + 0 ? 1 : 0; static void Copy(P* to, P* from) => *to = *from;",
        "P z = y; int* p = x.V; int* q = z.V; result[0] = p <= q ? 1 : 0;",
        "result[0] = x.V + 1 > y.V + 1 ? 1 : 0;",
        "P* s = &x; int* p = s->V; s = &y; result[0] = p == s->V ? 1 : 0;",
        "P* s = &x; int* p = s->V; *s = y; result[0] = p == s->V ? 1 : 0;",
        "P* cells = (P*)result; int i = a; int* p = cells[i].V; i++; result[0] = p == cells[i].V ? 1 : 0;",
        "result[0] = Start(&x) == Start(&y) ? 1 : 0; static int* Start(P* s) => s->V;",
    };

    public static TheoryData<string, string> AcceptedCases() => new()
    {
        { "two_addresses_in_one_array", "int* p = x.V; int* end = x.V + 4; while (p < end) *p++ = a; result[0] = x.V[3];" },
        { "element_addresses_of_one_array", "result[0] = &x.V[0] != &x.V[1] ? 1 : 0;" },
        { "one_array_given_to_a_method", "result[0] = Same(x.V, x.V + 1); static int Same(int* p, int* q) => p == q ? 1 : 0;" },
        { "array_of_a_struct_behind_a_pointer", "P* s = &y; int* p = s->V; int* end = p + 4; result[0] = p < end ? 1 : 0;" },
        { "other_memory_compared", "x.V[0] = a; int* p = result; result[0] = p == result + 1 ? x.V[0] : y.N;" },
        { "elements_compared", "result[0] = x.V[0] == y.V[0] ? 1 : 0;" },
        { "inline_array_against_null", "int* p = x.V; result[0] = p == null ? y.N : 0;" },
        { "walk_to_the_end_written_again", "P* s = &y; int* p = s->V; while (p < s->V + 4) p++; result[0] = p == s->V + 4 ? 1 : 0;" },
        { "walk_an_array_of_a_local", "for (int* p = x.V; p != x.V + 4; p++) *p = a; result[0] = x.V[1];" },
        { "walk_an_array_of_a_parameter", "Fill(x, a); static void Fill(P v, int a) { for (int* p = v.V; p != v.V + 4; p++) *p = a; }" },
        { "walk_an_array_of_an_in_parameter", "result[0] = Count(in x); static int Count(in P v) { int n = 0; int* p = v.V; while (p < v.V + 4) { p++; n++; } return n; }" },
        { "walk_an_array_of_an_element", "P* cells = (P*)result; int i = a; int* p = cells[i].V; while (p < cells[i].V + 4) *p++ = 0;" },
        { "walk_an_array_of_this", "x.Clear(); result[0] = x.V[0];" },
        { "order_within_one_array", "int* p = x.V + 1; result[0] = p > x.V && x.V <= p && p >= x.V ? 1 : 0;" },
        { "walk_an_array_through_a_ref_local", "ref P r = ref x; for (int* p = r.V; p < r.V + 4; p++) *p = a; result[0] = x.V[1];" },
        { "order_of_other_addresses", "int* p = result; result[0] = p < result + 1 ? 1 : 0;" },
        { "array_against_itself", "result[0] = x.V == x.V ? 1 : 0;" },
    };

    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void TranspileRefusesToCompareTheArraysOfTwoStructValues(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(Values + body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [MemberData(nameof(AcceptedCases))]
    public void TranslatesAComparisonThatMeansTheSame(string name, string body)
    {
        CudaTranslationPairs.AssertPair(Pairs, name, Values + body, CudaTestCompiler.Transpile(Source(Values + body)));
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, Source("{{body}}"));
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, AcceptedCases().Select(static row => (string)row[0]));
    }

    private static string Source(string body) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        {{Types}}

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            [CudaGlobal(Name = "k")]
            private static void K([CudaReadOnly] int* input, int* result)
            {
                int a = input[0];
                {{body}}
            }
        }
        """;
}
