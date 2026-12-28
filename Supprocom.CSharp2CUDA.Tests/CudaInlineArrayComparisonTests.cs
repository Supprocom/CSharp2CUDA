using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Pointer ordering is allowed only between addresses in the same allocation or fixed buffer; ordering distinct
// allocations or null pointers is refused because C++/CUDA pointer ordering across objects is undefined.
public sealed class CudaInlineArrayComparisonTests
{
    private const string Pairs = nameof(CudaInlineArrayComparisonTests);

    private const string Types =
        "internal unsafe struct P { public fixed int V[4]; public int N; }";

    private const string Values = "P x = default; x.N = a; P y = x; ";

    public static TheoryData<string> RefusedCases() => new()
    {
        "int* p = x.V; int* q = y.V; result[0] = p < q ? 1 : 0;",
        "int* p = x.V; int* q = y.V; result[0] = p >= q ? 1 : 0;",
        "P z = y; int* p = x.V; int* q = z.V; result[0] = p <= q ? 1 : 0;",
        "result[0] = x.V + 1 > y.V + 1 ? 1 : 0;",
        "result[0] = &x.V[0] < &y.V[0] ? 1 : 0;",
        "result[0] = Less(x.V, y.V); static int Less(int* p, int* q) => p < q ? 1 : 0;",
        "P* sx = &x; P* sy = &y; result[0] = sx->V < sy->V ? 1 : 0;",
        "int* z = null; result[0] = z < x.V ? 1 : 0;",
        "int* z = null; result[0] = x.V <= z ? 1 : 0;",
        "int u = 1, v = 2; int* pa = &u; int* pb = &v; result[0] = pa < pb ? 1 : 0;",
        "int* l = stackalloc int[2]; int* r = stackalloc int[2]; result[0] = l > r ? 1 : 0;",
        "int* l = stackalloc int[2]; result[0] = l >= result ? 1 : 0;",
        "int* z = (int*)0; result[0] = z < x.V ? 1 : 0;",
        "result[0] = (int*)0 < result ? 1 : 0;",
        "result[0] = (int*)0L <= result ? 1 : 0;",
        "result[0] = (int*)0u > result ? 1 : 0;",
        "result[0] = (int*)0UL >= result ? 1 : 0;",
        "result[0] = (int*)(sbyte)0 < result ? 1 : 0;",
        "result[0] = (int*)(nint)0 < result ? 1 : 0;",
        "result[0] = (int*)(void*)0 < result ? 1 : 0;",
        "result[0] = (int*)(int)'\\0' < result ? 1 : 0;",
        "result[0] = (int*)(ushort)default(char) <= result ? 1 : 0;",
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
        { "walk_an_array_of_an_element", "P* cells = (P*)result; int i = a; int* p = cells[i].V; while (p < cells[i].V + 4) *p++ = 0;" },
        { "order_within_one_array", "int* p = x.V + 1; result[0] = p > x.V && x.V <= p && p >= x.V ? 1 : 0;" },
        { "order_of_other_addresses", "int* p = result; result[0] = p < result + 1 ? 1 : 0;" },
        { "array_against_itself", "result[0] = x.V == x.V ? 1 : 0;" },
    };

    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void TranspileRefusesInvalidPointerOrdering(string body)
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

    [Fact]
    public void AllowsSameAllocationAndParameterOrderingAndNullEquality()
    {
        var source = Source(Values +
            "int* p = result; int* end = result + a; int n = 0; while (p < end) { p++; n++; } " +
            "int* q = null; if (a > 0) q = result; " +
            "result[0] = n + (q != null && q < result + 1 ? 1 : 0) + (&x.V[0] < &x.V[1] ? 1 : 0);");
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
    }

    [Fact]
    public void FixedBufferEqualityAcrossDistinctStructValuesIsAccepted()
    {
        var source = Source(Values + "int* p = x.V; int* q = y.V; result[0] = p == q ? 1 : 0;");
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
    }

    [Fact]
    public void ReadOnlyPointerInlineArrayDoesNotEmitConstCast()
    {
        var source = """
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct P { public fixed int V[4]; }
                [CudaGlobal(Name = "k")]
                public static void K([CudaReadOnly] P* ro, int* outp)
                {
                    int* p = ro->V;
                    int* q = ro[0].V;
                    outp[0] = p[0] + q[1];
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("const_cast", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AcceptsInlineArrayWalksViaInParameterThisAndRefLocal()
    {
        const string source = """
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [InlineArray(4)]
            internal struct Quad { private int _e0; }

            internal struct Holder
            {
                public Quad V;
                public int N;
                public void Clear() { for (int i = 0; i < 4; i++) this.V[i] = 0; }
            }

            [TranspileToCUDA]
            public static unsafe class InlineArrayWalkModule
            {
                private static int Count(in Holder v)
                {
                    int sum = 0;
                    for (int i = 0; i < 4; i++)
                        sum += v.V[i];
                    return sum;
                }

                [CudaGlobal(Name = "k")]
                private static void K([CudaReadOnly] int* input, int* result)
                {
                    int a = input[0];
                    Holder x = default;
                    x.Clear();
                    ref Holder r = ref x;
                    for (int i = 0; i < 4; i++)
                        r.V[i] = a;
                    result[0] = Count(in x);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("int _e0[4];", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_inline_index", result.Source, StringComparison.Ordinal);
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
