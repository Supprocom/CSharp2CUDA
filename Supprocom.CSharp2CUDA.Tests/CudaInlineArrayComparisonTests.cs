using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Pointer ordering is allowed only between addresses in the same allocation or fixed buffer; ordering distinct
// allocations or null pointers is refused because C++/CUDA pointer ordering across objects is undefined.
public sealed class CudaInlineArrayComparisonTests
{
    private const string Pairs = nameof(CudaInlineArrayComparisonTests);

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

    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void TranspileRefusesInvalidPointerOrdering(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(Values + body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesAComparisonThatMeansTheSame(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    // Same allocation and parameter ordering with null equality, and fixed buffer equality across distinct structs.
    [Theory]
    [InlineData(
        "int* p = result; int* end = result + a; int n = 0; while (p < end) { p++; n++; } " +
        "int* q = null; if (a > 0) q = result; " +
        "result[0] = n + (q != null && q < result + 1 ? 1 : 0) + (&x.V[0] < &x.V[1] ? 1 : 0);")]
    [InlineData("int* p = x.V; int* q = y.V; result[0] = p == q ? 1 : 0;")]
    public void AcceptsAComparisonInOneObjectOrForEquality(string body) =>
        CudaTestCompiler.Translate(Source(Values + body));

    [Fact]
    public void ReadOnlyPointerInlineArrayDoesNotEmitConstCast()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
            public struct P { public fixed int V[4]; }
            [CudaGlobal(Name = "k")]
            public static void K([CudaReadOnly] P* ro, int* outp)
            {
                int* p = ro->V;
                int* q = ro[0].V;
                outp[0] = p[0] + q[1];
            }
            """);

        Assert.DoesNotContain("const_cast", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void AcceptsInlineArrayWalksViaInParameterThisAndRefLocal()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);

        CudaTestCompiler.AssertContains(cuda, "int _e0[4];", "csharp2cuda_inline_index");
    }

    private static string Source(string body) =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"].Replace("{{C#}}", body, StringComparison.Ordinal);
}
