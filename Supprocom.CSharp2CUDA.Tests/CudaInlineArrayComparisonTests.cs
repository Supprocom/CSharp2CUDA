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
        "int* p = x.V; P* hack = (P*)x.V; *hack = y; int* q = x.V; result[0] = p == q ? 1 : 0;",
        "P* cells = (P*)result; int* p = cells[0].V; *((int**)&cells[0]) = y.V; int* q = cells[0].V; result[0] = p == q ? 1 : 0;",
        "int* p = x.V; new Span<P>(&x, 1).Clear(); int* q = x.V; result[0] = p == q ? 1 : 0;",
        "Span<P> s = new Span<P>(&x, 1); int* p = x.V; s.Clear(); int* q = x.V; result[0] = p == q ? 1 : 0;",
        "result[0] = (x.V + (long)x.V) - (long)y.V == x.V ? 1 : 0;",
        "result[0] = x.V + (int)((long)x.V ^ (long)y.V) == x.V ? 1 : 0;",
        "result[0] = ((long)x.V + y.V) == y.V ? 1 : 0;",
        "result[0] = ((long)x.V ^ (long)y.V) == 0 ? 1 : 0;",
        "result[0] = (long)x.V + (-(long)y.V) == 0 ? 1 : 0;",
        "long i = (long)x.V; i ^= (long)y.V; result[0] = i == 0 ? 1 : 0;",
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

    public static TheoryData<string> ExtraRefusedCases() => new()
    {
        "Q q = default; P* s = &q.A; int* p = (s + 1)->V; q.B = y; int* r = (s + 1)->V; result[0] = p == r ? 1 : 0;",
        "U u = default; int* p = u.A.V; u.B = y; int* r = u.A.V; result[0] = p == r ? 1 : 0;",
        "Holder h = new Holder(x.V, Swap(ref x, y)); int* q = x.V; result[0] = h.First == q ? 1 : 0; static int Swap(ref P v, P other) { v = other; return 0; }",
        "Comparer cmp = default; result[0] = cmp.Equals((long)x.V, (long)y.V) ? 1 : 0;",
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
    public void ReadOnlyPointerInlineArrayDoesNotEmitConstCast()
    {
        var source = """
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct P { [CudaInlineArray(4)] public int* V; }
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

    [Theory]
    [MemberData(nameof(ExtraRefusedCases))]
    public void TranspileRefusesExtraInlineArrayComparisons(string body)
    {
        var source = $$"""
            using System;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            {{Types}}
            internal unsafe struct N { [CudaInlineArray(4)] public P* Inner; }
            internal struct Q { public P A; public P B; }
            [StructLayout(LayoutKind.Explicit)]
            internal struct U { [FieldOffset(0)] public P A; [FieldOffset(0)] public P B; }
            internal unsafe struct Holder { public int* First; public Holder(int* first, int ignored) { First = first; } }
            [CudaExternal]
            internal struct Comparer { [CudaExternal] public bool Equals(long left, long right) => throw new NotSupportedException(); }

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaGlobal(Name = "k")]
                private static void K([CudaReadOnly] int* input, int* result)
                {
                    int a = input[0];
                    {{Values}}{{body}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("private static void SwapIn(ref P v, P other) => v = other;", "SwapIn(ref x, y); int* p = x.V; SwapIn(ref x, y); int* q = x.V; result[0] = p == q ? 1 : 0;")]
    [InlineData("private static void Overwrite(P* c, P v) => c[0] = v;", "P* cells = (P*)result; Overwrite(cells, y); int* p = cells[0].V; Overwrite(cells, y); int* q = cells[0].V; result[0] = p == q ? 1 : 0;")]
    [InlineData("private static int WriteAndKeep(P* s, int m, P other) { *s = other; return m; }", "P z = y; ref P r = ref x; int m1 = (int)(long)r.V; _ = WriteAndKeep(&z, m1, y); r = ref z; int m2 = (int)(long)r.V; int q = WriteAndKeep(&z, m2, y); result[0] = q == (int)(long)r.V ? 1 : 0;")]
    [InlineData("", "N n = default; int* p = n.Inner[0].V; n.Inner[0] = y; int* q = n.Inner[0].V; result[0] = p == q ? 1 : 0;")]
    public void TranspileRefusesCachedMethodWritesAndNestedStructInlineArrayWrites(string helper, string body)
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            {{Types}}
            internal unsafe struct N { [CudaInlineArray(4)] public P* Inner; }
            [TranspileToCUDA]
            public static unsafe class CacheModule
            {
                {{helper}}

                [CudaGlobal(Name = "k")]
                private static void K([CudaReadOnly] int* input, int* result)
                {
                    int a = input[0];
                    {{Values}}{{body}}
                }
            }
            """;

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA005");
    }

    [Fact]
    public void TranspileRefusesInlineArrayComparisonAcrossExternalCallsAndUnfollowedBodies()
    {
        // Note: SwapIn and Overwrite with cache hits are also covered in RefusedCases; test the raw CudaAddressAnalysis
        // path on External(ref x) and External(cells) without tripping CS2CUDA036 on the external boundary.
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;

            {{Types}}

            [TranspileToCUDA]
            public static unsafe class ExternalModule
            {
                [CudaExternal]
                private static void Reset(ref P v) => throw new NotSupportedException();

                [CudaExternal]
                private static void ResetCells(P* cells) => throw new NotSupportedException();

                [CudaGlobal(Name = "k")]
                private static void K([CudaReadOnly] int* input, int* result)
                {
                    int a = input[0];
                    {{Values}}
                    int* p = x.V;
                    Reset(ref x);
                    int* q = x.V;
                    result[0] = p == q ? 1 : 0;
                    P* cells = (P*)result;
                    int* cp = cells[0].V;
                    ResetCells(cells);
                    int* cq = cells[0].V;
                    result[1] = cp == cq ? 1 : 0;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        // Expect CS2CUDA036 from boundary check; directly verify CudaAddressAnalysis.Analyze reports CS2CUDA005 for both Reset calls.
        Assert.Contains(result.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA036", StringComparison.Ordinal));
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var diagnostics = System.Collections.Immutable.ImmutableArray.CreateBuilder<Microsoft.CodeAnalysis.Diagnostic>();
        var classes = compilation.SyntaxTrees.First().GetRoot()
            .DescendantNodes()
            .OfType<Microsoft.CodeAnalysis.CSharp.Syntax.ClassDeclarationSyntax>()
            .ToArray();
        var plan = Supprocom.CSharp2CUDA.CudaEmissionPlan.Create(
            compilation,
            classes,
            [],
            new Supprocom.CSharp2CUDA.CudaTranspilationOptions(),
            diagnostics);
        var addresses = System.Collections.Immutable.ImmutableArray.CreateBuilder<Microsoft.CodeAnalysis.Diagnostic>();
        var analysis = new Supprocom.CSharp2CUDA.Semantics.CudaAddressAnalysis(plan, addresses);
        analysis.Analyze();
        Assert.Equal(2, addresses.Count(static item => string.Equals(item.Id, "CS2CUDA005", StringComparison.Ordinal)));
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
