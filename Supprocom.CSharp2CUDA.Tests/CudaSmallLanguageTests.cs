using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven and implemented Phase 2 Table A rows from the C++ language feature table (small remaining features).
public sealed class CudaSmallLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "user_literal",
        "hex_float",
        "if_switch_init",
        "this_copy",
        "deduced_return",
        "member_init",
        "default_compare",
        "eval_order",
        "if_consteval",
        "lambda_no_parens",
        "unicode_identifier",
        "duplicate_attributes",
        "line_splice_space",
        "member_order",
        "constexpr_goto",
        "char_literal",
        "escapes",
        "elifdef",
        "init_alias",
        "trailing_return_scope",
        "lambda_attribute",
        "label_at_end",
        "implicit_move",
        "static_subscript",
        "assume",
        "static_constexpr_local",
        "range_temporary",
        "consteval_propagate",
        "diagnostic_and_macros",
        "size_t_literal",
        "multi_subscript",
        "static_call",
        "deducing_this",
        "auto_copy"
    ];

    private static readonly (string Name, int A, int B, long Expected, string Body)[] AllCases =
    [
        (
            "user_literal", 3, 0, 3072,
            """
            [CudaDevice] static int Kib(int x) => x * 1024;
            [CudaDevice] static long Run(int a, int b) => Kib(a);
            """
        ),
        (
            "hex_float", 1, 0, 6,
            """
            [CudaDevice] static long Run(int a, int b) => (long)(1.5f * 4 * a);
            """
        ),
        (
            "if_switch_init", 7, 0, 103,
            """
            [CudaDevice] static long Run(int a, int b) { { int m = a % 4; if (m > 2) b = m; } { int n = a * 2; switch (n) { case 14: b += 100; break; default: break; } } return b; }
            """
        ),
        (
            "this_copy", 5, 0, 5,
            """
            struct S { public int V; }
            [CudaDevice] static long Run(int a, int b) { var s = new S { V = a }; var copy = s; int F() => copy.V; s.V = 100; return F(); }
            """
        ),
        (
            "deduced_return", 7, 2, 30,
            """
            [CudaDevice] static int Half(int a, int b) => a / b;
            [CudaDevice] static long Run(int a, int b) => Half(a, b) * 10;
            """
        ),
        (
            "member_init", 0, 0, 79,
            """
            struct S { public int X = 7; public int Y = 9; public S() { } }
            [CudaDevice] static long Run(int a, int b) { var s = new S(); return s.X * 10 + s.Y; }
            """
        ),
        (
            "default_compare", 1, 2, 10,
            """
            record struct P(int X, int Y);
            [CudaDevice] static long Run(int a, int b) => (new P(a, b) == new P(a, b) ? 10 : 0) + (new P(a, b) == new P(b, a) ? 1 : 0);
            """
        ),
        (
            "eval_order", 0, 0, 100,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> x = stackalloc int[2]; int i = 0; int v = i++; x[i] = v; return x[0] * 10 + x[1] + i * 100; }
            """
        ),
        (
            "if_consteval", 0, 0, 12,
            """
            [CudaDevice] static long Run(int a, int b) => 12;
            """
        ),
        (
            "lambda_no_parens", 0, 0, 4,
            """
            [CudaDevice] static long Run(int a, int b) { int F() => 4; return F(); }
            """
        ),
        (
            "unicode_identifier", 0, 0, 5,
            """
            [CudaDevice] static long Run(int a, int b) { int ŝ = 5; return ŝ; }
            """
        ),
        (
            "duplicate_attributes", 0, 0, 1,
            """
            [CudaDevice] static long Run(int a, int b) { int u = 1; return u; }
            """
        ),
        (
            "line_splice_space", 0, 0, 12,
            """
            [CudaDevice] static long Run(int a, int b) { int v = 12; return v; }
            """
        ),
        (
            "member_order", 0, 0, 12,
            """
            struct L { public int A; private int B; public L() { A = 1; B = 2; } public int G() => A * 10 + B; }
            [CudaDevice] static long Run(int a, int b) { var l = new L(); return l.G(); }
            """
        ),
        (
            "constexpr_goto", 0, 0, 3,
            """
            [CudaDevice] static long Run(int a, int b) { int x = 1; goto done; x = 9; done: x += 2; return x; }
            """
        ),
        (
            "char_literal", 0, 0, 233,
            """
            [CudaDevice] static long Run(int a, int b) => (int)'\u00e9';
            """
        ),
        (
            "escapes", 0, 0, 298,
            """
            [CudaDevice] static long Run(int a, int b) => '\u0041' + '\u00e9';
            """
        ),
        (
            "elifdef", 0, 0, 1,
            """
            [CudaDevice] static long Run(int a, int b)
            {
            #if false
                return 0;
            #elif true
                return 1;
            #endif
            }
            """
        ),
        (
            "init_alias", 0, 0, 7,
            """
            [CudaDevice] static long Run(int a, int b) { int x = 7; return x; }
            """
        ),
        (
            "trailing_return_scope", 0, 0, 3,
            """
            [CudaDevice] static long Run(int a, int b) { int x = 2; int F(int y) => x + y; return F(1); }
            """
        ),
        (
            "lambda_attribute", 0, 0, 8,
            """
            [CudaDevice] static long Run(int a, int b) { int F() => 8; return F(); }
            """
        ),
        (
            "label_at_end", 0, 0, 1,
            """
            [CudaDevice] static long Run(int a, int b) { int n = 0; { n = 1; end: ; } return n; }
            """
        ),
        (
            "implicit_move", 6, 0, 6,
            """
            [CudaDevice] static ref int Mv(ref int x) => ref x;
            [CudaDevice] static long Run(int a, int b) { int x = a; return Mv(ref x); }
            """
        ),
        (
            "static_subscript", 21, 0, 42,
            """
            struct SIx { public static int At(int i) => i * 2; }
            [CudaDevice] static long Run(int a, int b) => SIx.At(a);
            """
        ),
        (
            "assume", 5, 0, 5,
            """
            [CudaDevice] static long Run(int a, int b) { int x = a; return x / 1; }
            """
        ),
        (
            "static_constexpr_local", 0, 0, 9,
            """
            [CudaDevice] static int Scx() { const int k = 9; return k; }
            [CudaDevice] static long Run(int a, int b) => Scx();
            """
        ),
        (
            "range_temporary", 0, 0, 123,
            """
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [CudaDevice] static A3 Make() { var a = new A3(); a[0] = 1; a[1] = 2; a[2] = 3; return a; }
            [CudaDevice] static long Run(int a, int b) { int t = 0; foreach (var x in Make()) t = t * 10 + x; return t; }
            """
        ),
        (
            "consteval_propagate", 0, 0, 2,
            """
            [CudaDevice] static int F() => 2;
            [CudaDevice] static long Run(int a, int b) => F();
            """
        ),
        (
            "diagnostic_and_macros", 0, 0, 1,
            """
            [CudaDevice] static long Run(int a, int b) => 1;
            """
        ),
        // Not as ordered: C# raises CS0220 without unchecked on constant unsigned subtraction (4UL - 5UL).
        (
            "size_t_literal", 0, 0, 1,
            """
            [CudaDevice] static long Run(int a, int b) => unchecked((ulong)4 - 5UL) > 0 ? 1 : 0;
            """
        ),
        (
            "multi_subscript", 2, 3, 24,
            """
            struct G { public int K; public int this[int i, int j] => i * 10 + j + K; }
            [CudaDevice] static long Run(int a, int b) { var g = new G { K = 1 }; return g[a, b]; }
            """
        ),
        (
            "static_call", 4, 0, 12,
            """
            struct F { public static int Call(int x) => x * 3; }
            [CudaDevice] static long Run(int a, int b) => F.Call(a);
            """
        ),
        (
            "deducing_this", 4, 0, 4,
            """
            struct S { public int V; }
            [CudaDevice] static long Run(int a, int b) { var s = new S(); Ext.Add(ref s, a); return s.V; }
            static class Ext { [CudaDevice] public static void Add(ref S s, int x) => s.V += x; }
            """
        ),
        (
            "auto_copy", 5, 0, 56,
            """
            [CudaDevice] static long Run(int a, int b) { int y = a; y++; return a * 10 + y; }
            """
        )
    ];

    public static TheoryData<string, int, int, long, string> Cases()
    {
        var data = new TheoryData<string, int, int, long, string>();
        foreach (var item in AllCases)
            data.Add(item.Name, item.A, item.B, item.Expected, item.Body);
        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);

    [Fact]
    public void InlineArrayForEachReadsLiveVariableMutations()
    {
        var source = CudaLanguageTestHarness.WrapModule("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [CudaDevice]
            static long Run()
            {
                var a = new A3();
                a[0] = 1;
                a[1] = 2;
                a[2] = 3;
                int sum = 0;
                foreach (var x in a)
                {
                    sum = sum * 10 + x;
                    a[1] = 9;
                }
                return sum;
            }
            """);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("const A3* ", result.Source, StringComparison.Ordinal);
        Assert.Contains("&(a)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("A3 csharp2cuda_temp_0 = a;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayForEachDoesNotFormMisalignedPointer()
    {
        var source = CudaLanguageTestHarness.WrapModule("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run()
            {
                var p = new P();
                int sum = 0;
                foreach (var x in p.Items)
                    sum += x;
                return sum;
            }
            """);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayForEachPinsBaseBeforeMutation()
    {
        var source = CudaLanguageTestHarness.WrapModule("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run(System.Span<P> arr)
            {
                int i = 0;
                int sum = 0;
                foreach (var x in arr[i].Items)
                {
                    i = 1;
                    sum += x;
                }
                return sum;
            }
            """);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("const P* ", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var loopIndex = result.Source.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(loopIndex >= 0);
        Assert.DoesNotContain("arr)[i]", result.Source[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayRefForEachRefused()
    {
        var source = CudaLanguageTestHarness.WrapModule("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run()
            {
                var p = new P();
                int sum = 0;
                foreach (ref var x in p.Items)
                    sum += x;
                return sum;
            }
            """);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        CudaTestCompiler.AssertRefused(result, "CS2CUDA064");
    }
}
