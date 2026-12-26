using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven and implemented Phase 2 rows from the C++ language feature table (memory shapes and initialisation).
public sealed class CudaLayoutLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "bitfield",
        "bitfield_sizeof",
        "union_layout",
        "union_bitcast",
        "padding",
        "array_in_struct",
        "placement_new",
        "designated_init",
        "initializer_list",
        "structured_binding",
        "ctor_delegation"
    ];

    private static readonly (string Name, int A, int B, long Expected, string Body)[] AllCases =
    [
        (
            "bitfield", 5, 0, -299,
            """
            struct Bits
            {
                uint v;
                public int Lo { get => (int)(v << 29) >> 29; set => v = (v & ~7u) | ((uint)value & 7u); }
                public uint Hi { get => (v >> 3) & 31u; set => v = (v & ~(31u << 3)) | ((value & 31u) << 3); }
            }
            [CudaDevice] static long Run(int a, int b) { var s = new Bits(); s.Lo = a; s.Hi = 33; return s.Lo * 100L + s.Hi; }
            """
        ),
        (
            "bitfield_sizeof", 0, 0, 4,
            """
            struct Bits { uint v; }
            [CudaDevice] static long Run(int a, int b) => System.Runtime.CompilerServices.Unsafe.SizeOf<Bits>();
            """
        ),
        (
            "union_layout", 1, 0, 1065353216,
            """
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Explicit)]
            struct U { [System.Runtime.InteropServices.FieldOffset(0)] public float F; [System.Runtime.InteropServices.FieldOffset(0)] public uint I; }
            [CudaDevice] static long Run(int a, int b) { var u = new U(); u.F = a; return u.I; }
            """
        ),
        (
            "union_bitcast", 1, 0, 1065353216,
            """
            [CudaDevice] static long Run(int a, int b) => System.BitConverter.SingleToUInt32Bits((float)a);
            """
        ),
        (
            "padding", 0, 0, 24,
            """
            struct S { public byte C; public double D; public byte E; }
            [CudaDevice] static long Run(int a, int b) => System.Runtime.CompilerServices.Unsafe.SizeOf<S>();
            """
        ),
        (
            "array_in_struct", 3, 0, 30799,
            """
            [System.Runtime.CompilerServices.InlineArray(4)] struct A4 { int e; }
            struct H { public A4 V; }
            [CudaDevice] static int Mod(H h) { h.V[0] = 99; return h.V[0]; }
            [CudaDevice] static long Run(int a, int b) { var h = new H(); h.V[0] = a; var g = h; g.V[0] = 7; int m = Mod(h); return h.V[0] * 10000 + g.V[0] * 100 + m; }
            """
        ),
        (
            "placement_new", 6, 7, 67,
            """
            struct P { public int X; public int Y; public P(int x, int y) { X = x; Y = y; } }
            [CudaDevice] static long Run(int a, int b) { System.Span<P> s = stackalloc P[2]; s[1] = new P(a, b); return s[0].X * 1000 + s[1].X * 10 + s[1].Y; }
            """
        ),
        (
            "designated_init", 3, 0, 103,
            """
            struct P { public int X; public int Y; public int Z; }
            [CudaDevice] static long Run(int a, int b) { var p = new P { Z = a, X = 1 }; return p.X * 100 + p.Y * 10 + p.Z; }
            """
        ),
        (
            "initializer_list", 1, 2, 123,
            """
            [CudaDevice] static long Run(int a, int b) { System.ReadOnlySpan<int> v = [a, b, 3]; int s = 0; foreach (var x in v) s = s * 10 + x; return s; }
            """
        ),
        (
            "structured_binding", 17, 5, 302,
            """
            [CudaDevice] static (int Q, int R) Div(int a, int b) => (a / b, a % b);
            [CudaDevice] static long Run(int a, int b) { var (q, r) = Div(a, b); return q * 100 + r; }
            """
        ),
        (
            "ctor_delegation", 3, 0, 36,
            """
            struct P
            {
                public int X;
                public int Y;
                public P(int x) : this(x, x * 2) { }
                public P(int x, int y) { X = x; Y = y; }
                public static explicit operator int(P p) => p.X * 10 + p.Y;
            }
            [CudaDevice] static long Run(int a, int b) => (int)new P(a);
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
    public void ExplicitSizeUnionFallsBackToByteStorage()
    {
        var source = CudaLanguageTestHarness.WrapModule("""
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Explicit, Size = 16)]
            struct BigUnion
            {
                [System.Runtime.InteropServices.FieldOffset(0)] public float F;
                [System.Runtime.InteropServices.FieldOffset(0)] public uint I;
            }
            [CudaDevice]
            static long Run()
            {
                var u = new BigUnion();
                u.F = 1f;
                return System.Runtime.CompilerServices.Unsafe.SizeOf<BigUnion>() + u.I;
            }
            """);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("unsigned char csharp2cuda_storage[16];", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("union alignas(4) BigUnion", result.Source, StringComparison.Ordinal);
    }
}
