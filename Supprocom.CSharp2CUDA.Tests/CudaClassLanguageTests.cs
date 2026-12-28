using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" rows from the C++ language feature table (classes, references and variables).
public sealed class CudaClassLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "operator_overload",
        "references",
        "ref_return",
        "move_copy",
        "constant_table",
        "default_args",
        "name_hiding"
    ];

    private static readonly (string Name, int A, int B, long Expected, string Body)[] AllCases =
    [
        (
            "operator_overload", 3, 4, 71,
            """
            struct V
            {
                public int X;
                public V(int x) { X = x; }
                public static V operator +(V a, V b) => new V(a.X + b.X);
                public static bool operator <(V a, V b) => a.X < b.X;
                public static bool operator >(V a, V b) => a.X > b.X;
                public int this[int i] => X * i;
            }
            [CudaDevice] static long Run(int a, int b) { var v = new V(a) + new V(b); return v[10] + (new V(a) < new V(b) ? 1 : 0); }
            """
        ),
        (
            "references", 1, 2, 1201,
            """
            [CudaDevice] static void Swap(ref int x, ref int y) { int t = x; x = y; y = t; }
            [CudaDevice] static long Run(int a, int b) { Swap(ref a, ref b); ref int r = ref a; r += 10; return a * 100 + b; }
            """
        ),
        (
            "ref_return", 1, 2, 109,
            """
            struct P { public int X; public int Y; }
            [CudaDevice] static ref int Pick(ref P p, bool f) { if (f) return ref p.X; return ref p.Y; }
            [CudaDevice] static long Run(int a, int b) { var p = new P { X = a, Y = b }; Pick(ref p, false) = 9; return p.X * 100 + p.Y; }
            """
        ),
        (
            "move_copy", 1, 2, 10251,
            """
            struct P { public int X; }
            [CudaDevice] static int Take(P p) { p.X += 50; return p.X; }
            [CudaDevice] static long Run(int a, int b) { var p = new P { X = a }; var q = p; q.X = b; int t = Take(p); return p.X * 10000 + q.X * 100 + t; }
            """
        ),
        (
            "constant_table", 2, 0, 30,
            """
            [CudaConstant] static readonly int[] T = [10, 20, 30, 40];
            [CudaDevice] static long Run(int a, int b) => T[a];
            """
        ),
        (
            "default_args", 3, 0, 83123,
            """
            [CudaDevice] static int F(int x, int y = 40, int z = 2) => x + y * z;
            [CudaDevice] static long Run(int a, int b) => F(a) * 1000 + F(a, z: 3);
            """
        ),
        (
            "name_hiding", 1, 0, 20011001,
            """
            struct B { public int F(int x) => 1000 + x; }
            struct D { public B Inner; public int F(long x) => 2000 + (int)x; }
            [CudaDevice] static long Run(int a, int b) { var d = new D(); return d.F(a) * 10000 + d.Inner.F(a); }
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
}
