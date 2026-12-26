using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven and implemented Phase 2 rows from the C++ language feature table (integer and floating-point rules).
// sizeof_long is still excluded because CudaCalls.@sizeof<CLong>() is not in dev yet (waiting on Functions Patch 1).
public sealed class CudaArithmeticLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "promotion",
        "signed_unsigned_cpp",
        "shift_count",
        "signed_overflow",
        "narrowing",
        "float_literals",
        "compound_order_cpp",
        "compound_order",
        "char_types",
        "plain_char",
        "long_width_cpp",
        "three_way",
        "narrow_compare_dotnet",
        "enum_auto"
    ];

    private static readonly (string Name, int A, int B, long Expected, string Body)[] AllCases =
    [
        (
            "promotion", 65535, 65535, -131071,
            """
            [CudaDevice] static long Run(int a, int b) { ushort x = (ushort)a, y = (ushort)b; return x * y; }
            """
        ),
        (
            "signed_unsigned_cpp", -1, 1, 0,
            """
            [CudaDevice] static long Run(int a, int b) { uint u = (uint)b; return (uint)a < u ? 1 : 0; }
            """
        ),
        (
            "shift_count", 1, 32, 1001,
            """
            [CudaDevice] static long Run(int a, int b) { long w = a; return (a << b) * 1000L + (w << (b + 32)); }
            """
        ),
        (
            "signed_overflow", 2147483647, 1, -2147483648,
            """
            [CudaDevice] static long Run(int a, int b) { int s = unchecked(a + b); return s < a ? s : 1; }
            """
        ),
        (
            "narrowing", 300, 0, 38,
            """
            [CudaDevice] static long Run(int a, int b) { byte c = (byte)a; c += 250; return c; }
            """
        ),
        (
            "float_literals", 1, 0, 1677721601,
            """
            [CudaDevice] static long Run(int a, int b) { float f = 0.1f * a; return (f == 0.1 ? 10 : 0) + (f == 0.1f ? 1 : 0) + (long)(16777217.0f) * 100; }
            """
        ),
        (
            "compound_order_cpp", 0, 0, 11,
            """
            [CudaDevice] static int Bump(ref int x) { x += 10; return 1; }
            [CudaDevice] static long Run(int a, int b) { int v = a; int r = Bump(ref v); v += r; return v; }
            """
        ),
        (
            "compound_order", 0, 0, 1,
            """
            [CudaDevice] static int Bump(ref int x) { x += 10; return 1; }
            [CudaDevice] static long Run(int a, int b) { int v = a; v += Bump(ref v); return v; }
            """
        ),
        (
            "char_types", 200, 0, -55799800,
            """
            [CudaDevice] static long Run(int a, int b) { sbyte s = unchecked((sbyte)a); byte u = (byte)a; char c = (char)a; return s * 1000000L + u * 1000 + c; }
            """
        ),
        (
            "plain_char", 200, 0, -56,
            """
            [CudaDevice] static long Run(int a, int b) => unchecked((sbyte)a);
            """
        ),
        (
            "long_width_cpp", 0, 0, 1099511627777,
            """
            [CudaDevice] static long Run(int a, int b) { long l = 1; l <<= 40; int n = 65537; char c = unchecked((char)n); return l + c; }
            """
        ),
        (
            "three_way", 1, 2, -9,
            """
            [CudaDevice] static long Run(int a, int b) => a.CompareTo(b) * 10 + b.CompareTo(a);
            """
        ),
        (
            "narrow_compare_dotnet", 1, 5, -4,
            """
            [CudaDevice] static long Run(int a, int b) => ((short)a).CompareTo((short)b);
            """
        ),
        (
            "enum_auto", 2, 0, 255,
            """
            enum Color : byte { Red, Green, Blue = 255 }
            [CudaDevice] static long Run(int a, int b) { var c = (Color)a; c += 254; return (long)c * 1000 + (long)Color.Blue; }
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
