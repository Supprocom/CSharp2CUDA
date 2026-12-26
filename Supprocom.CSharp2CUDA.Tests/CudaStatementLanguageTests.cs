using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" rows from the C++ language feature table (statements, macros and pointer operations).
public sealed class CudaStatementLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "comma",
        "macros",
        "macro_expression",
        "range_for",
        "span_slice"
    ];

    public static TheoryData<string, int, int, long, string> Cases() => new()
    {
        {
            "comma", 3, 0, 25,
            """
            [CudaDevice] static long Run(int a, int b) { int s = 0; for (int i = 0, j = 10; i < a; i++, j--) s += i * j; return s; }
            """
        },
        {
            "macros", 3, 4, 907,
            """
            const int N = 3;
            [CudaDevice] static int Sqr(int x) => x * x;
            [CudaDevice] static long Run(int a, int b) { int i = a; int r = Sqr(i++); return r * 100 + i + N; }
            """
        },
        {
            "macro_expression", 3, 0, 16,
            """
            [CudaDevice] static int Sqr(int x) => x * x;
            [CudaDevice] static long Run(int a, int b) { int k = a; return Sqr(k + 1); }
            """
        },
        {
            "range_for", 0, 0, 51015,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[3] { 1, 2, 3 }; foreach (ref int x in s) x *= 5; int t = 0; foreach (var x in s) t = t * 100 + x; return t; }
            """
        },
        {
            "span_slice", 1, 0, 4003,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[4] { 10, 20, 30, 40 }; var t = s.Slice(a); return t[2] * 100 + t.Length; }
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);
}
