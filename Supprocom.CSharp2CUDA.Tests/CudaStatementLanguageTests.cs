using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven and implemented Phase 2 rows from the C++ language feature table (statements, macros and pointer operations).
public sealed class CudaStatementLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "goto",
        "switch_fallthrough",
        "comma",
        "macros",
        "macro_expression",
        "range_for",
        "span_slice",
        "pointer_arithmetic",
        "pointer_compare",
        "pointer_difference"
    ];

    private static readonly (string Name, int A, int B, long Expected, string Body)[] AllCases =
    [
        (
            "goto", 5, 0, 15,
            """
            [CudaDevice] static long Run(int a, int b) { int s = 0; loop: if (a > 0) { s += a--; goto loop; } return s; }
            """
        ),
        (
            "switch_fallthrough", 1, 0, 21,
            """
            [CudaDevice] static long Run(int a, int b) { int s = 0; switch (a) { case 1: s += 1; goto case 2; case 2: s += 20; break; default: s = -1; break; } return s; }
            """
        ),
        (
            "comma", 3, 0, 25,
            """
            [CudaDevice] static long Run(int a, int b) { int s = 0; for (int i = 0, j = 10; i < a; i++, j--) s += i * j; return s; }
            """
        ),
        (
            "macros", 3, 4, 907,
            """
            const int N = 3;
            [CudaDevice] static int Sqr(int x) => x * x;
            [CudaDevice] static long Run(int a, int b) { int i = a; int r = Sqr(i++); return r * 100 + i + N; }
            """
        ),
        (
            "macro_expression", 3, 0, 16,
            """
            [CudaDevice] static int Sqr(int x) => x * x;
            [CudaDevice] static long Run(int a, int b) { int k = a; return Sqr(k + 1); }
            """
        ),
        (
            "range_for", 0, 0, 51015,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[3] { 1, 2, 3 }; foreach (ref int x in s) x *= 5; int t = 0; foreach (var x in s) t = t * 100 + x; return t; }
            """
        ),
        (
            "span_slice", 1, 0, 4003,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[4] { 10, 20, 30, 40 }; var t = s.Slice(a); return t[2] * 100 + t.Length; }
            """
        ),
        (
            "pointer_arithmetic", 1, 0, 4003,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[4] { 10, 20, 30, 40 }; var t = s.Slice(a); ref int r = ref System.Runtime.CompilerServices.Unsafe.Add(ref t[0], 2); return r * 100 + t.Length; }
            """
        ),
        (
            "pointer_compare", 1, 1, 11,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[4]; return (System.Runtime.CompilerServices.Unsafe.AreSame(ref s[a], ref s[b]) ? 10 : 0) + (System.Runtime.CompilerServices.Unsafe.IsAddressLessThan(ref s[0], ref s[a]) ? 1 : 0); }
            """
        ),
        (
            "pointer_difference", 0, 0, 2,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> s = stackalloc int[4]; return (long)System.Runtime.CompilerServices.Unsafe.ByteOffset(ref s[1], ref s[3]) / sizeof(int); }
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
