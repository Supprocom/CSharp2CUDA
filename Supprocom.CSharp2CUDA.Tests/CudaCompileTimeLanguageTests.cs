using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" rows from the C++ language feature table (compile-time parameters).
// Not-proven rows (type_parameter, variable_template) are excluded and reported for Phase 2.
public sealed class CudaCompileTimeLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "variadic",
        "fold_expression",
        "constexpr"
    ];

    public static TheoryData<string, int, int, long, string> Cases() => new()
    {
        {
            "variadic", 2, 3, 232,
            """
            [CudaDevice] static int Sum(params System.ReadOnlySpan<int> v) { int s = 0; foreach (var x in v) s = s * 10 + x; return s; }
            [CudaDevice] static long Run(int a, int b) => Sum(a, b, a);
            """
        },
        {
            "fold_expression", 2, 3, 232,
            """
            [CudaDevice] static int Digits(params System.ReadOnlySpan<int> v) { int s = 0; foreach (var x in v) s = s * 10 + x; return s; }
            [CudaDevice] static long Run(int a, int b) => Digits(a, b, a);
            """
        },
        {
            "constexpr", 5, 0, 67,
            """
            const int K = 6 * 7;
            [CudaDevice] static int Sq(int x) => x * x;
            [CudaDevice] static long Run(int a, int b) => K + Sq(a);
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);
}
