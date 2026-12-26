using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven and implemented Phase 2 rows from the C++ language feature table (compile-time parameters).
public sealed class CudaCompileTimeLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "variadic",
        "fold_expression",
        "constexpr",
        "type_parameter",
        "variable_template",
        "concepts"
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
        },
        {
            "type_parameter", 3, 4, 43,
            """
            [CudaDevice] static T Second<T>(T a, T b) => b;
            [CudaDevice] static long Run(int a, int b) => Second(a, b) * 10 + Second((long)b, a);
            """
        },
        {
            "variable_template", 4, 0, 8,
            """
            interface IV { static abstract int V { get; } }
            struct Four : IV { public static int V => 4; }
            [CudaDevice] static int Read<T>() where T : IV => T.V;
            [CudaDevice] static long Run(int a, int b) { var x = Read<Four>(); return x + a; }
            """
        },
        {
            "concepts", 5, 0, 20,
            """
            [CudaDevice] static T Twice<T>(T x) where T : System.Numerics.IAdditionOperators<T, T, T> => x + x;
            [CudaDevice] static long Run(int a, int b) => Twice(a) + Twice((long)a);
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);
}
