using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" rows from the C++ language feature table (function pointers and lambdas).
public sealed class CudaCallableLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "lambda",
        "local_function"
    ];

    public static TheoryData<string, int, int, long, string> Cases() => new()
    {
        {
            "lambda", 4, 5, 20,
            """
            [CudaDevice] static long Run(int a, int b) { int c = b; int F(int x) => x * c; b = 100; return F(a); }
            """
        },
        {
            "local_function", 4, 5, 400,
            """
            [CudaDevice] static long Run(int a, int b) { int F(int x) => x * b; b = 100; return F(a); }
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);
}
