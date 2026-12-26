using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Proven "test" row from the C++ language feature table (library calls listed on the language page).
public sealed class CudaCLibraryLanguageTests
{
    internal static readonly string[] CaseNames =
    [
        "memcpy_memset"
    ];

    public static TheoryData<string, int, int, long, string> Cases() => new()
    {
        {
            "memcpy_memset", 0, 0, 119,
            """
            [CudaDevice] static long Run(int a, int b) { System.Span<int> c = stackalloc int[3] { 1, 2, 3 }; System.Span<int> d = stackalloc int[3]; c.CopyTo(d); d.Slice(2).Fill(-1); return d[0] * 100 + d[1] * 10 + d[2]; }
            """
        }
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected, string body) =>
        CudaLanguageTestHarness.AssertProven(name, a, b, expected, body);
}
