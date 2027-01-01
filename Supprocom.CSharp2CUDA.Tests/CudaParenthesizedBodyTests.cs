using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaParenthesizedBodyTests.txt.
public sealed class CudaParenthesizedBodyTests
{
    private const string Pairs = nameof(CudaParenthesizedBodyTests);

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void ACallInAParenthesizedExpressionBodyIsTranslated(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    [Fact]
    public void RecursionInAParenthesizedExpressionBodyIsRefused() =>
        AssertRefused(
            Transpile("""
                using Supprocom.CSharp2CUDA;

                [TranspileToCUDA]
                internal static class Module
                {
                    [CudaDevice]
                    private static int Run(int value) => (value > 0 ? Run(value - 1) : 0);
                }
                """),
            CudaDiagnostics.RecursiveCall.Id);
}
