using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaParenthesizedBodyTests.txt.
public sealed class CudaParenthesizedBodyTests
{
    private const string Call = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            private static int Twice(int value) => value * 2;

            [CudaDevice]
            private static int Run(int value) => (Twice(value));
        }
        """;

    [Fact]
    public void ACallInAParenthesizedExpressionBodyIsTranslated() =>
        CudaTranslationPairs.AssertPair(nameof(CudaParenthesizedBodyTests), "Call", Call, CudaTestCompiler.Transpile(Call));

    [Fact]
    public void RecursionInAParenthesizedExpressionBodyIsRefused() =>
        CudaTestCompiler.AssertRefused(
            CudaTestCompiler.Transpile("""
                using Supprocom.CSharp2CUDA;

                [TranspileToCUDA]
                internal static class Module
                {
                    [CudaDevice]
                    private static int Run(int value) => (value > 0 ? Run(value - 1) : 0);
                }
                """),
            CudaDiagnostics.RecursiveCall.Id);

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(nameof(CudaParenthesizedBodyTests), ["Call"]);
}
