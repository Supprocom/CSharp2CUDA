using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaLogTests.txt holds the C# of the log module and the CUDA it must produce.
public sealed class CudaLogTests
{
    private const string Pairs = nameof(CudaLogTests);

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Fact]
    public void TranspileEmitsDirectLogForExactCudaSymbol()
    {
        var cuda = Translate(CudaTranslationPairs.Source(Pairs, "log_and_weekly_formula"));
        AssertContains(cuda, "log(((double)(value)))", "log(((double)(1.01)))", "log(((double)(0.99)))");
        Assert.DoesNotContain("CudaCalls", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileInfersSourceLookalikeWithoutMappingItToCudaLog()
    {
        var cuda = Translate("""
            using Supprocom.CSharp2CUDA;

            internal static class CudaLookalike
            {
                public static double Log(double value)
                {
                    return value;
                }
            }

            [TranspileToCUDA]
            internal static class KernelModule
            {
                [CudaDevice]
                private static double Run(double value)
                {
                    return CudaLookalike.Log(value);
                }
            }
            """);
        AssertContains(cuda, "__device__ double cs2cuda_");
        Assert.DoesNotContain("return log(value);", cuda, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(InvalidLogSources))]
    public void TranspileRejectsInvalidLogUse(string source, string diagnosticId)
    {
        var result = Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesLogAndTheWeeklyFormulaToTheExpectedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    public static TheoryData<string, string> InvalidLogSources => new()
    {
        {
            InvalidModule("""
                [CudaDevice]
                private static double Run()
                {
                    return log("1.01");
                }
            """),
            "CS1503"
        },
        {
            InvalidModule("""
                [CudaConstant]
                private static readonly int[] Values = [(int)log(1.01)];

                [CudaDevice]
                private static int Run()
                {
                    return Values[0];
                }
            """),
            "CS2CUDA016"
        },
    };

    private static string InvalidModule(string members) => $$"""
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        internal static class InvalidModule
        {
        {{members}}
        }
        """;
}
