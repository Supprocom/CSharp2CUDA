using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaLogTests.txt holds the C# of the log module and the CUDA it must produce.
public sealed class CudaLogTests
{
    private const string Pairs = nameof(CudaLogTests);
    private const string PairName = "log_and_weekly_formula";

    [Fact]
    public void TranspileEmitsDirectLogForExactCudaSymbol()
    {
        var result = CudaTestCompiler.Transpile(GeneratedProbeSource);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("log(((double)(value)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("log(((double)(1.01)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("log(((double)(0.99)))", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("CudaCalls", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileInfersSourceLookalikeWithoutMappingItToCudaLog()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ double cs2cuda_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("return log(value);", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(InvalidLogSources))]
    public void TranspileRejectsInvalidLogUse(string source, string diagnosticId)
    {
        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal));
    }

    [Fact]
    public void TranslatesLogAndTheWeeklyFormulaToTheExpectedCuda() =>
        CudaTranslationPairs.AssertPair(
            Pairs,
            PairName,
            GeneratedProbeSource,
            CudaTestCompiler.Transpile(GeneratedProbeSource));

    [Fact]
    public void EveryTranslationPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, [PairName]);

    public static TheoryData<string, string> InvalidLogSources => new()
    {
        {
            """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static class InvalidModule
            {
                [CudaDevice]
                private static double Run()
                {
                    return log("1.01");
                }
            }
            """,
            "CS1503"
        },
        {
            """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static class InvalidModule
            {
                [CudaConstant]
                private static readonly int[] Values = [(int)log(1.01)];

                [CudaDevice]
                private static int Run()
                {
                    return Values[0];
                }
            }
            """,
            "CS2CUDA016"
        },
    };

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string GeneratedProbeSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        internal static unsafe class LogModule
        {
            [CudaGlobal(Name = "transpiled_log")]
            private static void LogValue(double value, double* output)
            {
                output[0] = log(value);
            }

            [CudaGlobal(Name = "transpiled_week_profit")]
            private static void WeekProfit(int wins, int losses, double* output)
            {
                output[0] = exp(
                    ((double)wins) * log(1.01) +
                    ((double)losses) * log(0.99)) * 10000.0 - 10000.0;
            }
        }
        """;
}
