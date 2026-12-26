using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaLogTests.txt holds the C# of the log module and the CUDA it must produce.
public sealed class CudaLogTests
{
    private const string Pairs = nameof(CudaLogTests);
    private const string PairName = "log_and_weekly_formula";

    [Fact]
    public void CudaLogHasOneExactPublicContract()
    {
        var methods = typeof(Cuda).GetMethods()
            .Where(method => string.Equals(method.Name, nameof(Cuda.Log), StringComparison.Ordinal))
            .ToArray();

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var method = Assert.Single(methods);
#pragma warning restore HLQ005
        Assert.True(method.IsStatic);
        Assert.Equal(typeof(double), method.ReturnType);
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        Assert.Equal(typeof(double), Assert.Single(method.GetParameters()).ParameterType);
#pragma warning restore HLQ005
    }

    [Theory]
    [MemberData(nameof(RequiredLogInputs))]
    public void ManagedLogMatchesMathLog(double value)
    {
        AssertPortableResult(Math.Log(value), Cuda.Log(value));
    }

    [Fact]
    public void TranspileEmitsDirectLogForExactCudaSymbol()
    {
        var result = CudaTestCompiler.Transpile(GeneratedProbeSource);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("log(value)", result.Source, StringComparison.Ordinal);
        Assert.Contains("log(1.01)", result.Source, StringComparison.Ordinal);
        Assert.Contains("log(0.99)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Cuda.Log", result.Source, StringComparison.Ordinal);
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

    public static TheoryData<double> RequiredLogInputs => new()
    {
        1.01,
        0.99,
        0.5,
        1.0,
        2.0,
        -1.0,
        double.Epsilon,
        0.0,
        BitConverter.UInt64BitsToDouble(0x8000000000000000UL),
        double.PositiveInfinity,
        double.NegativeInfinity,
        BitConverter.UInt64BitsToDouble(0x7ff8000000001234UL)
    };

    public static TheoryData<string, string> InvalidLogSources => new()
    {
        {
            """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class InvalidModule
            {
                [CudaDevice]
                private static double Run()
                {
                    return Cuda.Log("1.01");
                }
            }
            """,
            "CS1503"
        },
        {
            """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class InvalidModule
            {
                [CudaConstant]
                private static readonly int[] Values = [(int)Cuda.Log(1.01)];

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

    private static void AssertPortableResult(double expected, double actual)
    {
        if (double.IsNaN(expected))
        {
            Assert.True(double.IsNaN(actual));
            return;
        }

        Assert.Equal(double.IsFinite(expected), double.IsFinite(actual));
        Assert.Equal(double.IsPositiveInfinity(expected), double.IsPositiveInfinity(actual));
        Assert.Equal(double.IsNegativeInfinity(expected), double.IsNegativeInfinity(actual));
        Assert.Equal(
            BitConverter.DoubleToUInt64Bits(expected),
            BitConverter.DoubleToUInt64Bits(actual));
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string GeneratedProbeSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class LogModule
        {
            [CudaGlobal(Name = "transpiled_log")]
            private static void LogValue(double value, double* output)
            {
                output[0] = Cuda.Log(value);
            }

            [CudaGlobal(Name = "transpiled_week_profit")]
            private static void WeekProfit(int wins, int losses, double* output)
            {
                output[0] = Cuda.Exp(
                    ((double)wins) * Cuda.Log(1.01) +
                    ((double)losses) * Cuda.Log(0.99)) * 10000.0 - 10000.0;
            }
        }
        """;
}
