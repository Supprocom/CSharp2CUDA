using System.Globalization;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodExactSumAndArrayTests
{
    [Fact]
    public void Cs2Cuda062DescriptorMatchesExactMetadataAndMessage()
    {
        var descriptor = CudaDiagnostics.ExactOrderSumLoop;
        Assert.Equal("CS2CUDA062", descriptor.Id);
        Assert.Equal("Exact-order sum loop", descriptor.Title.ToString(CultureInfo.InvariantCulture));
        Assert.Equal(DiagnosticSeverity.Info, descriptor.DefaultSeverity);
        Assert.True(descriptor.IsEnabledByDefault);
        var messageFormat = descriptor.MessageFormat.ToString(CultureInfo.InvariantCulture);
        Assert.Contains("The loop over '{0}' adds '{1}' in C#'s order", messageFormat, StringComparison.Ordinal);
        Assert.Contains("Cuda.AnyOrder()", messageFormat, StringComparison.Ordinal);
        Assert.DoesNotContain("CudaLoop", messageFormat, StringComparison.Ordinal);
        Assert.DoesNotContain("AsWritten", messageFormat, StringComparison.Ordinal);
    }

    [Fact]
    public void DoubleExactSumEmitsExactRulesAndCs2Cuda062WithoutSpinLocks()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DoubleSumSample
            {
                [TranspileToCUDA]
                public static double Sum(double[] values)
                {
                    double sum = 0.0;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        var info = AssertSingleDiagnostic(result, "CS2CUDA062");
        Assert.Equal(DiagnosticSeverity.Info, info.Severity);
        Assert.Contains("The loop over 'i' adds 'sum' in C#'s order", info.GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("struct csharp2cuda_f64_rule", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_rule_create(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_rule_then(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_rule_apply(", result.Source, StringComparison.Ordinal);
        Assert.Contains("1024LL", result.Source, StringComparison.Ordinal);
        Assert.Contains("*c2c_mem_used = c2c_saved", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatExactSumEmitsFloatRulesAndCs2Cuda062()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class FloatSumSample
            {
                [TranspileToCUDA]
                public static float Sum(float[] values)
                {
                    float sum = 0.0f;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal) && d.Severity == DiagnosticSeverity.Info);
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("struct csharp2cuda_f32_rule", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_rule_create(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_rule_then(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_rule_apply(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PragmaDisableSuppressesCs2Cuda062AndKeepsExactRules()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class PragmaDisableSumSample
            {
                [TranspileToCUDA]
                public static double Sum(double[] values)
                {
                    double sum = 0.0;
            #pragma warning disable CS2CUDA062
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
            #pragma warning restore CS2CUDA062
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("csharp2cuda_f64_rule_create(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_rule_apply(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnyOrderSuppressesCs2Cuda062AndUsesFixedSizeChunks()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class FreeOrderSumSample
            {
                [TranspileToCUDA]
                public static double Sum(double[] values)
                {
                    double sum = 0.0;
                    Cuda.AnyOrder();
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("1024LL", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_f64_rule_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UncheckedIntAndLongSumsAndCountEmitPiecePartialsAndBroadcast()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class IntReductions
            {
                [TranspileToCUDA]
                public static int SumInt(int[] values)
                {
                    int total = 0;
                    for (int i = 0; i < values.Length; i++)
                        total += values[i];
                    return total;
                }

                [TranspileToCUDA]
                public static long SumLong(long[] values)
                {
                    long total = 0;
                    for (int i = 0; i < values.Length; i++)
                        total += values[i];
                    return total;
                }

                [TranspileToCUDA]
                public static int CountPositive(int[] values)
                {
                    int count = 0;
                    for (int i = 0; i < values.Length; i++)
                    {
                        if (values[i] > 0)
                            count++;
                    }
                    return count;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("csharp2cuda_i32_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("if ((values[i] > 0)) c2c_local_", result.Source, StringComparison.Ordinal);
        Assert.Contains("= c2c_res_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedIntAndLongSumsEmitWideSummariesAndOverflowStep()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedSums
            {
                [TranspileToCUDA]
                public static int SumIntExpr(int[] values)
                {
                    int total = 0;
                    for (int i = 0; i < values.Length; i++)
                        total = checked(total + values[i]);
                    return total;
                }

                [TranspileToCUDA]
                public static long SumLongBlock(long[] values)
                {
                    long total = 0;
                    checked
                    {
                        for (int i = 0; i < values.Length; i++)
                            total += values[i];
                    }
                    return total;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("struct csharp2cuda_i32_piece_summary", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_i64_piece_summary", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_i128", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i128_outside_i64(", result.Source, StringComparison.Ordinal);
        Assert.Contains("OverflowException", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedSumInsideForceSingleThreadMethodStillChecksOverflow()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedSingleThreadSample
            {
                [TranspileToCUDA]
                public static int SumWithEarlyExit(int[] values)
                {
                    int total = 0;
                    for (int i = 0; i < values.Length; i++)
                        total = checked(total + values[i]);
                    for (int i = 0; i < values.Length; i++)
                    {
                        if (values[i] == -999)
                            return -1;
                    }
                    return total;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("OverflowException", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, ", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedExpressionOutsideValidLoopStillRefusesCs2Cuda012()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class InvalidCheckedLoop
            {
                [TranspileToCUDA]
                public static int Bad(int[] values)
                {
                    int total = 0;
                    for (int i = 0; i < values.Length; i++)
                    {
                        total = checked(total + values[i]);
                        values[i] = 1;
                    }
                    return total;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA012");
    }

    [Fact]
    public void MinMaxBranchAndMathHelpersPreserveIeeeRules()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class MinMaxSamples
            {
                [TranspileToCUDA]
                public static double BranchMax(double[] values, double start)
                {
                    double best = start;
                    for (int i = 0; i < values.Length; i++)
                    {
                        if (values[i] > best)
                            best = values[i];
                    }
                    return best;
                }

                [TranspileToCUDA]
                public static double MathMin(double[] values, double start)
                {
                    double best = start;
                    for (int i = 0; i < values.Length; i++)
                        best = Math.Min(best, values[i]);
                    return best;
                }

                [TranspileToCUDA]
                public static float MathFMax(float[] values, float start)
                {
                    float best = start;
                    for (int i = 0; i < values.Length; i++)
                        best = MathF.Max(best, values[i]);
                    return best;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("!isnan(values[i])", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_min(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_max(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__double_as_longlong(a) < 0ll", result.Source, StringComparison.Ordinal);
        Assert.Contains("__float_as_int(a) >= 0", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AverageUsesExactSumThenSingleDivision()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class AverageSample
            {
                [TranspileToCUDA]
                public static double Average(double[] values)
                {
                    double sum = 0.0;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum / values.Length;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("csharp2cuda_f64_rule_apply(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__ddiv_rn(sum, values_length)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DotProductExactAndFreeOrderEmitParallelProducts()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DotProductSamples
            {
                [TranspileToCUDA]
                public static double Exact(double[] a, double[] b, int n)
                {
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                        sum += a[i] * b[i];
                    return sum;
                }

                [TranspileToCUDA]
                public static double FreeOrder(double[] a, double[] b, int n)
                {
                    double sum = 0.0;
                    Cuda.AnyOrder();
                    for (int i = 0; i < n; i++)
                        sum += a[i] * b[i];
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("c2c_products_", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(a[i], b[i])", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_rule_apply(", result.Source, StringComparison.Ordinal);
        AssertSingleDiagnostic(result, "CS2CUDA062");
    }

    [Fact]
    public void PrefixSumsCoverDoubleUncheckedAndCheckedIntegers()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class PrefixSumSamples
            {
                [TranspileToCUDA]
                public static void DoublePrefix(double[] input, double[] output)
                {
                    double sum = 0.0;
                    for (int i = 0; i < input.Length; i++)
                    {
                        sum += input[i];
                        output[i] = sum;
                    }
                }

                [TranspileToCUDA]
                public static void IntPrefixUnchecked(int[] input, int[] output)
                {
                    int sum = 0;
                    for (int i = 0; i < input.Length; i++)
                    {
                        sum += input[i];
                        output[i] = sum;
                    }
                }

                [TranspileToCUDA]
                public static void LongPrefixChecked(long[] input, long[] output)
                {
                    long sum = 0;
                    checked
                    {
                        for (int i = 0; i < input.Length; i++)
                        {
                            sum += input[i];
                            output[i] = sum;
                        }
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("csharp2cuda_f64_rule_apply(", result.Source, StringComparison.Ordinal);
        Assert.Contains("c2c_applied_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_i64_piece_summary", result.Source, StringComparison.Ordinal);
        Assert.Contains("OverflowException", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatingPointProductStaysSequentialWithoutCs2Cuda062()
    {
        const string seqSource = """
            using Supprocom.CSharp2CUDA;
            public static class ProductSample
            {
                [TranspileToCUDA]
                public static double Product(double[] values)
                {
                    double prod = 1.0;
                    for (int i = 0; i < values.Length; i++)
                        prod *= values[i];
                    return prod;
                }
            }
            """;

        var seqResult = CudaTestCompiler.Transpile(seqSource);
        Assert.True(seqResult.Succeeded, Format(seqResult));
        Assert.DoesNotContain(seqResult.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal));
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", seqResult.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(prod, values[i])", seqResult.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_f64_rule_", seqResult.Source, StringComparison.Ordinal);

        const string anySource = """
            using Supprocom.CSharp2CUDA;
            public static class ProductAnySample
            {
                [TranspileToCUDA]
                public static double Product(double[] values)
                {
                    double prod = 1.0;
                    Cuda.AnyOrder();
                    for (int i = 0; i < values.Length; i++)
                        prod *= values[i];
                    return prod;
                }
            }
            """;

        var anyResult = CudaTestCompiler.Transpile(anySource);
        CudaTestCompiler.AssertRefused(anyResult, "CS2CUDA054");
    }

    [Fact]
    public void LoopFissionAndConditionalWriteRewritesEmitExpectedCuda()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class RewriteSamples
            {
                [TranspileToCUDA]
                public static double FissionAndClamp(double[] dst, double[] src, double cap)
                {
                    double sum = 0.0;
                    for (int i = 0; i < src.Length; i++)
                    {
                        dst[i] = src[i] * 2.0;
                        sum += dst[i];
                    }
                    for (int i = 0; i < dst.Length; i++)
                        dst[i] = dst[i] > cap ? cap : dst[i];
                    return sum;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("for (long long c2c_step_", result.Source, StringComparison.Ordinal);
        Assert.Contains("if ((dst[local_i] > cap)) dst[local_i] = cap;", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread() == 0 && (error == nullptr || error->code == 0)", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (error != nullptr && error->code != 0) return;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PrefixSumWithShiftedSelfReadDoesNotUseParallelPrefixPattern()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ShiftedPrefixSample
            {
                [TranspileToCUDA]
                public static void ShiftPrefix(double[] a)
                {
                    double sum = 0.0;
                    for (int i = 0; i < a.Length - 1; i++)
                    {
                        sum += a[i + 1];
                        a[i] = sum;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("csharp2cuda_f64_rule_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_applied_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InstanceFieldReceiversPreventUnsafeRewriteAndMinMax()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public struct Pair { public int[] Arr; public double V; }
            public static class ReceiverSamples
            {
                [TranspileToCUDA]
                public static void RewriteCheck(Pair s1, Pair s2, int n, bool cond)
                {
                    for (int i = 0; i < n; i++)
                        s1.Arr[i] = cond ? 7 : s2.Arr[i];
                }

                [TranspileToCUDA]
                public static double MinMaxCheck(Pair[] a, Pair[] b, int n)
                {
                    double best = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        if (a[i].V > best)
                            best = b[i].V;
                    }
                    return best;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("s2.Arr[i]", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_local_best", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CooperativeHelperCalledUnderDivergenceIsForcedSingleThread()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DivergentHelperSample
            {
                private static double Helper(double[] a)
                {
                    double sum = 0.0;
                    for (int i = 0; i < a.Length; i++)
                        sum += a[i];
                    return sum;
                }

                [TranspileToCUDA]
                public static double Run(double[] a, int[] b)
                {
                    double total = 0.0;
                    for (int j = 0; j < b.Length; j++)
                    {
                        if (b[j] > 0)
                            total += Helper(a);
                    }
                    return total;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedBlockWithOverflowingRhsOrLessOrEqualBoundRefusesCs2Cuda012()
    {
        const string mulSource = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedMulSample
            {
                [TranspileToCUDA]
                public static int BadMul(int[] a)
                {
                    int total = 0;
                    checked
                    {
                        for (int i = 0; i < a.Length; i++)
                            total += a[i] * a[i];
                    }
                    return total;
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(mulSource), "CS2CUDA012");

        const string leqSource = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedLeqSample
            {
                [TranspileToCUDA]
                public static int BadLeq(int[] a, int last)
                {
                    int total = 0;
                    checked
                    {
                        for (int i = 0; i <= last; i++)
                            total += a[i];
                    }
                    return total;
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(leqSource), "CS2CUDA012");
    }

    [Fact]
    public void CheckedLoopConditionMultiplicationRefusesCs2Cuda012()
    {
        const string condMulSource = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedCondMulSample
            {
                [TranspileToCUDA]
                public static int BadCondMul(int[] a, int n)
                {
                    int total = 0;
                    checked
                    {
                        for (int i = 0; i < n * 2; i++)
                            total += a[i];
                    }
                    return total;
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(condMulSource), "CS2CUDA012");
    }

    [Fact]
    public void PrefixSumWithReassignedLocalArrayAliasDoesNotUseParallelPrefixPattern()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ReassignedAliasPrefixSample
            {
                [TranspileToCUDA]
                public static void ShiftAliasPrefix(int[] a)
                {
                    int[] b = new int[a.Length];
                    b = a;
                    int sum = 0;
                    for (int i = 0; i < a.Length - 1; i++)
                    {
                        sum += b[i + 1];
                        a[i] = sum;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("c2c_totals_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_starts_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NonVoidHelperWithExactSumPropagatesCooperativeFlagsAndReturnsDefaultOnOom()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class HelperSumSample
            {
                private static double SumHelper(double[] values)
                {
                    double sum = 0.0;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }

                [TranspileToCUDA]
                public static double Run(double[] values) => SumHelper(values);
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        AssertCooperativeNoSpinLock(result.Source);
        Assert.Contains("memory, memory_length, c2c_mem_used, error", result.Source, StringComparison.Ordinal);
        Assert.Contains("return {};", result.Source, StringComparison.Ordinal);
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA062", StringComparison.Ordinal));
    }

    private static void AssertCooperativeNoSpinLock(string source)
    {
        Assert.Contains("//   execution: runs on all threads; needs a cooperative launch", source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_wait();", source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_scratch_ptr(", source, StringComparison.Ordinal);
        Assert.DoesNotContain("while (atomicCAS", source, StringComparison.Ordinal);
    }

    private static Diagnostic AssertSingleDiagnostic(CudaTranspilationResult result, string id)
    {
        var matches = result.Diagnostics.Where(d => string.Equals(d.Id, id, StringComparison.Ordinal)).ToArray();
        Assert.True(matches.Length == 1, $"Expected exactly one {id}, got {matches.Length}: {Format(result)}");
        return matches[0];
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
