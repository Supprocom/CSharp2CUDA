using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodSlice2BTests
{
    [Fact]
    public void VectorScaleEmitsThreadStridedParallelLoop()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class VectorOps
            {
                [TranspileToCUDA]
                public static double[] Scale(double[] values, double factor)
                {
                    var output = new double[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        output[i] = values[i] * factor;
                    return output;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("//   execution: runs on all threads", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("if (csharp2cuda_thread() != 0) return;", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(values[i], factor)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NoiseMapCollapsesNestedLoopsWithCrossClassHelper()
    {
        var result = CudaTranspiler.TranspileSources(
            [
                new CudaSourceText("NoiseMath.cs", """
                    public static class NoiseMath
                    {
                        public static double Sample(int x, int y, double scale) => (x + y) * scale;
                    }
                    """),
                new CudaSourceText("NoiseMap.cs", """
                    using Supprocom.CSharp2CUDA;
                    public static class NoiseMap
                    {
                        [TranspileToCUDA]
                        public static void Generate(double[] pixels, int width, int height, double scale)
                        {
                            for (int y = 0; y < height; y++)
                            {
                                for (int x = 0; x < width; x++)
                                {
                                    pixels[y * width + x] = NoiseMath.Sample(x, y, scale);
                                }
                            }
                        }
                    }
                    """)
            ]);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("NoiseMath_Sample(x, y, scale)", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MatMulCollapsesOuterIJAndKeepsInnerKSumSequential()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class MatMulSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                [CudaLoop("j", CudaLoopOrder.Any)]
                public static void Multiply(double[,] a, double[,] b, double[,] r, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            double sum = 0.0;
                            for (int k = 0; k < n; k++)
                                sum += a[i, k] * b[k, j];
                            r[i, j] = sum;
                        }
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("for (long long c2c_step_", result.Source, StringComparison.Ordinal);
        Assert.Contains("for (int k = 0;", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dadd_rn(sum, __dmul_rn(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StencilSwapEmitsCooperativeWaitAndHeader()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class StencilSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Run(double[] now, double[] next, int n, int steps)
                {
                    for (int t = 0; t < steps; t++)
                    {
                        for (int i = 1; i < n - 1; i++)
                            next[i] = (now[i - 1] + now[i + 1]) / 2.0;
                        (now, next) = (next, now);
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative kernel", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
        Assert.Contains("double* c2c_swap_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ThrowWithInterpolationAndTryCatchFinallyEmitCleanly()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ExceptionSample
            {
                [TranspileToCUDA]
                public static int Check(int[] values, int column)
                {
                    if (values.Length == 0)
                        throw new ArgumentException($"No values in column {column}.");

                    int acc = 0;
                    try
                    {
                        if (column < 0)
                            throw new ArgumentException("Negative column.");
                        acc = values[0];
                    }
                    catch (ArgumentException)
                    {
                        acc = -1;
                    }
                    finally
                    {
                        acc += 10;
                    }
                    return acc;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("No values in column {0}.", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error,", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_catch_", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_finally_", result.Source, StringComparison.Ordinal);
        Assert.Contains("c2c_err_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DataDependentExceptionLoopEmitsTwoRoundDeterministicAgreement()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class TwoRoundSample
            {
                [TranspileToCUDA]
                public static void DivideAll(int[] num, int[] den, int[] output, int n)
                {
                    for (int i = 0; i < n; i++)
                        output[i] = num[i] / den[i];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("cooperative kernel", result.Source, StringComparison.Ordinal);
        Assert.Contains("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
        Assert.Contains("Phase 2: execute writes strictly before earliest failing step", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicMin(&error->min_step_key,", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_record_min_step(error,", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_record_step_error(error,", result.Source, StringComparison.Ordinal);
        Assert.Contains("error->has_min_step != 0 && c2c_step_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("error->lock", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("while (atomicCAS", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (error != nullptr && error->code != 0) return;", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LimitComputableExceptionLoopComputesBoundBeforeParallelLoop()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class LimitSample
            {
                [TranspileToCUDA]
                public static void Copy(int[] src, int[] dst, int n)
                {
                    for (int i = 0; i < n; i++)
                        dst[i] = src[i];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MemoryArenaAndListGrowthEmitConditionalHelpers()
    {
        const string source = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class ArenaSample
            {
                [TranspileToCUDA]
                public static int Collect(int width, int value, List<int> callerItems)
                {
                    var window = new double[width];
                    window[0] = value;
                    var hits = new List<int>();
                    hits.Add(value);
                    hits.Add(hits[0] + 1);
                    int count = hits.Count;
                    hits.Clear();
                    callerItems.Add(value);
                    return count + callerItems.Count + (int)window[0];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("char* memory, long long memory_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<double>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_list<int> hits = {};", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_add(&hits,", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_param_list_add(callerItems, callerItems_length, callerItems_count,", result.Source, StringComparison.Ordinal);
        Assert.Contains("hits.count = 0;", result.Source, StringComparison.Ordinal);
        Assert.Contains("OutOfMemoryException", result.Source, StringComparison.Ordinal);
        Assert.Contains("unsigned long long* c2c_mem_used", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicCAS(memory_used, cur, next)", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (cur > limit)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("long long c2c_mem_used = 0;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ScatterWithAnyRunsParallelAndCarriedDepRefuses054()
    {
        const string scatterSource = """
            using Supprocom.CSharp2CUDA;
            public static class ScatterParallel
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Scatter(double[] target, int[] index, double[] values, int n)
                {
                    for (int i = 0; i < n; i++)
                        target[index[i]] = values[i];
                }
            }
            """;

        var scatter = CudaTestCompiler.Transpile(scatterSource);
        Assert.True(scatter.Succeeded, Format(scatter));
        Assert.Contains("cooperative kernel", scatter.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", scatter.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", scatter.Source, StringComparison.Ordinal);

        const string carriedSource = """
            using Supprocom.CSharp2CUDA;
            public static class CarriedConflict
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static double Decay(double[] values, int n)
                {
                    double state = 0;
                    for (int i = 0; i < n; i++)
                        state = state * 0.9 + values[i];
                    return state;
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(carriedSource), "CS2CUDA054");
    }

    [Fact]
    public void NonExactMathRemainsRefusedWith061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class BadMath
            {
                [TranspileToCUDA]
                public static double Eval(double x) => Math.Exp(x) + Math.Pow(x, 2.0);
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA061");
    }

    [Fact]
    public void TryReturnRunsFinallyBeforeReturning()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class TryReturnSample
            {
                [TranspileToCUDA]
                public static int Compute(int[] values)
                {
                    int x = 1;
                    try
                    {
                        return x;
                    }
                    finally
                    {
                        values[0] = 9;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("bool c2c_has_ret_", result.Source, StringComparison.Ordinal);
        Assert.Contains("*result = x;", result.Source, StringComparison.Ordinal);
        Assert.Contains("c2c_has_ret_", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_finally_", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (c2c_has_ret_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CatchMismatchAndWhenFalseDoNotSwallowOtherExceptions()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class CatchFilterSample
            {
                [TranspileToCUDA]
                public static int Run(int flag)
                {
                    try
                    {
                        if (flag == 0)
                            throw new IndexOutOfRangeException("oom");
                        return 1;
                    }
                    catch (ArgumentException)
                    {
                        return -1;
                    }
                    catch (Exception) when (false)
                    {
                        return -2;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (false)", result.Source, StringComparison.Ordinal);
        Assert.Contains("&& (false)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void OffsetIndexInLimitLoopFallsBackToTwoRound()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class OffsetLimitSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Shift(int[] src, int[] dst, int n)
                {
                    for (int i = 0; i < n; i++)
                        dst[i] = src[i + 1];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
        Assert.Contains("Phase 2: execute writes strictly before earliest failing step", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CollapsedLoopHonorsNonUnitStep()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class StepTwoSample
            {
                [TranspileToCUDA]
                [CudaLoop("y", CudaLoopOrder.Any)]
                [CudaLoop("x", CudaLoopOrder.Any)]
                public static void Fill(double[] pixels, int width, int height)
                {
                    for (int y = 0; y < height; y += 2)
                    {
                        for (int x = 0; x < width; x += 2)
                        {
                            pixels[y * width + x] = 1.0;
                        }
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("* (long long)(2)", result.Source, StringComparison.Ordinal);
        Assert.Contains("/ (long long)(2)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InterpolatedThrowWithThreeArgumentsRefusesWith061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class TooManyThrowArgs
            {
                [TranspileToCUDA]
                public static int Fail(int a, int b, int c)
                {
                    throw new ArgumentException($"Bad {a}, {b}, {c}");
                }
            }
            """;

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA061");
    }

    [Fact]
    public void DryRunIncDecAndAssignmentValueEmitValidCpp()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DryRunValueSample
            {
                [TranspileToCUDA]
                public static void Run(byte[] bytes, int[] ints, int[] den, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        byte b = ++bytes[i];
                        int y = (ints[i] = 10);
                        ints[i] = (b + y) / den[i];
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("unsigned char c2c_old_", result.Source, StringComparison.Ordinal);
        Assert.Contains("unsigned char c2c_new_", result.Source, StringComparison.Ordinal);
        Assert.Contains("int c2c_val_", result.Source, StringComparison.Ordinal);
        Assert.Contains("int y = (c2c_val_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InterlockedInTwoRoundLoopFallsBackToThreadZero()
    {
        const string source = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;
            public static class InterlockedTwoRound
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Run(int[] values, int[] counts, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (values[i] / counts[i] > 0)
                            Interlocked.Increment(ref counts[i]);
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (csharp2cuda_thread() == 0)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LimitLoopGuardsZeroIterationsAndCatchesInTry()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class LimitTrySample
            {
                [TranspileToCUDA]
                public static int Copy(int[] src, int[] dst, int n)
                {
                    try
                    {
                        for (int i = 0; i < n; i++)
                            dst[i] = src[i];
                        return 1;
                    }
                    catch (IndexOutOfRangeException)
                    {
                        return -1;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("long long c2c_start_", result.Source, StringComparison.Ordinal);
        Assert.Contains(" < c2c_exec_end_", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_catch_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("if (false)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConditionalAccessInLimitLoopFallsBackToTwoRound()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ConditionalLimitSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void CopyMasked(int[] mask, int[] src, int[] dst, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (mask[i] != 0)
                            dst[i] = src[i];
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
        Assert.Contains("Phase 2: execute writes strictly before earliest failing step", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FindWithReturnInLoopForcesSingleThread()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class EarlyReturnSample
            {
                [TranspileToCUDA]
                public static int Find(int[] a, int[] b, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            if (a[j] == 0)
                                return j;
                        }
                    }
                    for (int i = 0; i < n; i++)
                        b[i] = a[i];
                    return -1;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_t0_has_ret_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NestedThreadZeroFallbackWithoutReturnEmitsSingleGuardAndWait()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class NestedFallbackSample
            {
                [TranspileToCUDA]
                public static void AccumulateAndAdd(int[] a, int[] b, int n)
                {
                    int acc = 0;
                    for (int i = 0; i < n; i++)
                    {
                        for (int j = 0; j < n; j++)
                            acc += a[j];
                    }
                    for (int i = 0; i < n; i++)
                        b[i] = a[i] + acc;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        var guardCount = result.Source
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n')
            .Count(static line => string.Equals(line.Trim(), "if (csharp2cuda_thread() == 0)", StringComparison.Ordinal));
        Assert.Equal(1, guardCount);
        Assert.Contains("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_t0_has_ret_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ContinueInsideParallelLoopFallsBackToThreadZero()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ContinueTwoRoundSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void DivideMasked(int[] skip, int[] src, int[] den, int[] dst, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (skip[i] != 0)
                            continue;
                        dst[i] = src[i] / den[i];
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (csharp2cuda_thread() == 0)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_cap_end_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EarlyReturnInLimitLoopForcesSingleThreadWithoutFalseThrow()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class LimitEarlyReturnSample
            {
                [TranspileToCUDA]
                public static void CopyUntil(int[] src, int[] dst, int n, bool stop)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (stop)
                            return;
                        dst[i] = src[i];
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_has_fail_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConditionalArenaAllocInCooperativeKernelSkipsBlockOnOom()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ConditionalArenaOomSample
            {
                [TranspileToCUDA]
                public static void Run(int[] src, int[] dst, int n, bool flag)
                {
                    if (flag)
                    {
                        int[] tmp = new int[n];
                        int y = 5;
                        tmp[0] = y;
                    }
                    for (int i = 0; i < n; i++)
                        dst[i] = src[i];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (tmp == nullptr) { csharp2cuda_throw(error,", result.Source, StringComparison.Ordinal);
        Assert.Contains("else", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("goto c2c_oom_end_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ForceSingleThreadPropagatesToCooperativeHelper()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class SingleThreadCallerSample
            {
                [TranspileToCUDA]
                public static int Run(int[] a, int[] b, int n)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (a[i] == 0)
                            return i;
                    }
                    Helper(a, b, n);
                    return -1;
                }

                private static void Helper(int[] a, int[] b, int n)
                {
                    for (int i = 0; i < n; i++)
                        b[i] = a[i] / (a[i] + 1);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("csharp2cuda_wait();", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ThrowingHelperInTwoRoundLoopFallsBackToThreadZero()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ThrowingHelperLoopSample
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Run(int[] num, int[] den, int[] dst, int n)
                {
                    for (int i = 0; i < n; i++)
                        dst[i] = Div(num[i], den[i]);
                }

                private static int Div(int a, int b) => a / b;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (csharp2cuda_thread() == 0)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CatchMatchesDerivedExceptionThrownInLaterHelper()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class CatchHierarchySample
            {
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    try
                    {
                        Helper(x);
                        if (x == 99)
                            throw new IndexOutOfRangeException("bad");
                        return 1;
                    }
                    catch (ArgumentException)
                    {
                        return -1;
                    }
                    catch (SystemException)
                    {
                        return -2;
                    }
                }

                private static void Helper(int x)
                {
                    ArgumentOutOfRangeException.ThrowIfNegative(x);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("/*C2C_CATCH_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("if (false)", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (c2c_err_0 == 2)", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (c2c_err_0 == 1 || c2c_err_0 == 2)", result.Source, StringComparison.Ordinal);
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
