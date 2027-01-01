using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodParallelLoopTests
{
    [Fact]
    public void VectorScaleEmitsThreadStridedParallelLoop()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static double[] Scale(double[] values, double factor)
            {
                var output = new double[values.Length];
                for (int i = 0; i < values.Length; i++)
                    output[i] = values[i] * factor;
                return output;
            }
            """);
        Assert.Contains("//   execution: runs on all threads", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("if (csharp2cuda_thread() != 0) return;", cuda, StringComparison.Ordinal);
        AssertContains(cuda, "csharp2cuda_thread()", "csharp2cuda_threads()", "__dmul_rn(values[i], factor)");
    }

    [Fact]
    public void NoiseMapCollapsesNestedLoopsWithCrossClassHelper()
    {
        var compilation = CudaTestCompiler.AddSource(
            CudaTestCompiler.CreateCompilation("""
                public static class NoiseMath
                {
                    public static double Sample(int x, int y, double scale) => (x + y) * scale;
                }
                """, "NoiseMath.cs"),
            """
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
                """,
            "NoiseMap.cs");
        var cuda = Translated(CudaTranspiler.Transpile(compilation));
        AssertContains(cuda, "NoiseMath_Sample(x, y, scale)", "csharp2cuda_thread()", "csharp2cuda_threads()");
    }

    [Fact]
    public void MatMulCollapsesOuterIJAndKeepsInnerKSumSequential()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Multiply(double[,] a, double[,] b, double[,] r, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                {
                    Cuda.AnyOrder();
                    for (int j = 0; j < n; j++)
                    {
                        double sum = 0.0;
                        for (int k = 0; k < n; k++)
                            sum += a[i, k] * b[k, j];
                        r[i, j] = sum;
                    }
                }
            }
            """);
        AssertContains(cuda, "for (long long c2c_step_", "for (int k = 0;", "__dadd_rn(sum, __dmul_rn(");
    }

    [Fact]
    public void StencilSwapEmitsCooperativeWaitAndHeader()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Run(double[] now, double[] next, int n, int steps)
            {
                for (int t = 0; t < steps; t++)
                {
                    Cuda.AnyOrder();
                    for (int i = 1; i < n - 1; i++)
                        next[i] = (now[i - 1] + now[i + 1]) / 2.0;
                    (now, next) = (next, now);
                }
            }
            """);
        AssertContains(cuda,
            "#include <cooperative_groups.h>",
            "needs a cooperative launch",
            "csharp2cuda_wait();",
            "double* c2c_swap_");
    }

    [Fact]
    public void ThrowWithInterpolationAndTryCatchFinallyEmitCleanly()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda,
            "No values in column {0}.",
            "csharp2cuda_throw(error,",
            "goto c2c_catch_",
            "goto c2c_finally_",
            "c2c_err_");
    }

    [Fact]
    public void DataDependentExceptionLoopEmitsTwoRoundDeterministicAgreement()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void DivideAll(int[] num, int[] den, int[] output, int n)
            {
                for (int i = 0; i < n; i++)
                    output[i] = num[i] / den[i];
            }
            """);
        AssertContains(cuda,
            "needs a cooperative launch",
            "Phase 1: agree on earliest failing step",
            "Phase 2: execute writes strictly before earliest failing step",
            "atomicMin(&error->min_step_key,",
            "csharp2cuda_record_min_step(error,",
            "csharp2cuda_record_step_error(error,",
            "error->has_min_step != 0 && c2c_step_");
        Assert.DoesNotContain("error->lock", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("while (atomicCAS", cuda, StringComparison.Ordinal);
        AssertContains(cuda, "if (error != nullptr && error->code != 0) return;", "csharp2cuda_wait();");
    }

    [Fact]
    public void LimitComputableExceptionLoopComputesBoundBeforeParallelLoop()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Copy(int[] src, int[] dst, int n)
            {
                for (int i = 0; i < n; i++)
                    dst[i] = src[i];
            }
            """);
        AssertContains(cuda, "csharp2cuda_thread()", "csharp2cuda_threads()");
    }

    [Fact]
    public void MemoryArenaAndListGrowthEmitConditionalHelpers()
    {
        var cuda = TranslateMethods("""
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
            """, usings: "using System.Collections.Generic;");
        AssertContains(cuda,
            "char* memory, long long memory_length",
            "csharp2cuda_new<double>(",
            "csharp2cuda_list<int> hits = {};",
            "csharp2cuda_add(&hits,",
            "csharp2cuda_param_list_add(callerItems, callerItems_length, callerItems_count,",
            "hits.count = 0;",
            "OutOfMemoryException",
            "unsigned long long* c2c_mem_used",
            "atomicCAS(memory_used, cur, next)",
            "if (cur > limit)");
        Assert.DoesNotContain("long long c2c_mem_used = 0;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ScatterWithAnyRunsParallelAndCarriedDepRefuses054()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Scatter(double[] target, int[] index, double[] values, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                    target[index[i]] = values[i];
            }
            """);
        AssertContains(cuda, "needs a cooperative launch", "csharp2cuda_thread()", "csharp2cuda_threads()");

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class CarriedConflict
            {
                [TranspileToCUDA]
                public static double Decay(double[] values, int n)
                {
                    double state = 0;
                    Cuda.AnyOrder();
                    for (int i = 0; i < n; i++)
                        state = state * 0.9 + values[i];
                    return state;
                }
            }
            """), "CS2CUDA054");
    }

    [Fact]
    public void NonExactMathRemainsRefusedWith061()
    {
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class BadMath
            {
                [TranspileToCUDA]
                public static double Eval(double x) => Math.Exp(x) + Math.Pow(x, 2.0);
            }
            """), "CS2CUDA061");
    }

    [Fact]
    public void TryReturnRunsFinallyBeforeReturning()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda,
            "bool c2c_has_ret_",
            "*result = x;",
            "c2c_has_ret_",
            "goto c2c_finally_",
            "if (c2c_has_ret_");
    }

    [Fact]
    public void CatchMismatchAndWhenFalseDoNotSwallowOtherExceptions()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda, "if (false)", "&& (false)");
    }

    [Fact]
    public void OffsetIndexInLimitLoopFallsBackToTwoRound()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Shift(int[] src, int[] dst, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                    dst[i] = src[i + 1];
            }
            """);
        AssertContains(cuda,
            "Phase 1: agree on earliest failing step",
            "Phase 2: execute writes strictly before earliest failing step");
    }

    [Fact]
    public void CollapsedLoopHonorsNonUnitStep()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Fill(double[,] pixels, int width, int height)
            {
                for (int y = 0; y < height; y += 2)
                {
                    for (int x = 0; x < width; x += 2)
                    {
                        pixels[y, x] = 1.0;
                    }
                }
            }
            """);
        AssertContains(cuda, "* (long long)(2)", "/ (long long)(2)");
    }

    [Fact]
    public void InterpolatedThrowWithThreeArgumentsRefusesWith061()
    {
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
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
            """), "CS2CUDA061");
    }

    [Fact]
    public void DryRunIncDecAndAssignmentValueEmitValidCpp()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda, "unsigned char c2c_old_", "unsigned char c2c_new_", "int c2c_val_", "int y = (c2c_val_");
    }

    [Fact]
    public void InterlockedInTwoRoundLoopFallsBackToThreadZero()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Run(int[] values, int[] counts, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                {
                    if (values[i] / counts[i] > 0)
                        Interlocked.Increment(ref counts[i]);
                }
            }
            """, usings: "using System.Threading;");
        Assert.Contains("if (csharp2cuda_thread() == 0)", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void LimitLoopGuardsZeroIterationsAndCatchesInTry()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda, "long long c2c_start_", " < c2c_exec_end_", "goto c2c_catch_");
        Assert.DoesNotContain("if (false)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ConditionalAccessInLimitLoopFallsBackToTwoRound()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void CopyMasked(int[] mask, int[] src, int[] dst, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                {
                    if (mask[i] != 0)
                        dst[i] = src[i];
                }
            }
            """);
        AssertContains(cuda,
            "Phase 1: agree on earliest failing step",
            "Phase 2: execute writes strictly before earliest failing step");
    }

    [Fact]
    public void FindWithReturnInLoopForcesSingleThread()
    {
        var cuda = TranslateMethods("""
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
            """);
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_t0_has_ret_", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_wait();", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void NestedThreadZeroFallbackWithoutReturnEmitsSingleGuardAndWait()
    {
        var cuda = TranslateMethods("""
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
            """);
        var guardCount = cuda
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n')
            .Count(static line => string.Equals(line.Trim(), "if (csharp2cuda_thread() == 0)", StringComparison.Ordinal));
        Assert.Equal(1, guardCount);
        Assert.Contains("csharp2cuda_wait();", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_t0_has_ret_", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ContinueInsideParallelLoopFallsBackToThreadZero()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void DivideMasked(int[] skip, int[] src, int[] den, int[] dst, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                {
                    if (skip[i] != 0)
                        continue;
                    dst[i] = src[i] / den[i];
                }
            }
            """);
        Assert.Contains("if (csharp2cuda_thread() == 0)", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_cap_end_", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void EarlyReturnInLimitLoopForcesSingleThreadWithoutFalseThrow()
    {
        var cuda = TranslateMethods("""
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
            """);
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_has_fail_", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ConditionalArenaAllocInCooperativeKernelSkipsBlockOnOom()
    {
        var cuda = TranslateMethods("""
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
            """);
        AssertContains(cuda, "if (tmp == nullptr) { csharp2cuda_throw(error,", "else");
        Assert.DoesNotContain("goto c2c_oom_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_wait();", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ForceSingleThreadPropagatesToCooperativeHelper()
    {
        var cuda = TranslateMethods("""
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
            """);
        Assert.DoesNotContain("csharp2cuda_wait();", cuda, StringComparison.Ordinal);
        Assert.Contains("if (csharp2cuda_thread() != 0) return;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ThrowingHelperInTwoRoundLoopFallsBackToThreadZero()
    {
        var cuda = TranslateMethods("""
            [TranspileToCUDA]
            public static void Run(int[] num, int[] den, int[] dst, int n)
            {
                Cuda.AnyOrder();
                for (int i = 0; i < n; i++)
                    dst[i] = Div(num[i], den[i]);
            }

            private static int Div(int a, int b) => a / b;
            """);
        Assert.Contains("if (csharp2cuda_thread() == 0)", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Phase 1: agree on earliest failing step", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void CatchMatchesDerivedExceptionThrownInLaterHelper()
    {
        var cuda = TranslateMethods("""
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
            """);
        Assert.DoesNotContain("/*C2C_CATCH_", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("if (false)", cuda, StringComparison.Ordinal);
        AssertContains(cuda, "if (c2c_err_0 == 2)", "if (c2c_err_0 == 1 || c2c_err_0 == 2)");
    }
}
