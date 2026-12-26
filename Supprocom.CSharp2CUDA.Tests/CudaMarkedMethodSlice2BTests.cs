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
        Assert.Contains("//   execution: parallel", result.Source, StringComparison.Ordinal);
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
        Assert.Contains("atomicMin((unsigned long long*)&error->step", result.Source, StringComparison.Ordinal);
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
        Assert.Contains("long long c2c_mem_used = 0;", result.Source, StringComparison.Ordinal);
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

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
