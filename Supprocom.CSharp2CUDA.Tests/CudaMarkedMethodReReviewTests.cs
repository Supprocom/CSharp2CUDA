using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodReReviewTests
{
    [Fact]
    public void B1ShortCircuitTernaryWhileAndForDoNotHoistErrorGuards()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class Guards
            {
                [TranspileToCUDA]
                public static int Check(int x, int y, int[,] grid, int r, int c, int n, int? maybe)
                {
                    int t = y == 0 ? 0 : x / y;
                    if (y != 0 && x / y > 1) t += 1;
                    if (maybe.HasValue && maybe.Value > 0) t += 2;
                    if (r >= 0 && r < grid.GetLength(0) && grid[r, c] > 0) t += 3;
                    for (int i = 0; i < n && grid[i, 0] > 0; i++) t += i;
                    while (y != 0 && x / y > 0) { y--; }
                    return t;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("if (c2c_cond_", result.Source, StringComparison.Ordinal);
        Assert.Contains("while (true)", result.Source, StringComparison.Ordinal);
        Assert.Contains("for (; ;", result.Source, StringComparison.Ordinal);
        Assert.Contains("if ((y == 0))", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void B2CompoundAssignmentUsesPromotedTypeNarrowWrapAndSingleEvaluation()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class CompoundOps
            {
                [TranspileToCUDA]
                public static int Run(int x, float f, sbyte sb, short sh, double[] arr, int[] iarr, int b)
                {
                    int idx = 0;
                    f *= x;
                    sb += 50;
                    sh += 10000;
                    arr[idx++] += 1.5;
                    iarr[idx++] /= b;
                    return (int)(f + x) + sb + sh + idx;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__fmul_rn(f, (float)(x))", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i8_from_bits((unsigned int)(csharp2cuda_i32_add(csharp2cuda_i32_from_bits((unsigned int)(sb)), 50)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i16_from_bits((unsigned int)(csharp2cuda_i32_add(csharp2cuda_i32_from_bits((unsigned int)(sh)), 10000)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("double* c2c_lhs_", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* c2c_lhs_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void B3StaticArrayPassedToMutatingHelperAndInterlockedElementPromoteToWritten()
    {
        const string source = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;
            public static class StaticMut
            {
                private static readonly int[] Passed = [1, 2, 3];
                private static readonly int[] AtomicArr = [4, 5, 6];

                private static void Mutate(int[] a) { a[0] = 9; }

                [TranspileToCUDA]
                public static int Run()
                {
                    Mutate(Passed);
                    Interlocked.Increment(ref AtomicArr[0]);
                    return Passed[0] + AtomicArr[0];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("__device__ const int Passed", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ const int AtomicArr", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* Passed, int Passed_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* AtomicArr, int AtomicArr_length", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void B4FileScopeStaticArrayInitializersContainNoDeviceIntrinsics()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class StaticFloats
            {
                private static readonly float[] NegZeros = [-0.0f, 1.0f];
                private static readonly double[] WithSpecials = [double.NaN, double.PositiveInfinity, 1.0];

                [TranspileToCUDA]
                public static double Run(int i) => NegZeros[i] + WithSpecials[i];
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__device__ const float NegZeros[2] = { -0.0f, 1.0f };", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ const double WithSpecials", result.Source, StringComparison.Ordinal);
        Assert.Contains("const double* WithSpecials, int WithSpecials_length", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__int_as_float", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__longlong_as_double", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("var b = a; Cuda.AnyOrder(); for (int i = 1; i < n; i++) { b[i] = a[i - 1]; }")]
    [InlineData("int sum = 0; Cuda.AnyOrder(); for (int i = 0; (sum += a[i]) < 10; i++) { }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { HelperWriteStatic(); }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { HelperWriteArray(a); }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { System.Threading.Interlocked.Increment(ref shared); }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { a[0] = x[i]; }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { ref int r = ref a[0]; r += x[i]; }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { System.Threading.Interlocked.Increment(ref a[0]); }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { Bump(ref a[0]); }")]
    [InlineData("Cuda.AnyOrder(); for (int i = 0; i < n; i++) { ref int r = ref a[0]; System.Threading.Interlocked.Increment(ref r); }")]
    public void B5LoopOrderAnyRefusesSoundlyOnClosedGaps(string body)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;
            public static class LoopGaps
            {
                private static int shared;
                private static void HelperWriteStatic() { shared = 1; }
                private static void HelperWriteArray(int[] target) { target[0] = 1; }
                private static void Bump(ref int v) { v++; }

                [TranspileToCUDA]
                public static void Kernel(int[] a, int[] x, int n)
                {
                    {{body}}
                }
            }
            """;

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA054");
    }

    [Fact]
    public void B5DynamicScatterWithNoReadStillAllowsLoopOrderAny()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ScatterOk
            {
                [TranspileToCUDA]
                public static void Kernel(int[] target, int[] idx, int[] values, int n)
                {
                    Cuda.AnyOrder();
                    for (int i = 0; i < n; i++)
                        target[idx[i]] = values[i];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
    }

    [Fact]
    public void NonBlockersMangleReservedParamNamesDisambiguateStaticsSingleEvalThrowIfRefuseUIntInterlockedAndTupleErrorHeader()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class StatA { public static readonly int[] Table = [1]; }
            public static class StatB { public static readonly int[] Table = [2]; }
            public static class NbSuite
            {
                private static int Next() => 1;

                [TranspileToCUDA]
                public static (int A, int B) Run(int result, int error)
                {
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(Next());
                    return (StatA.Table[0] + StatB.Table[0] + result, error);
                }
            }
            """;

        var res = CudaTestCompiler.Transpile(source);
        Assert.True(res.Succeeded, Format(res));
        Assert.Contains("int param_result, int param_error", res.Source, StringComparison.Ordinal);
        Assert.Contains("StatA_Table", res.Source, StringComparison.Ordinal);
        Assert.Contains("StatB_Table", res.Source, StringComparison.Ordinal);
        Assert.Contains("int c2c_a_", res.Source, StringComparison.Ordinal);
        Assert.Contains("valid if error stays zero", res.Source, StringComparison.Ordinal);

        const string uintInterlocked = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;
            public static class BadInterlocked
            {
                [TranspileToCUDA]
                public static uint Run(ref uint x) => Interlocked.Increment(ref x);
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(uintInterlocked), "CS2CUDA061");
    }

    [Fact]
    public void NarrowIntegralCompoundShiftPromotesToIntAndWrapsBack()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class NarrowShift
            {
                [TranspileToCUDA]
                public static int Run(sbyte sb, short sh)
                {
                    sb <<= 2;
                    sh >>= 1;
                    return sb + sh;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_i8_from_bits((unsigned int)(csharp2cuda_i32_shl(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i16_from_bits((unsigned int)(csharp2cuda_i32_shr(", result.Source, StringComparison.Ordinal);
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
