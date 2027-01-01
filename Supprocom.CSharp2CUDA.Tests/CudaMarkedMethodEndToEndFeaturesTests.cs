using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodEndToEndFeaturesTests
{
    private const string ExpectedExactMathGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    [Fact]
    public void LambdaScaleInLoopTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class LambdaScaleSample
            {
                [TranspileToCUDA]
                public static int[] ScaleAll(int[] values, int factor)
                {
                    Func<int, int> scale = x => x * factor + 1;
                    var output = new int[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        output[i] = scale(values[i]);
                    return output;
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            "extern \"C\" __global__ void ScaleAll(",
            "csharp2cuda_i32_mul(",
            "csharp2cuda_i32_add(");
    }

    [Fact]
    public void LambdaHelperSpecializationWithDoubleCaptureTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class LambdaDoubleCaptureSample
            {
                private static double ApplyScaled(Func<double, double> transform, double value) =>
                    transform(value) + 1.0;

                [TranspileToCUDA]
                public static double Compute(double factor, double input) =>
                    ApplyScaled(x => x * factor + 0.5, input);
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void Compute(",
            "ApplyScaled_lambda1(",
            "__dmul_rn(",
            "__dadd_rn(");
    }

    [Fact]
    public void LinqWhereSelectSumTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqSumSample
            {
                [TranspileToCUDA]
                public static int SumPositiveDoubled(int[] values) =>
                    values.Where(x => x > 0).Select(x => x * 2).Sum();
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            "extern \"C\" __global__ void SumPositiveDoubled(",
            "csharp2cuda_i32_mul(",
            "csharp2cuda_i32_add_checked(");
    }

    [Fact]
    public void LinqWhereSelectToArrayTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqToArraySample
            {
                [TranspileToCUDA]
                public static int SumFilteredToArray(int[] values)
                {
                    var filtered = values.Where(x => x > 0).Select(x => x * 2).ToArray();
                    int total = 0;
                    for (int i = 0; i < filtered.Length; i++)
                        total += filtered[i];
                    return total;
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            "extern \"C\" __global__ void SumFilteredToArray(",
            "csharp2cuda_list<int>",
            "csharp2cuda_add(",
            "csharp2cuda_new<int>(");
    }

    [Fact]
    public void LinqDoubleWhereSelectSumIncludesExactMathGuard()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqDoubleSumSample
            {
                [TranspileToCUDA]
                public static double SumPositiveScaled(double[] values) =>
                    values.Where(x => x > 0.0).Select(x => x * 2.0).Sum();
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void SumPositiveScaled(",
            "__dmul_rn(",
            "__dadd_rn(");
    }

    [Fact]
    public void YieldReturnIteratorInForEachTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class YieldIteratorSample
            {
                private static IEnumerable<int> Odds(int limit)
                {
                    for (int i = 0; i < limit; i++)
                    {
                        if (i > 10) yield break;
                        if ((i & 1) == 0) continue;
                        yield return i;
                    }
                }

                [TranspileToCUDA]
                public static int SumOdds(int n)
                {
                    int total = 0;
                    foreach (var item in Odds(n))
                    {
                        if (item == 3) continue;
                        if (item == 7) break;
                        total += item;
                    }
                    return total;
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            "extern \"C\" __global__ void SumOdds(",
            "c2c_arg_limit_",
            "goto c2c_yield_end_",
            "goto c2c_yield_cont_",
            "csharp2cuda_i32_add(total,");
    }

    [Fact]
    public void GeneralRecursionLowersToExplicitStackWithoutCs2Cuda027()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class RecursiveFibonacciSample
            {
                private static int Fibonacci(int n) => n < 2 ? n : Fibonacci(n - 1) + Fibonacci(n - 2);

                [TranspileToCUDA]
                public static int ComputeFibonacci(int n) => Fibonacci(n);
            }
            """);
        CudaTestCompiler.Translated(result);
        AssertNoDiagnostic(result, "CS2CUDA027");
        CudaTestCompiler.AssertContains(result.Source,
            "extern \"C\" __global__ void ComputeFibonacci(",
            "struct csharp2cuda_stack",
            "Fibonacci_call",
            "csharp2cuda_push(",
            "csharp2cuda_top(",
            "csharp2cuda_pop(",
            "switch (call->place)");
    }

    [Fact]
    public void TailRecursionLowersToIterativeLoopWithoutCs2Cuda027()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class TailRecursiveFactorialSample
            {
                private static int FactorialTail(int n, int acc)
                {
                    if (n <= 1)
                        return acc;
                    return FactorialTail(n - 1, acc * n);
                }

                [TranspileToCUDA]
                public static int ComputeFactorial(int n) => FactorialTail(n, 1);
            }
            """);
        CudaTestCompiler.Translated(result);
        AssertNoDiagnostic(result, "CS2CUDA027");
        CudaTestCompiler.AssertContains(result.Source,
            "extern \"C\" __global__ void ComputeFactorial(",
            "while (true)",
            "c2c_tail_start:",
            "goto c2c_tail_start;");
    }

    [Fact]
    public void StringLengthIndexingAndOrdinalComparisonTranspileEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class StringInspectSample
            {
                [TranspileToCUDA]
                public static int Inspect(string text, string other)
                {
                    if (string.Equals(text, other, StringComparison.Ordinal))
                        return text.Length;
                    return text.Length > 0 ? text[0] : 0;
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            "extern \"C\" __global__ void Inspect(",
            "struct csharp2cuda_string",
            "const unsigned short* text",
            "csharp2cuda_str_equals(");
    }

    [Fact]
    public void DictionaryConstructionLookupAndSumTranspileWithoutCs2Cuda030()
    {
        var result = CudaTestCompiler.Transpile("""
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class DictionaryLookupSample
            {
                [TranspileToCUDA]
                public static int LookupSum(int[] keys, int[] values, int probe)
                {
                    var map = new Dictionary<int, int>();
                    for (int i = 0; i < keys.Length; i++)
                        map.Add(keys[i], values[i]);
                    int sum = 0;
                    int found = 0;
                    if (map.ContainsKey(probe) && map.TryGetValue(probe, out found))
                        sum += found;
                    return sum;
                }
            }
            """);
        CudaTestCompiler.Translated(result);
        AssertNoDiagnostic(result, "CS2CUDA030");
        CudaTestCompiler.AssertContains(result.Source,
            "extern \"C\" __global__ void LookupSum(",
            "struct csharp2cuda_dict",
            "csharp2cuda_dict_add(",
            "csharp2cuda_dict_contains_key(",
            "csharp2cuda_dict_try_get_value(");
    }

    [Fact]
    public void NumericTypesHalfInt128UInt128DecimalTranspileWithoutCs2Cuda007()
    {
        var result = CudaTestCompiler.Transpile("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class NumericTypesSample
            {
                [TranspileToCUDA]
                public static Half CombineHalf(Half a, Half b) => (a + b) * a;

                [TranspileToCUDA]
                public static Int128 CombineInt128(Int128 a, Int128 b) => (a + b) * a;

                [TranspileToCUDA]
                public static UInt128 CombineUInt128(UInt128 a, UInt128 b) => (a + b) * a;

                [TranspileToCUDA]
                public static decimal CombineDecimal(decimal a, decimal b) => (a + b) * a;
            }
            """);
        CudaTestCompiler.Translated(result);
        AssertNoDiagnostic(result, "CS2CUDA007");
        CudaTestCompiler.AssertContains(result.Source,
            ExpectedExactMathGuard,
            "struct csharp2cuda_half",
            "csharp2cuda_half_add(",
            "struct csharp2cuda_i128",
            "csharp2cuda_i128_add(",
            "struct csharp2cuda_u128",
            "csharp2cuda_u128_add(",
            "struct csharp2cuda_decimal",
            "csharp2cuda_decimal_add(");
    }

    [Fact]
    public void SeededRandomNextAndNextDoubleTranspileWithoutCs2Cuda030()
    {
        var result = CudaTestCompiler.Transpile("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class SeededRandomSample
            {
                [TranspileToCUDA]
                public static double DrawSample(int seed)
                {
                    var rng = new Random(seed);
                    int a = rng.Next();
                    int b = rng.Next(100);
                    double unit = rng.NextDouble();
                    return a + b + unit;
                }
            }
            """);
        CudaTestCompiler.Translated(result);
        AssertNoDiagnostic(result, "CS2CUDA030");
        CudaTestCompiler.AssertContains(result.Source,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void DrawSample(",
            "struct csharp2cuda_random",
            "csharp2cuda_random_seed(",
            "csharp2cuda_random_next(",
            "csharp2cuda_random_next_max(",
            "csharp2cuda_random_next_double(");
    }

    [Fact]
    public void ClampSampleFloatTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ClampHelperSample
            {
                [TranspileToCUDA]
                public static float ClampSample(float x, float lo, float hi) => Math.Clamp(x, lo, hi);
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void ClampSample(",
            "float x, float lo, float hi",
            "csharp2cuda_error",
            "csharp2cuda_throw(");
    }

    [Fact]
    public void MathAbsBitOperationsPopCountAndBitConverterTranspileEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using System.Numerics;
            using Supprocom.CSharp2CUDA;
            public static class BclBitAndAbsSample
            {
                [TranspileToCUDA]
                public static int InspectBitsAndAbs(float x, double y, uint mask)
                {
                    float af = Math.Abs(x);
                    double ad = Math.Abs(y);
                    int bits = BitConverter.SingleToInt32Bits(af);
                    int pop = BitOperations.PopCount(mask);
                    return bits + pop + (ad > 0.0 ? 1 : 0);
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void InspectBitsAndAbs(",
            "fabsf(",
            "fabs(",
            "__float_as_int(",
            "__popc(");
    }

    [Fact]
    public void GenericMathNumberConstraintHelperTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using System;
            using System.Numerics;
            using Supprocom.CSharp2CUDA;
            public static class GenericMathEndToEndSample
            {
                private static T Sum<T>(ReadOnlySpan<T> values) where T : INumber<T>
                {
                    T total = T.Zero;
                    foreach (T item in values)
                        total += item;
                    return total;
                }

                [TranspileToCUDA]
                public static double SumBoth(int[] ints, double[] doubles) =>
                    Sum<int>(ints) + Sum<double>(doubles);
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void SumBoth(",
            "Sum_int(",
            "csharp2cuda_i32_add(",
            "Sum_double(",
            "__dadd_rn(");
    }

    [Fact]
    public void UserDefinedInterfaceMethodDispatchTranspilesEndToEnd()
    {
        var cuda = CudaTestCompiler.Translate("""
            using Supprocom.CSharp2CUDA;
            public interface IShape
            {
                double Area();
            }
            public sealed class Circle : IShape
            {
                public double Radius;
                public Circle(double radius) { Radius = radius; }
                public double Area() => 3.141592653589793 * Radius * Radius;
            }
            public struct Square : IShape
            {
                public double Side;
                public Square(double side) { Side = side; }
                public double Area() => Side * Side;
            }
            public static class InterfaceDispatchSample
            {
                [TranspileToCUDA]
                public static double ComputeArea(double radius, double side, bool pickCircle)
                {
                    IShape shape = pickCircle ? (IShape)new Circle(radius) : new Square(side);
                    return shape.Area();
                }
            }
            """);
        CudaTestCompiler.AssertContains(cuda,
            ExpectedExactMathGuard,
            "extern \"C\" __global__ void ComputeArea(",
            "struct c2c_iface_IShape",
            "struct c2c_box_Square",
            "Circle_Area(",
            "Square_Area(",
            "switch (");
    }

    private static void AssertNoDiagnostic(CudaTranspilationResult result, string diagnosticId) =>
        Assert.False(
            result.Diagnostics.Any(item => string.Equals(item.Id, diagnosticId, StringComparison.Ordinal)),
            "Unexpected diagnostic " + diagnosticId + ": " + string.Join(Environment.NewLine, result.Diagnostics));
}
