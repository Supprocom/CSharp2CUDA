using System.Globalization;
using System.Text;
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
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        Assert.Contains("extern \"C\" __global__ void ScaleAll(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LambdaHelperSpecializationWithDoubleCaptureTranspilesEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void Compute(", result.Source, StringComparison.Ordinal);
        Assert.Contains("ApplyScaled_lambda1(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dadd_rn(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqWhereSelectSumTranspilesEndToEnd()
    {
        const string source = """
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqSumSample
            {
                [TranspileToCUDA]
                public static int SumPositiveDoubled(int[] values) =>
                    values.Where(x => x > 0).Select(x => x * 2).Sum();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        Assert.Contains("extern \"C\" __global__ void SumPositiveDoubled(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_checked(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqWhereSelectToArrayTranspilesEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        Assert.Contains("extern \"C\" __global__ void SumFilteredToArray(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_list<int>", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<int>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqDoubleWhereSelectSumIncludesExactMathGuard()
    {
        const string source = """
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqDoubleSumSample
            {
                [TranspileToCUDA]
                public static double SumPositiveScaled(double[] values) =>
                    values.Where(x => x > 0.0).Select(x => x * 2.0).Sum();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void SumPositiveScaled(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dadd_rn(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void YieldReturnIteratorInForEachTranspilesEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        Assert.Contains("extern \"C\" __global__ void SumOdds(", result.Source, StringComparison.Ordinal);
        Assert.Contains("c2c_arg_limit_", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_end_", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_cont_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(total,", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void GeneralRecursionLowersToExplicitStackWithoutCs2Cuda027()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class RecursiveFibonacciSample
            {
                private static int Fibonacci(int n) => n < 2 ? n : Fibonacci(n - 1) + Fibonacci(n - 2);

                [TranspileToCUDA]
                public static int ComputeFibonacci(int n) => Fibonacci(n);
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertNoDiagnostic(result, "CS2CUDA027");
        Assert.Contains("extern \"C\" __global__ void ComputeFibonacci(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_stack", result.Source, StringComparison.Ordinal);
        Assert.Contains("Fibonacci_call", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_push(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_top(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_pop(", result.Source, StringComparison.Ordinal);
        Assert.Contains("switch (call->place)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TailRecursionLowersToIterativeLoopWithoutCs2Cuda027()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertNoDiagnostic(result, "CS2CUDA027");
        Assert.Contains("extern \"C\" __global__ void ComputeFactorial(", result.Source, StringComparison.Ordinal);
        Assert.Contains("while (true)", result.Source, StringComparison.Ordinal);
        Assert.Contains("c2c_tail_start:", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto c2c_tail_start;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StringLengthIndexingAndOrdinalComparisonTranspileEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        Assert.Contains("extern \"C\" __global__ void Inspect(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_string", result.Source, StringComparison.Ordinal);
        Assert.Contains("const unsigned short* text", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_str_equals(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DictionaryConstructionLookupAndSumTranspileWithoutCs2Cuda030()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertNoDiagnostic(result, "CS2CUDA030");
        Assert.Contains("extern \"C\" __global__ void LookupSum(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_dict", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_contains_key(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_dict_try_get_value(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NumericTypesHalfInt128UInt128DecimalTranspileWithoutCs2Cuda007()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertNoDiagnostic(result, "CS2CUDA007");
        AssertHasExactMathGuard(result);
        Assert.Contains("struct csharp2cuda_half", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_half_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_i128", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i128_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_u128", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_u128_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_decimal", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_decimal_add(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void SeededRandomNextAndNextDoubleTranspileWithoutCs2Cuda030()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertNoDiagnostic(result, "CS2CUDA030");
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void DrawSample(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct csharp2cuda_random", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_seed(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_max(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_random_next_double(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClampSampleFloatTranspilesEndToEnd()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ClampHelperSample
            {
                [TranspileToCUDA]
                public static float ClampSample(float x, float lo, float hi) => Math.Clamp(x, lo, hi);
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void ClampSample(", result.Source, StringComparison.Ordinal);
        Assert.Contains("float x, float lo, float hi", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_error", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MathAbsBitOperationsPopCountAndBitConverterTranspileEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void InspectBitsAndAbs(", result.Source, StringComparison.Ordinal);
        Assert.Contains("fabsf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("fabs(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__float_as_int(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__popc(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void GenericMathNumberConstraintHelperTranspilesEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void SumBoth(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Sum_int(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Sum_double(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dadd_rn(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UserDefinedInterfaceMethodDispatchTranspilesEndToEnd()
    {
        const string source = """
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
            """;

        var result = CudaTestCompiler.Transpile(source);
        AssertSucceeded(result);
        AssertHasExactMathGuard(result);
        Assert.Contains("extern \"C\" __global__ void ComputeArea(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct c2c_iface_IShape", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct c2c_box_Square", result.Source, StringComparison.Ordinal);
        Assert.Contains("Circle_Area(", result.Source, StringComparison.Ordinal);
        Assert.Contains("Square_Area(", result.Source, StringComparison.Ordinal);
        Assert.Contains("switch (", result.Source, StringComparison.Ordinal);
    }

    private static void AssertSucceeded(CudaTranspilationResult result) =>
        Assert.True(result.Succeeded, Format(result));

    private static void AssertHasExactMathGuard(CudaTranspilationResult result) =>
        Assert.Contains(ExpectedExactMathGuard, result.Source, StringComparison.Ordinal);

    private static void AssertNoDiagnostic(CudaTranspilationResult result, string diagnosticId)
    {
        var found = false;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal))
            {
                found = true;
                break;
            }
        }

        Assert.False(found, "Unexpected diagnostic " + diagnosticId + ": " + Format(result));
    }

    private static string Format(CudaTranspilationResult result)
    {
        var sb = new StringBuilder();
        foreach (var diagnostic in result.Diagnostics)
        {
            if (sb.Length > 0)
                sb.AppendLine();
            sb.Append(diagnostic.Id);
            sb.Append(": ");
            sb.Append(diagnostic.GetMessage(CultureInfo.InvariantCulture));
        }

        return sb.ToString();
    }
}
