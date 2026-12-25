using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaPortableProfileTests
{
    [Fact]
    public void TranspileFollowsOrdinaryArrayAlgorithm()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static double Sum(double[] values)
                {
                    double result = 0.0;
                    for (int index = 0; index < values.Length; index++)
                        result += values[index];
                    return result;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ArrayAdapter
            {
                [CudaGlobal(Name = "sum_values")]
                private static void Run(double* values, int count, double* output)
                {
                    if (Cuda.BlockIdx.X == 0 && Cuda.ThreadIdx.X == 0)
                        output[0] = ExistingAlgorithm.Sum(Cuda.ReadOnlyArray(values, count));
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(
            "struct csharp2cuda_readonly_array_view",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(".get_length()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_readonly_array_view<double>(values, count, (values == nullptr))",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains("ExistingAlgorithm_Sum_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ArrayViewContractsRejectManagedExecution()
    {
        Assert.Throws<InvalidOperationException>(() => InvokeArray());
        Assert.Throws<InvalidOperationException>(() => InvokeReadOnlyArray());

        static unsafe double[] InvokeArray()
        {
            double value = 1.0;
            return Cuda.Array(&value, 1);
        }

        static unsafe double[] InvokeReadOnlyArray()
        {
            double value = 1.0;
            return Cuda.ReadOnlyArray(&value, 1);
        }
    }

    [Fact]
    public void TranspileRejectsWriteThroughReadOnlyArrayView()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static void Clear(int[] values)
                {
                    values[0] = 0;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ArrayAdapter
            {
                [CudaGlobal]
                private static void Run(int* values, int count)
                {
                    ExistingAlgorithm.Clear(Cuda.ReadOnlyArray(values, count));
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA031", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileAllowsWriteThroughWritableArrayView()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static void Clear(int[] values)
                {
                    values[0] = 0;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ArrayAdapter
            {
                [CudaGlobal]
                private static void Run(int* values, int count)
                {
                    ExistingAlgorithm.Clear(Cuda.Array(values, count));
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_array_view<int>", result.Source, StringComparison.Ordinal);
        Assert.Contains("asm volatile(\"trap;\")", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesArrayNullStateAndSpanDefaultState()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int ArrayLength()
                {
                    int[] values = default;
                    return values.Length;
                }

                public static int SpanLength()
                {
                    Span<int> values = default;
                    return values.Length;
                }
            }

            [TranspileToCUDA]
            internal static class ViewAdapter
            {
                [CudaDevice]
                private static int ArrayLength() => ExistingAlgorithm.ArrayLength();

                [CudaDevice]
                private static int SpanLength() => ExistingAlgorithm.SpanLength();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("(nullptr, 0, true)", result.Source, StringComparison.Ordinal);
        Assert.Contains("(nullptr, 0, false)", result.Source, StringComparison.Ordinal);
        Assert.Contains("if (is_null) asm volatile(\"trap;\")", result.Source, StringComparison.Ordinal);
        Assert.Contains(".get_length()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesNormalReadOnlySpanAndSlice()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int SumTail(ReadOnlySpan<int> values)
                {
                    ReadOnlySpan<int> tail = values.Slice(1);
                    int result = 0;
                    for (int index = 0; index < tail.Length; index++)
                        result += tail[index];
                    return result;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class SpanAdapter
            {
                [CudaGlobal]
                private static void Run(int* values, int count, int* output)
                {
                    ReadOnlySpan<int> view = new ReadOnlySpan<int>(values, count);
                    output[0] = ExistingAlgorithm.SumTail(view);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(
            "csharp2cuda_readonly_array_view<int>",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(".slice(1)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileConvertsWritableSpanToReadOnlySpan()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int ReadFirst(Span<int> values)
                {
                    ReadOnlySpan<int> readOnly = values;
                    return readOnly[0];
                }
            }

            [TranspileToCUDA]
            internal static unsafe class SpanAdapter
            {
                [CudaGlobal]
                private static void Run(int* values, int* output)
                {
                    Span<int> view = new Span<int>(values, 1);
                    output[0] = ExistingAlgorithm.ReadFirst(view);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_readonly_array_view<int>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileConvertsArrayViewsToSpanParameters()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int ReadFirst(ReadOnlySpan<int> values) => values[0];

                public static void Scale(Span<double> values, double factor)
                {
                    values[0] *= factor;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class SpanAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, double* output)
                {
                    int first = ExistingAlgorithm.ReadFirst(Cuda.ReadOnlyArray(input, 1));
                    ExistingAlgorithm.Scale(Cuda.Array(output, 1), first);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_readonly_array_view<int>", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_view<double>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileBlocksOrderedPrefixesInsideEmbeddedStatements()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class ConditionalAdapter
            {
                [CudaGlobal]
                private static void Run(int value, int* output)
                {
                    if (value >= 0)
                        output[0] = value + 1;
                    else
                        output[0] = value - 1;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(")\n    {\n", result.Source, StringComparison.Ordinal);
        // Each statement has its own #line, so one can stand between else and its brace.
        Assert.Matches("    else\n(#line [^\n]*\n)?    \\{\n", result.Source);
    }

    [Fact]
    public void TranspileLowersArrayForeach()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int Sum(int[] values)
                {
                    int result = 0;
                    foreach (int value in values)
                        result += value;
                    return result;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ForeachAdapter
            {
                [CudaGlobal]
                private static void Run(int* values, int count, int* output)
                {
                    output[0] = ExistingAlgorithm.Sum(Cuda.ReadOnlyArray(values, count));
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("while (true)", result.Source, StringComparison.Ordinal);
        Assert.Contains(".get_length()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersEnumSwitchWithUnderlyingValues()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal enum OperationKind : byte
            {
                Add = 1,
                Multiply = 3
            }

            internal static class ExistingAlgorithm
            {
                public static int Weight(OperationKind operation)
                {
                    switch (operation)
                    {
                        case OperationKind.Add:
                            return 2;
                        case OperationKind.Multiply:
                            return 4;
                        default:
                            return 0;
                    }
                }
            }

            [TranspileToCUDA]
            internal static unsafe class EnumAdapter
            {
                [CudaGlobal]
                private static void Run(byte operation, int* output)
                {
                    output[0] = ExistingAlgorithm.Weight((OperationKind)operation);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("switch (operation)", result.Source, StringComparison.Ordinal);
        Assert.Contains("case 1:", result.Source, StringComparison.Ordinal);
        Assert.Contains("case 3:", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileDiscoversOrdinaryStructureAndExpressionBody()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Point
            {
                public double X;
                public double Y;
            }

            internal static class ExistingAlgorithm
            {
                public static double LengthSquared(Point value) =>
                    value.X * value.X + value.Y * value.Y;
            }

            [TranspileToCUDA]
            internal static unsafe class StructureAdapter
            {
                [CudaGlobal]
                private static void Run(Point* values, double* output)
                {
                    output[0] = ExistingAlgorithm.LengthSquared(values[0]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("struct Point", result.Source, StringComparison.Ordinal);
        Assert.Contains("double X;", result.Source, StringComparison.Ordinal);
        Assert.Contains("double Y;", result.Source, StringComparison.Ordinal);
        Assert.Contains("ExistingAlgorithm_LengthSquared_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersReadOnlyStructureInstanceMethod()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Point
            {
                public double X;
                public double Y;

                public readonly double LengthSquared() => X * X + Y * Y;
            }

            [TranspileToCUDA]
            internal static unsafe class StructureAdapter
            {
                [CudaGlobal]
                private static void Run(Point* values, double* output)
                {
                    output[0] = values[0].LengthSquared();
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("const Point* csharp2cuda_this", result.Source, StringComparison.Ordinal);
        Assert.Contains("LengthSquared_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSpecializesClosedGenericMethodConstructions()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static T Select<T>(bool selectLeft, T left, T right)
                    where T : unmanaged => selectLeft ? left : right;
            }

            [TranspileToCUDA]
            internal static unsafe class GenericAdapter
            {
                [CudaGlobal]
                private static void Run(int* integers, double* doubles)
                {
                    integers[0] = ExistingAlgorithm.Select(true, integers[1], integers[2]);
                    doubles[0] = ExistingAlgorithm.Select(false, doubles[1], doubles[2]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int cs2cuda_global_namespace_ExistingAlgorithm_Select_", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ double cs2cuda_global_namespace_ExistingAlgorithm_Select_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("<T>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSpecializesClosedGenericStructure()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Pair<T> where T : unmanaged
            {
                public T First;
                public T Second;

                public readonly T Select(bool first) => first ? First : Second;
            }

            [TranspileToCUDA]
            internal static unsafe class GenericStructureAdapter
            {
                [CudaGlobal]
                private static void Run(Pair<int>* values, int* output)
                {
                    output[0] = values[0].Select(true);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("struct cs2cuda_global_namespace_Pair_", result.Source, StringComparison.Ordinal);
        Assert.Contains("int First;", result.Source, StringComparison.Ordinal);
        Assert.Contains("int Second;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Pair<T>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesExactRuntimeSymbolsInsteadOfLookalikeNames()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class MathLookalike
            {
                public static double Abs(double value) => value < 0.0 ? -value : value;
            }

            [TranspileToCUDA]
            internal static unsafe class ExactSymbolAdapter
            {
                [CudaGlobal]
                private static void Run(double* input, double* output)
                {
                    output[0] = MathLookalike.Abs(input[0]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("MathLookalike_Abs_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("fabs(", result.Source, StringComparison.Ordinal);
    }

    private const string TranspileMapsExactFrameworkMathAndBitSymbolsSource1 = """
            using System;
            using System.Numerics;
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static double Scalar(double value)
                {
                    return Math.Floor(value) + Math.PI +
                        Math.Max(value, double.NegativeZero);
                }

                public static float Scalar32(float value)
                {
                    return MathF.Sqrt(value) + MathF.Min(value, float.PositiveInfinity);
                }

                public static uint Bits(uint value, int count)
                {
                    return BitOperations.RotateLeft(value, count) +
                        (uint)BitOperations.PopCount(value);
                }
            }

            [TranspileToCUDA]
            internal static class FrameworkAdapter
            {
                [CudaDevice]
                private static double Scalar(double value) => ExistingAlgorithm.Scalar(value);

                [CudaDevice]
                private static float Scalar32(float value) => ExistingAlgorithm.Scalar32(value);

                [CudaDevice]
                private static uint Bits(uint value, int count) => ExistingAlgorithm.Bits(value, count);
            }
            """;

    [Fact]
    public void TranspileMapsExactFrameworkMathAndBitSymbols()
    {
        const string source = TranspileMapsExactFrameworkMathAndBitSymbolsSource1;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        string[] mappings =
        [
            "floor(",
            "csharp2cuda_f64_maximum(",
            "sqrtf(",
            "csharp2cuda_f32_minimum(",
            "csharp2cuda_u32_rotate_left(",
            "__popc("
        ];
        foreach (var mapping in mappings)
            Assert.Contains(mapping, result.Source, StringComparison.Ordinal);
        Assert.Contains("0x8000000000000000ull", result.Source, StringComparison.Ordinal);
        Assert.Contains("0x7f800000u", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("int[] values")]
    [InlineData("System.Span<int> values")]
    [InlineData("ref int value")]
    [InlineData("out int value")]
    [InlineData("in int value")]
    public void TranspileRejectsManagedOrByReferenceKernelParameters(string parameter)
    {
        ArgumentNullException.ThrowIfNull(parameter);
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class InvalidKernelAbi
            {
                [CudaGlobal]
                private static void Run({{parameter}})
                {
                    {{(parameter.StartsWith("out ", StringComparison.Ordinal) ? "value = 0;" : string.Empty)}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA028", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("object value = new object();")]
    [InlineData("object value = 1;")]
    public void TranspileRejectsManagedAllocationAndObjectStorage(string statement)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class ManagedAllocationAdapter
            {
                [CudaDevice]
                private static void Run()
                {
                    {{statement}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA030", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileLowersRefInOutAndOptionalArguments()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int Update(in int input, ref int state, out int doubled, int scale = 2)
                {
                    state += input;
                    doubled = state * scale;
                    return state;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ByReferenceAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, int* output)
                {
                    int state = 1;
                    int doubled;
                    int value = ExistingAlgorithm.Update(in input[0], ref state, out doubled);
                    output[0] = value + doubled;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("const int* input", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* state", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* doubled", result.Source, StringComparison.Ordinal);
        Assert.Contains(", 2)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersOrdinaryExtensionMethod()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingExtensions
            {
                public static int Twice(this int value) => value * 2;
            }

            [TranspileToCUDA]
            internal static unsafe class ExtensionAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, int* output)
                {
                    output[0] = input[0].Twice();
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("ExistingExtensions_Twice_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersDoLoopAndSwitchExpression()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal enum Sign : byte
            {
                Negative,
                Zero,
                Positive
            }

            internal static class ExistingAlgorithm
            {
                public static int Accumulate(int count, Sign sign)
                {
                    int index = 0;
                    int sum = 0;
                    do
                    {
                        index++;
                        if ((index & 1) == 0)
                            continue;
                        sum += index;
                    }
                    while (index < count);

                    return sign switch
                    {
                        Sign.Negative => -sum,
                        Sign.Zero => 0,
                        _ => sum
                    };
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ControlFlowAdapter
            {
                [CudaGlobal]
                private static void Run(int count, byte sign, int* output)
                {
                    output[0] = ExistingAlgorithm.Accumulate(count, (Sign)sign);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_do_continue_", result.Source, StringComparison.Ordinal);
        Assert.Contains("switch (", result.Source, StringComparison.Ordinal);
        Assert.Contains("case 0:", result.Source, StringComparison.Ordinal);
        Assert.Contains("default:", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersNoncapturingLocalFunction()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int Score(int value)
                {
                    int Double(int item) => item * 2;
                    return Double(value) + 1;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class LocalFunctionAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, int* output)
                {
                    output[0] = ExistingAlgorithm.Score(input[0]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("Double_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersStructureConstructor()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Point
            {
                public int X;
                public int Y;

                public Point(int x, int y)
                {
                    X = x;
                    Y = y;
                }

                public readonly int Sum() => X + Y;
            }

            internal static class ExistingAlgorithm
            {
                public static int Add(int left, int right)
                {
                    Point point = new Point(left, right);
                    return point.Sum();
                }
            }

            [TranspileToCUDA]
            internal static unsafe class ConstructorAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, int* output)
                {
                    output[0] = ExistingAlgorithm.Add(input[0], input[1]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_constructed", result.Source, StringComparison.Ordinal);
        Assert.Contains("Point_ctor_", result.Source, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersInternalStructureAutoProperty()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Counter
            {
                public int Value { get; set; }

                public Counter(int value)
                {
                    Value = value;
                }

                public void Increment() => Value++;
            }

            internal static class ExistingAlgorithm
            {
                public static int Count(int value)
                {
                    Counter counter = new Counter(value);
                    counter.Increment();
                    return counter.Value;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class PropertyAdapter
            {
                [CudaGlobal]
                private static void Run(int value, int* output)
                {
                    output[0] = ExistingAlgorithm.Count(value);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("int Value;", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_constructed", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsAutoPropertyAcrossKernelAbi()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Counter
            {
                public int Value { get; set; }
            }

            [TranspileToCUDA]
            internal static unsafe class PropertyAbiAdapter
            {
                [CudaGlobal]
                private static void Run(Counter* values)
                {
                    values[0].Value++;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA032", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileLowersSourceDefinedStructureProperty()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Counter
            {
                private int value;

                public int Value
                {
                    readonly get => value + 1;
                    set => this.value = value - 1;
                }
            }

            internal static class ExistingAlgorithm
            {
                public static int Normalize(int value)
                {
                    Counter counter = default;
                    counter.Value = value;
                    return counter.Value;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class SourcePropertyAdapter
            {
                [CudaGlobal]
                private static void Run(int value, int* output)
                {
                    output[0] = ExistingAlgorithm.Normalize(value);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("get_Value", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Value", result.Source, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersSourceDefinedStructureIndexer()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Pair
            {
                private int first;
                private int second;

                public int this[int index]
                {
                    readonly get => index == 0 ? first : second;
                    set
                    {
                        if (index == 0)
                            first = value;
                        else
                            second = value;
                    }
                }
            }

            internal static class ExistingAlgorithm
            {
                public static int Select(int left, int right)
                {
                    Pair pair = default;
                    pair[0] = left;
                    pair[1] = right;
                    return pair[1];
                }
            }

            [TranspileToCUDA]
            internal static unsafe class SourceIndexerAdapter
            {
                [CudaGlobal]
                private static void Run(int* input, int* output)
                {
                    output[0] = ExistingAlgorithm.Select(input[0], input[1]);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("get_Item", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Item", result.Source, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersSourceDefinedPropertyMutations()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Counter
            {
                private short value;

                public short Value
                {
                    readonly get => value;
                    set => this.value = value;
                }
            }

            internal static class ExistingAlgorithm
            {
                public static short Update(short value, short amount)
                {
                    Counter counter = default;
                    counter.Value = value;
                    counter.Value += amount;
                    return counter.Value++;
                }
            }

            [TranspileToCUDA]
            internal static class PropertyAdapter
            {
                [CudaDevice]
                private static short Update(short value, short amount) =>
                    ExistingAlgorithm.Update(value, amount);
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("get_Value", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Value", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("csharp2cuda_i16_from_bits", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i16_post_increment", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileEmitsSequentialKernelAbiLayoutChecks()
    {
        const string source = """
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [StructLayout(LayoutKind.Sequential, Pack = 4)]
            internal struct Entry
            {
                public byte Kind;
                public int Value;
            }

            [TranspileToCUDA]
            internal static unsafe class LayoutAdapter
            {
                [CudaGlobal]
                private static void Run(Entry* entries, int* output)
                {
                    output[0] = entries[0].Value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("#pragma pack(push, 4)", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(sizeof(Entry) == 8", result.Source, StringComparison.Ordinal);
        Assert.Contains("CSHARP2CUDA_OFFSETOF(Entry, Kind) == 0", result.Source, StringComparison.Ordinal);
        Assert.Contains("CSHARP2CUDA_OFFSETOF(Entry, Value) == 4", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileEmitsAlignedExplicitKernelAbiStorage()
    {
        const string source = """
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [StructLayout(LayoutKind.Explicit, Size = 8)]
            internal struct Bits
            {
                [FieldOffset(0)] public int Integer;
                [FieldOffset(0)] public float Single;
                [FieldOffset(4)] public short Tail;
            }

            [TranspileToCUDA]
            internal static unsafe class LayoutAdapter
            {
                [CudaGlobal]
                private static void Run(Bits* values, int* output)
                {
                    values[0].Single = 1.0f;
                    output[0] = values[0].Integer + values[0].Tail;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("struct alignas(4) Bits", result.Source, StringComparison.Ordinal);
        Assert.Contains("unsigned char csharp2cuda_storage[8];", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(sizeof(Bits) == 8", result.Source, StringComparison.Ordinal);
        Assert.Contains("+ 4)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("float Single;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsUnalignedExplicitKernelAbiField()
    {
        const string source = """
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [StructLayout(LayoutKind.Explicit)]
            internal struct InvalidEntry
            {
                [FieldOffset(1)] public int Value;
            }

            [TranspileToCUDA]
            internal static unsafe class LayoutAdapter
            {
                [CudaGlobal]
                private static void Run(InvalidEntry* values)
                {
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, "CS2CUDA032", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileValidatesNestedKernelAbiLayouts()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            internal struct Inner
            {
                public short Value;
            }

            internal struct Outer
            {
                public byte Kind;
                public Inner Nested;
            }

            [TranspileToCUDA]
            internal static unsafe class LayoutAdapter
            {
                [CudaGlobal]
                private static void Run(Outer* values, short* output)
                {
                    output[0] = values[0].Nested.Value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("static_assert(sizeof(Inner) == 2", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(sizeof(Outer) == 4", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesNarrowSignedIntegralConversions()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class NumericAdapter
            {
                [CudaDevice]
                private static sbyte ToSByte(long value) => (sbyte)value;

                [CudaDevice]
                private static short ToInt16(ulong value) => (short)value;

                [CudaDevice]
                private static char ToChar(int value) => (char)value;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_i8_from_bits", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i16_from_bits", result.Source, StringComparison.Ordinal);
        Assert.Contains("((unsigned short)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesFloatingToIntegralConversionBoundaries()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class NumericAdapter
            {
                [CudaDevice]
                private static int ToInt32(double value) => (int)value;

                [CudaDevice]
                private static uint ToUInt32(double value) => (uint)value;

                [CudaDevice]
                private static long ToInt64(double value) => (long)value;

                [CudaDevice]
                private static ulong ToUInt64(double value) => (ulong)value;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        string[] helpers =
        [
            "csharp2cuda_f64_to_i32",
            "csharp2cuda_f64_to_u32",
            "csharp2cuda_f64_to_i64",
            "csharp2cuda_f64_to_u64"
        ];
        foreach (var helper in helpers)
            Assert.Contains(helper, result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesLogicalRightShiftForSignedValues()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class NumericAdapter
            {
                [CudaDevice]
                private static int ShiftInt32(int value, int count) => value >>> count;

                [CudaDevice]
                private static long ShiftInt64(long value, int count) => value >>> count;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_i32_ushr", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_ushr", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesNoncontractingFloatingArithmetic()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class NumericAdapter
            {
                [CudaDevice]
                private static double DoubleValue(double left, double right) =>
                    ((left + right) * left - right) / left % right;

                [CudaDevice]
                private static float SingleValue(float left, float right) =>
                    ((left + right) * left - right) / left % right;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        string[] intrinsics =
        [
            "__dadd_rn", "__dsub_rn", "__dmul_rn", "__ddiv_rn", "fmod",
            "__fadd_rn", "__fsub_rn", "__fmul_rn", "__fdiv_rn", "fmodf"
        ];
        foreach (var intrinsic in intrinsics)
            Assert.Contains(intrinsic, result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesNarrowIntegralMutation()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class NumericAdapter
            {
                [CudaDevice]
                private static short Update(short value, short amount)
                {
                    value += amount;
                    value++;
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_i16_from_bits", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i16_post_increment", result.Source, StringComparison.Ordinal);
    }

    private const string PointerMemberStructs = """
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;

        [StructLayout(LayoutKind.Explicit, Size = 8)]
        public struct ArrowInnerExplicit
        {
            [FieldOffset(0)] public int A;
            [FieldOffset(4)] public int B;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct ArrowInnerSequential
        {
            public int A;
            public int B;
        }

        [StructLayout(LayoutKind.Explicit, Size = 64)]
        public unsafe struct ArrowExplicit
        {
            [FieldOffset(0)] public int A;
            [FieldOffset(4)] public int B;
            [FieldOffset(8)] public long C;
            [FieldOffset(16)] public int D;
            [FieldOffset(24)] public ArrowInnerExplicit In;
            [FieldOffset(32)] public ArrowInnerSequential InS;
            [FieldOffset(56)] public ArrowExplicit* Next;
            // @MEMBERS@
        }

        [StructLayout(LayoutKind.Sequential)]
        public unsafe struct ArrowSequential
        {
            public int A;
            public int B;
            public long C;
            public int D;
            public int Pad;
            public ArrowInnerExplicit In;
            public ArrowInnerSequential InS;
            public long Pad2;
            public long Pad3;
            public ArrowSequential* Next;
            // @MEMBERS@
        }
        """;

    // Each body runs with p = the middle one of three records b[0..2] in global memory, x = the input and r = the result; guard locals g0, g1 sit next to p.
    private static readonly (string Name, string Body)[] PointerMemberCases =
    [
        ("write_offset0", "p->A = x * 3 + 1;"),
        ("write_offset4", "p->B = x - 7;"),
        ("write_offset8", "p->C = x * 100003L + 5;"),
        ("write_offset16", "p->D = x + 9;"),
        ("read_all", "r = M(M(M(M(0, p->A), p->B), p->C), p->D);"),
        ("compound", "p->A += x; p->C += 5; p->D -= 3; p->B <<= 1;"),
        ("incdec", "p->A++; --p->B; p->C++; p->D--;"),
        ("assignment_value", "r = M(r, p->A++); r = M(r, p->B = x); r = M(r, p->A += 2); r = M(r, ++p->C);"),
        ("ref_local", "ref int a = ref p->A; a = x; ref long c = ref p->C; c = x + 5L; ref int d = ref p->D; d += 3;"),
        ("ref_argument", "Set(ref p->A, x); SetLong(ref p->C, x + 5L); r = M(r, Get(ref p->B));"),
        ("address_of", "int* q = &p->A; *q = x; long* qc = &p->C; *qc = x + 5L; r = M(r, p->D);"),
        ("pointer_arithmetic", "(p + 1)->A = x; (p + 1)->C = x + 3L; (b + 0)->D = x + 4; r = M(r, (b + 0)->D); r = M(r, (p + 1)->A);"),
        ("inner_explicit", "p->In.A = x; p->In.B = x + 1; r = M(r, p->In.B); p->In.A += 2;"),
        ("inner_sequential", "p->InS.A = x; p->InS.B = x + 1; r = M(r, p->InS.B); p->InS.A += 2;"),
                ("call_result", "At(b, 1)->C = x; r = M(r, At(b, 1)->C); At(b, 2)->D = x;"),
        ("order_call", "r = M(r, p->A + Change(p)); r = M(r, p->C + ChangeLong(p));"),
        ("order_postinc", "r = M(r, p->A + p->A++); r = M(r, p->C + p->C++); r = M(r, p->A - --p->A);"),
        ("evaluate_pointer_once", "@T@* q = b; Advance(ref q)->A += x; r = M(r, q->D); r = M(r, Advance(ref q)->A++); r = M(r, q->D); Advance(ref q)->C = x;"),
        ("pointer_field_chain", "p->Next = b + 2; p->Next->A = x; p->Next->C = x + 5L; r = M(r, p->Next->D); b[2].Next = b; p->Next->Next->B = x; r = M(r, p->Next->Next->B);"),
        ("pointer_in_sequential_struct", "HolderS_@T@ held; held.Ptr = p; held.Ptr->A = x; held.Ptr->C = x + 5L; r = M(r, held.Ptr->D); held.Ptr->C += 2;"),
        ("pointer_in_explicit_struct", "HolderX_@T@ held; held.Ptr = p; held.Ptr->A = x; held.Ptr->C = x + 5L; r = M(r, held.Ptr->D); held.Ptr->C += 2;"),
        ("pointer_in_array_element", "HolderS_@T@* a = stackalloc HolderS_@T@[2]; a[1].Ptr = p; a[1].Ptr->A = x; a[1].Ptr->C = x + 5L; r = M(r, a[1].Ptr->D); HolderX_@T@* c = stackalloc HolderX_@T@[2]; c[1].Ptr = b; c[1].Ptr->B = x; r = M(r, c[1].Ptr->B);"),
        ("star_control", "(*p).A = x; (*p).C = x + 5L; r = M(r, (*p).D);"),
        ("index_control", "p[0].A = x; p[0].C = x + 5L; p[1].D = x + 6; r = M(r, p[-1].B);"),
        ("ref_struct_control", "ref @T@ rr = ref *p; rr.A = x; rr.C = x + 5L;"),
    ];

    private static readonly (string Name, string Body)[] PointerPropertyCases =
    [
        ("property_arrow", "p->Prop = x; r = M(r, p->Prop); p->Prop += 3; p->Prop++; r = M(r, p->Prop);"),
        ("property_call_result", "At(b, 2)->Prop = x; r = M(r, At(b, 2)->Prop);"),
        ("property_star_control", "(*p).Prop = x; r = M(r, (*p).Prop); (*p).Prop += 3; (*p).Prop++;"),
        ("property_index_control", "p[1].Prop = x; r = M(r, p[1].Prop); p[1].Prop += 3; b[0].Prop++;"),
        ("property_evaluate_pointer_once", "@T@* q = b; Advance(ref q)->Prop += 3; r = M(r, q->D); r = M(r, Advance(ref q)->Prop++); r = M(r, q->D);"),
        ("property_ref_control", "ref @T@ rr = ref *p; rr.Prop = x; rr.Prop += 2; r = M(r, rr.Prop);"),
        ("property_uses_properties", "p->Via = x; r = M(r, p->Via); p->Via += 3; r = M(r, p->Via); p->Via++; ++p->Via; r = M(r, p->Via++); r = M(r, p->Via += 2); r = M(r, p->Via = x + 7); r = M(r, p->Via);"),
        ("property_uses_methods", "p->ByMethod = x; r = M(r, p->ByMethod); p->ByMethod += 3; r = M(r, p->ByMethod); p->ByMethod++; ++p->ByMethod; r = M(r, p->ByMethod++); r = M(r, p->ByMethod += 2); r = M(r, p->ByMethod = x + 7); r = M(r, p->ByMethod);"),
        ("property_nested_fields", "p->Nested = x; r = M(r, p->Nested); p->Nested += 3; r = M(r, p->Nested); p->Nested++; ++p->Nested; r = M(r, p->Nested++); r = M(r, p->Nested += 2); r = M(r, p->Nested = x + 7); r = M(r, p->Nested);"),
        ("property_nested_properties", "p->Deep = x; r = M(r, p->Deep); p->Deep += 3; r = M(r, p->Deep); p->Deep++; ++p->Deep; r = M(r, p->Deep++); r = M(r, p->Deep += 2); r = M(r, p->Deep = x + 7); r = M(r, p->Deep);"),
        ("property_of_nested_struct", "p->In.P = x; r = M(r, p->In.P); p->In.P += 3; p->In.P++; p->InS.P = x + 1; r = M(r, p->InS.P); p->InS.P += 5; p->InS.P++;"),
        ("property_uses_methods_once", "@T@* q = b; Advance(ref q)->ByMethod += 3; r = M(r, q->D); r = M(r, Advance(ref q)->Via++); r = M(r, q->D);"),
    ];

    private static readonly (string Name, string Body)[] PointerMethodCases =
    [
        ("method_star_control", "(*p).Bump(x); r = M(r, (*p).Sum()); b[2].Bump(x); r = M(r, b[0].Sum());"),
        ("method_sets_own_members", "(*p).Renew(x); b[2].Renew(x + 3);"),
        ("constructor", "@T@ v = new @T@(x); p->A = v.A; p->B = v.B; p->C = v.C; p->D = v.D;"),
    ];

    private static readonly (string Name, string Body)[] PointerMethodRefusedCases =
    [
        ("method_arrow", "p->Bump(x); r = M(r, p->Sum());"),
        ("method_call_result", "At(b, 2)->Bump(x);"),
    ];

    private static string PointerMemberMembers((string Name, string Body)[] cases)
    {
        var members = new System.Text.StringBuilder();
        if (cases.Any(static item => item.Body.Contains("Prop", StringComparison.Ordinal) || item.Body.Contains("Renew", StringComparison.Ordinal) ||
            item.Body.Contains("->Via", StringComparison.Ordinal)))
            members.Append("public int Prop { get => A + 1; set => A = value * 2; }");
        if (cases.Any(static item => item.Body.Contains("Renew", StringComparison.Ordinal)))
            members.Append(" public void Renew(int d) { Prop = d; Prop += 1; B = d; this.D = d; }");
        foreach (var (use, member) in new[]
        {
            ("->Via", " public int Via { get => Prop + this.Prop; set { Prop = value; this.Prop += 1; Prop++; } }"),
            ("->ByMethod", " public int ByMethod { get => Total(); set => Store(value); } public int Total() => A + B + D; public void Store(int d) { A = d; this.B = d + 1; D += d; }"),
            ("->Nested", " public int Nested { get => In.A + this.InS.B; set { In.A = value; this.InS.A = value + 1; In.B += 2; this.InS.B++; } }"),
            ("->Deep", " public int Deep { get => In.P + this.InS.P; set { In.P = value; this.In.P += 3; InS.P++; } }"),
        })
        {
            if (cases.Any(item => item.Body.Contains(use, StringComparison.Ordinal)))
                members.Append(member);
        }
        if (cases.Any(static item => item.Body.Contains("Bump", StringComparison.Ordinal)))
            members.Append(" public void Bump(int d) { A += d; B = d; C ^= d; In.A = d; } public int Sum() => A + B + (int)C;");
        return members.ToString();
    }

    private static string PointerMemberStructsFor((string Name, string Body)[] cases)
    {
        var structs = PointerMemberStructs;
        if (cases.Any(static item => item.Body.Contains(".P ", StringComparison.Ordinal) || item.Body.Contains("->Deep", StringComparison.Ordinal)))
        {
            const string property = " public int P { get => A + B; set => A = value; }";
            structs = structs
                .Replace("[FieldOffset(4)] public int B;\n}", "[FieldOffset(4)] public int B;" + property + "\n}", StringComparison.Ordinal)
                .Replace("public int B;\n}\n\n[StructLayout(LayoutKind.Explicit, Size = 64)]", "public int B;" + property + "\n}\n\n[StructLayout(LayoutKind.Explicit, Size = 64)]", StringComparison.Ordinal);
        }
        return structs;
    }

    private static void AppendPointerMemberCases(System.Text.StringBuilder builder, (string Name, string Body)[] cases)
    {
        foreach (var type in new[] { "ArrowExplicit", "ArrowSequential" })
        {
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"    static {type}* At({type}* q, int i) => q + i;\n");
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"    static {type}* Advance(ref {type}* q) {{ {type}* old = q; q = q + 1; return old; }}\n");
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"    static int Change({type}* q) {{ q->A = q->A + 100; return 1; }}\n");
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"    static long ChangeLong({type}* q) {{ q->C = q->C + 100; return 1; }}\n");
            foreach (var (name, body) in cases)
            {
                var text = body.Replace("@T@", type, StringComparison.Ordinal);
                builder.Append(System.Globalization.CultureInfo.InvariantCulture, $$"""
                        public static long Case_{{name}}_{{type}}({{type}}* b, int x)
                        {
                            byte* raw = (byte*)b;
                            for (int k = 0; k < 192; k++) raw[k] = (byte)(k * 31 + x * 7 + 5);
                            for (int j = 0; j < 3; j++) for (int k = 0; k < 8; k++) raw[j * 64 + 56 + k] = 0;
                            {{type}}* p = b + 1;
                            long g0 = 0x1122334455667788L + x;
                            long g1 = 0x0F0E0D0C0B0A0908L - x;
                            long r = 0;
                            {{text}}
                            for (int j = 0; j < 3; j++) for (int k = 0; k < 8; k++) raw[j * 64 + 56 + k] = 0;
                            long h = r;
                            for (int k = 0; k < 192; k++) h = M(h, raw[k]);
                            return M(M(h, g0), g1);
                        }

                        [CudaGlobal(Name = "k_{{name}}_{{type}}")]
                        static void K_{{name}}_{{type}}(int* input, long* output, byte* memory, int n)
                        {
                            int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                            if (i < n) output[i] = Case_{{name}}_{{type}}(({{type}}*)(memory + i * 192), input[i]);
                        }

                    """);
            }
        }
    }

    private static string PointerMemberSource((string Name, string Body)[] cases)
    {
        var members = PointerMemberMembers(cases);
        var constructs = cases.Any(static item => item.Body.Contains("new @T@(", StringComparison.Ordinal));
        var structs = PointerMemberStructsFor(cases);
        var parts = structs.Split("// @MEMBERS@");
        var builder = new System.Text.StringBuilder(parts[0]);
        string[] types = ["ArrowExplicit", "ArrowSequential"];
        for (var index = 0; index < types.Length; index++)
        {
            builder.Append(members);
            if (constructs)
                builder.Append(" public ").Append(types[index]).Append("(int v) { A = v; B = v + 1; C = 2L * v; D = v + 2; }");
            builder.Append(parts[index + 1]);
        }
        foreach (var type in new[] { "ArrowExplicit", "ArrowSequential" })
        {
            if (!cases.Any(static item => item.Body.Contains("Holder", StringComparison.Ordinal)))
                break;
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"\npublic unsafe struct HolderS_{type} {{ public {type}* Ptr; }}\n");
            builder.Append(System.Globalization.CultureInfo.InvariantCulture, $"[StructLayout(LayoutKind.Explicit, Size = 8)] public unsafe struct HolderX_{type} {{ [FieldOffset(0)] public {type}* Ptr; }}\n");
        }
        builder.Append("\n[TranspileToCUDA]\npublic static unsafe class ArrowProbe\n{\n");
        builder.Append("    static long M(long a, long v) => a * 1000003 + v;\n");
        builder.Append("    static void Set(ref int d, int v) { d = v; }\n");
        builder.Append("    static void SetLong(ref long d, long v) { d = v; }\n");
        builder.Append("    static int Get(ref int d) => d;\n");
        AppendPointerMemberCases(builder, cases);
        builder.Append("}\n");
        return builder.ToString();
    }

    [Fact]
    public void TranspileAcceptsEveryPointerMemberForm()
    {
        var result = CudaTestCompiler.Transpile(PointerMemberSource(PointerMemberCases));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void TranspileAcceptsPropertiesThroughPointers()
    {
        var result = CudaTestCompiler.Transpile(PointerMemberSource(PointerPropertyCases));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [Fact]
    public void TranspileRefusesMethodCallsThroughPointersWithDiagnostic()
    {
        var result = CudaTestCompiler.Transpile(PointerMemberSource(PointerMethodRefusedCases));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA005", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("public ref int Number => ref *Target;", "output[0] = p->Number;")]
    [InlineData("public ref int Number => ref *Target;", "output[0] = (long)p->Number;")]
    [InlineData("public ref readonly int Frozen => ref *Target;", "output[0] = p->Frozen;")]
    [InlineData("public ref bool Bit => ref *Flag;", "if (p->Bit) output[0] = 1;")]
    [InlineData("public ref int Number { get { return ref *Target; } }", "output[0] = p->Number;")]
    [InlineData("public ref bool Bit { get => ref *Flag; }", "if (p->Bit) output[0] = 1;")]
    public void TranspileRefusesRefReturningPropertiesThroughPointersWithDiagnostic(string member, string statement)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            public unsafe struct RefHolder
            {
                public int* Target;
                public bool* Flag;
                {{member}}
            }

            [TranspileToCUDA]
            public static unsafe class RefPropertyProbe
            {
                [CudaGlobal(Name = "k")]
                static void K(RefHolder* p, long* output) { {{statement}} }
            }
            """);

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Contains(result.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA005", StringComparison.Ordinal));
    }

    [CudaFact]
    public void CudaPointerMemberAccessMatchesCSharp() => AssertPointerMembersMatchCSharp(PointerMemberCases);

    [CudaFact]
    public void CudaPropertiesThroughPointersMatchCSharp() => AssertPointerMembersMatchCSharp(PointerPropertyCases);

    [CudaFact]
    public void CudaMethodCallsOnDereferencedPointersMatchCSharp() => AssertPointerMembersMatchCSharp(PointerMethodCases);

    private static unsafe long InvokeOnRecords(System.Reflection.MethodInfo method, Type recordPointer, int x)
    {
        var records = new byte[192];
        fixed (byte* memory = records)
            return (long)method.Invoke(null, [System.Reflection.Pointer.Box(memory, recordPointer), x])!;
    }

    private static void AssertPointerMembersMatchCSharp((string Name, string Body)[] cases)
    {
        int[] inputs = [0, 1, 2, 3, -1, 100, 12345, -70000];
        var source = PointerMemberSource(cases);
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var image = new MemoryStream();
        var emit = compilation.Emit(image);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics));
        var probe = System.Reflection.Assembly.Load(image.ToArray()).GetType("ArrowProbe")!;
        var result = CudaTestCompiler.Transpile(compilation);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var input = runtime.Allocate<int>(inputs);
        var output = runtime.Allocate<long>(new long[inputs.Length]);
        var memory = runtime.Allocate<byte>(new byte[inputs.Length * 192]);
        var failures = new List<string>();
        try
        {
            foreach (var type in new[] { "ArrowExplicit", "ArrowSequential" })
            {
                foreach (var (name, _) in cases)
                {
                    var method = probe.GetMethod($"Case_{name}_{type}")!;
                    var recordPointer = probe.Assembly.GetType(type)!.MakePointerType();
                    var expected = inputs.Select(x => InvokeOnRecords(method, recordPointer, x)).ToArray();
                    runtime.Launch($"k_{name}_{type}", 1, (uint)inputs.Length, 0, input, output, memory, (ulong)inputs.Length);
                    var actual = runtime.Read<long>(output, inputs.Length);
                    if (!expected.AsSpan().SequenceEqual(actual))
                        failures.Add($"{name} {type}: C# {string.Join(",", expected)} GPU {string.Join(",", actual)}");
                }
            }
        }
        finally
        {
            runtime.Free(memory);
            runtime.Free(output);
            runtime.Free(input);
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private const string ThisProp = "public int Prop { get => A + 1; set => A = value * 2; }";
    private const string Counting = "public int Counting { get { A += 1; return A; } }";
    private const string Bumping = "public void Bump(int d) { A += d; B = d; }";

    // Each case is one module: Members go into both structs, Helpers into the class, Top beside it. @T@ is the struct type.
    // Cases named copy_* are the ones where C# works on a copy, so the original must not change.
    private static readonly (string Name, string Members, string Top, string Helpers, string Body)[] StructInstanceCases =
    [
        ("this_property", ThisProp + " public void W(int d) { Prop = d; this.Prop += 1; Prop++; ++this.Prop; }", "", "",
            "(*p).W(x); b[2].W(x + 1);"),
        ("this_calls_this", "public void One(int d) { A = d; B = d + 1; } public void Two(int d) { this.One(d); One(d + this.B); }", "", "",
            "(*p).Two(x);"),
        ("this_inner_field", "public void W(int d) { In.A = d; this.In.B = d + 1; In.A += 2; this.In.B++; A += d; B++; this.C += d; }", "", "",
            "(*p).W(x);"),
        ("this_inner_method", "public void W(int d) { In.Set(d); this.InS.A = d; this.In.Set(d + 1); }", "", "",
            "(*p).W(x);"),
        ("constructor_members", ThisProp + " public @T@(int v) { this = default; Prop = v; this.Prop += 1; In.A = v; C = v; D = 0; this.D++; }", "", "",
            "@T@ n = new @T@(x); p->A = n.A; p->C = n.C; p->D = n.D; p->In.A = n.In.A;"),
        ("ref_return_call", ThisProp, "", "static ref @T@ R(@T@* q) => ref *q;",
            "R(p).Prop = x; R(p).Prop += 3; R(b + 2).Prop++;"),
        ("ref_return_property", ThisProp + " public ref @T@ Following => ref *Next;", "", "",
            "p->Next = b + 2; (*p).Following.Prop = x; p[0].Following.Prop += 3;"),
        ("ref_conditional", ThisProp, "", "",
            "(x > 0 ? ref b[0] : ref b[2]).Prop = x;"),
        ("ref_parameter", ThisProp, "", "static void S(ref @T@ t, int d) { t.Prop = d; t.Prop += 1; }",
            "S(ref *p, x);"),
        ("span_element", ThisProp, "", "",
            "Span<@T@> s = new Span<@T@>(b, 3); s[1].Prop = x; s[2].Prop += 2; s[0].Prop++;"),
        ("auto_property", "// AUTO public void W(int d) { Auto = d; this.Auto += 1; }", "", "",
            "p->Auto = x; r = M(r, p->Auto); (*p).Auto += 2; p->Auto++; (*p).W(x + 5); r = M(r, (*p).Auto);"),
        ("copy_call_result", Counting, "", "static @T@ Read(@T@* q) => *q;",
            "r = M(r, Read(p).Counting); r = M(r, p->A);"),
        ("copy_property_value", Counting + " public @T@ Value => *Next;", "", "",
            "p->Next = b + 2; r = M(r, (*p).Value.Counting); r = M(r, b[2].A);"),
        ("copy_readonly_field_getter", Counting, "public struct Box_@T@ { public readonly @T@ R; public Box_@T@(@T@ r) { R = r; } }", "",
            "Box_@T@ box = new Box_@T@(*p); r = M(r, box.R.Counting); r = M(r, box.R.A);"),
        ("copy_readonly_field_method", Bumping, "public struct Box_@T@ { public readonly @T@ R; public Box_@T@(@T@ r) { R = r; } }", "",
            "Box_@T@ box = new Box_@T@(*p); box.R.Bump(x); r = M(r, box.R.A);"),
        ("ref_return_method", Bumping, "", "static ref @T@ R(@T@* q) => ref *q;",
            "R(p).Bump(x); r = M(r, p->A);"),
        ("copy_ref_readonly_return_getter", Counting, "", "static ref readonly @T@ Ro(@T@* q) => ref *q;",
            "r = M(r, Ro(p).Counting); r = M(r, p->A);"),
        ("copy_ref_readonly_return_method", Bumping, "", "static ref readonly @T@ Ro(@T@* q) => ref *q;",
            "Ro(p).Bump(x); r = M(r, p->A);"),
        ("copy_in_getter", Counting, "", "static int G(in @T@ t) => t.Counting;",
            "r = M(r, G(in *p)); r = M(r, p->A);"),
        ("copy_in_method", Bumping, "", "static void H(in @T@ t, int d) => t.Bump(d);",
            "H(in *p, x);"),
        ("copy_ref_readonly_getter", Counting, "", "",
            "ref readonly @T@ rr = ref *p; r = M(r, rr.Counting); r = M(r, p->A);"),
        ("copy_ref_readonly_method", Bumping, "", "",
            "ref readonly @T@ rr = ref *p; rr.Bump(x);"),
        ("copy_foreach_getter", Counting, "", "",
            "foreach (@T@ item in new Span<@T@>(b, 3)) r = M(r, item.Counting); r = M(r, p->A);"),
        ("copy_foreach_method", Bumping, "", "",
            "foreach (@T@ item in new Span<@T@>(b, 3)) item.Bump(x);"),
        // Shows what C# itself does with a method that writes, called on a foreach variable.
        ("foreach_call_then_read", Bumping, "", "",
            "foreach (@T@ item in new Span<@T@>(b, 3)) { item.Bump(x); r = M(r, item.A); }"),
        ("copy_readonly_member", Counting + " public readonly int Peek() => Counting;", "", "",
            "r = M(r, (*p).Peek()); r = M(r, p->A);"),
    ];

    private const string StructInstanceCase = """
                    public static long Case_{{type}}({{type}}* b, int x)
                    {
                        byte* raw = (byte*)b;
                        for (int k = 0; k < 192; k++) raw[k] = (byte)(k * 31 + x * 7 + 5);
                        for (int j = 0; j < 3; j++) for (int k = 0; k < 8; k++) raw[j * 64 + 56 + k] = 0;
                        {{type}}* p = b + 1;
                        long r = 0;
                        {{body}}
                        for (int j = 0; j < 3; j++) for (int k = 0; k < 8; k++) raw[j * 64 + 56 + k] = 0;
                        long h = r;
                        for (int k = 0; k < 192; k++) h = M(h, raw[k]);
                        return h;
                    }

                    [CudaGlobal(Name = "k_{{type}}")]
                    static void K_{{type}}(int* input, long* output, byte* memory, int n)
                    {
                        int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                        if (i < n) output[i] = Case_{{type}}(({{type}}*)(memory + i * 192), input[i]);
                    }

                """;

    private static string StructInstanceSource((string Name, string Members, string Top, string Helpers, string Body) item)
    {
        string[] types = ["ArrowExplicit", "ArrowSequential"];
        var structs = PointerMemberStructs;
        if (item.Members.Contains("In.Set", StringComparison.Ordinal))
        {
            const string innerField = "[FieldOffset(4)] public int B;";
            var inner = structs.IndexOf(innerField, StringComparison.Ordinal) + innerField.Length;
            structs = structs.Insert(inner, " public void Set(int v) { A = v; }");
        }
        var members = item.Members;
        var parts = structs.Split("// @MEMBERS@");
        var builder = new System.Text.StringBuilder(parts[0]);
        for (var index = 0; index < types.Length; index++)
        {
            var own = members.Replace("@T@", types[index], StringComparison.Ordinal);
            var rest = parts[index + 1];
            if (own.StartsWith("// AUTO", StringComparison.Ordinal))
            {
                // Explicit layout gets an ordinary property over a field; the sequential struct gets a real auto-property.
                own = own["// AUTO".Length..];
                own = (index == 0 ? "public long Auto { get => C; set => C = value; } " : "public long Auto { get; set; } ") + own;
            }
            builder.Append(own).Append(rest);
        }
        // The auto-property is the last member of the sequential struct, so it takes the eight bytes freed here.
        var source = "using System;\n" + builder.ToString();
        if (members.StartsWith("// AUTO", StringComparison.Ordinal))
            source = source.Replace("public long Pad3;", string.Empty, StringComparison.Ordinal);
        builder = new System.Text.StringBuilder(source);
        foreach (var type in types)
            builder.Append('\n').Append(item.Top.Replace("@T@", type, StringComparison.Ordinal));
        builder.Append("\n[TranspileToCUDA]\npublic static unsafe class ArrowProbe\n{\n");
        builder.Append("    static long M(long a, long v) => a * 1000003 + v;\n");
        foreach (var type in types)
        {
            builder.Append("    ").Append(item.Helpers.Replace("@T@", type, StringComparison.Ordinal)).Append('\n');
            builder.Append(StructInstanceCase
                .Replace("{{type}}", type, StringComparison.Ordinal)
                .Replace("{{body}}", item.Body.Replace("@T@", type, StringComparison.Ordinal), StringComparison.Ordinal));
        }
        builder.Append("}\n");
        return builder.ToString();
    }

    [CudaFact]
    public void CudaStructInstanceKindsMatchCSharp()
    {
        int[] inputs = [0, 1, 2, 3, -1, 100, 12345, -70000];
        var failures = new List<string>();
        foreach (var item in StructInstanceCases)
        {
            var compilation = CudaTestCompiler.CreateCompilation(StructInstanceSource(item));
            using var image = new MemoryStream();
            var emit = compilation.Emit(image);
            if (!emit.Success)
            {
                failures.Add($"{item.Name} C#-ERROR {FormatDiagnostics(emit.Diagnostics)}");
                continue;
            }
            var probe = System.Reflection.Assembly.Load(image.ToArray()).GetType("ArrowProbe")!;
            var result = CudaTestCompiler.Transpile(compilation);
            if (!result.Succeeded)
            {
                failures.Add($"{item.Name} REFUSED {result.Diagnostics.FirstOrDefault(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)}");
                continue;
            }
            try
            {
                using var runtime = CudaTestRuntime.Create(result.Source);
                var input = runtime.Allocate<int>(inputs);
                var output = runtime.Allocate<long>(new long[inputs.Length]);
                var memory = runtime.Allocate<byte>(new byte[inputs.Length * 192]);
                foreach (var type in new[] { "ArrowExplicit", "ArrowSequential" })
                {
                    var method = probe.GetMethod($"Case_{type}")!;
                    var recordPointer = probe.Assembly.GetType(type)!.MakePointerType();
                    var expected = inputs.Select(x => InvokeOnRecords(method, recordPointer, x)).ToArray();
                    runtime.Launch($"k_{type}", 1, (uint)inputs.Length, 0, input, output, memory, (ulong)inputs.Length);
                    var actual = runtime.Read<long>(output, inputs.Length);
                    if (!expected.AsSpan().SequenceEqual(actual))
                        failures.Add($"{item.Name} {type}: C# {string.Join(",", expected)} GPU {string.Join(",", actual)}");
                }
                runtime.Free(memory);
                runtime.Free(output);
                runtime.Free(input);
            }
            catch (InvalidOperationException exception)
            {
                failures.Add($"{item.Name} NVRTC {exception.Message.Split('\n')[0]}");
            }
        }

        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
