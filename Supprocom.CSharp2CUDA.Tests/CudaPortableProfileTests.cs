using Microsoft.CodeAnalysis;
using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaPortableProfileTests
{
    // Translations/CudaPortableProfileTests.txt holds the C# of the translated cases and the CUDA they must produce.
    private const string Pairs = nameof(CudaPortableProfileTests);

    [Fact]
    public void TranspileFollowsOrdinaryArrayAlgorithm()
    {
        var cuda = Translate(Module("""
            [CudaGlobal(Name = "sum_values")]
            private static void Run(double* values, int count, double* output)
            {
                if (blockIdx.x == 0 && threadIdx.x == 0)
                    output[0] = ExistingAlgorithm.Sum(new ReadOnlySpan<double>(values, count));
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static double Sum(ReadOnlySpan<double> values)
                {
                    double result = 0.0;
                    for (int index = 0; index < values.Length; index++)
                        result += values[index];
                    return result;
                }
            }
            """, "using static Supprocom.CSharp2CUDA.Functions.CudaCalls;"));
        AssertContains(cuda,
            "struct csharp2cuda_readonly_array_view",
            ".get_length()",
            "csharp2cuda_readonly_array_view<double>((double*)(((void*)(values))), count)",
            "ExistingAlgorithm_Sum_");
    }

    [Fact]
    public void TranspileRejectsWriteThroughReadOnlyArrayView() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static void Clear(Span<int> values)
                {
                    values[0] = 0;
                }
            }
            """,
            "ExistingAlgorithm.Clear(new Span<int>(values, count));",
            "[CudaReadOnly] int* values, int count"), "CS2CUDA031");

    [Fact]
    public void TranspileAllowsWriteThroughWritableArrayView() =>
        AssertContains(Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static void Clear(Span<int> values)
                {
                    values[0] = 0;
                }
            }
            """, "ExistingAlgorithm.Clear(new Span<int>(values, count));", "int* values, int count")),
            "csharp2cuda_array_view<int>",
            "asm volatile(\"trap;\")");

    [Fact]
    public void TranspilePreservesArrayNullStateAndSpanDefaultState()
    {
        var cuda = Translate(Module("""
            [CudaDevice]
            private static int ArrayLength() => ExistingAlgorithm.ArrayLength();

            [CudaDevice]
            private static int SpanLength() => ExistingAlgorithm.SpanLength();
            """, """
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
            """));
        AssertContains(cuda,
            "(nullptr, 0, true)",
            "(nullptr, 0, false)",
            "if (is_null) asm volatile(\"trap;\")",
            ".get_length()");
    }

    [Fact]
    public void TranspileUsesNormalReadOnlySpanAndSlice() =>
        AssertContains(Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                ReadOnlySpan<int> view = new ReadOnlySpan<int>(values, count);
                output[0] = ExistingAlgorithm.SumTail(view);
            }
            """, """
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
            """)), "csharp2cuda_readonly_array_view<int>", ".slice(1)");

    [Fact]
    public void TranspileConvertsWritableSpanToReadOnlySpan() =>
        AssertContains(Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int* output)
            {
                Span<int> view = new Span<int>(values, 1);
                output[0] = ExistingAlgorithm.ReadFirst(view);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int ReadFirst(Span<int> values)
                {
                    ReadOnlySpan<int> readOnly = values;
                    return readOnly[0];
                }
            }
            """)), "csharp2cuda_readonly_array_view<int>");

    [Fact]
    public void TranspileConvertsArrayViewsToSpanParameters() =>
        AssertContains(Translate(Module("""
            [CudaGlobal]
            private static void Run(int* input, double* output)
            {
                int first = ExistingAlgorithm.ReadFirst(new ReadOnlySpan<int>(input, 1));
                ExistingAlgorithm.Scale(new Span<double>(output, 1), first);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int ReadFirst(ReadOnlySpan<int> values) => values[0];

                public static void Scale(Span<double> values, double factor)
                {
                    values[0] *= factor;
                }
            }
            """)), "csharp2cuda_readonly_array_view<int>", "csharp2cuda_array_view<double>", "__dmul_rn");

    [Fact]
    public void TranspileBlocksOrderedPrefixesInsideEmbeddedStatements()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int value, int* output)
            {
                if (value >= 0)
                    output[0] = value + 1;
                else
                    output[0] = value - 1;
            }
            """));
        AssertContains(cuda, ")\n    {\n");
        // Each statement has its own #line, so one can stand between else and its brace.
        Assert.Matches("    else\n(#line [^\n]*\n)?    \\{\n", cuda);
    }

    [Fact]
    public void TranspileLowersArrayForeach() =>
        AssertContains(Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.Sum(view);
            }
            """, """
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
            """)), "while (true)", ".get_length()");

    [Fact]
    public void TranspileLowersEnumSwitchWithUnderlyingValues() =>
        AssertContains(Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Weight((OperationKind)operation);", "byte operation, int* output")),
            "switch (operation)",
            "case 1:",
            "case 3:");

    [Fact]
    public void TranspileDiscoversOrdinaryStructureAndExpressionBody() =>
        AssertContains(Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.LengthSquared(values[0]);", "Point* values, double* output")),
            "struct Point",
            "double X;",
            "double Y;",
            "ExistingAlgorithm_LengthSquared_");

    [Fact]
    public void TranspileLowersReadOnlyStructureInstanceMethod() =>
        AssertContains(Translate(Kernel("""
            internal struct Point
            {
                public double X;
                public double Y;

                public readonly double LengthSquared() => X * X + Y * Y;
            }
            """, "output[0] = values[0].LengthSquared();", "Point* values, double* output")),
            "const Point* csharp2cuda_this",
            "LengthSquared_");

    [Fact]
    public void TranspileSpecializesClosedGenericMethodConstructions()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int* integers, double* doubles)
            {
                integers[0] = ExistingAlgorithm.Select(true, integers[1], integers[2]);
                doubles[0] = ExistingAlgorithm.Select(false, doubles[1], doubles[2]);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static T Select<T>(bool selectLeft, T left, T right)
                    where T : unmanaged => selectLeft ? left : right;
            }
            """));
        AssertContains(cuda,
            "__device__ int cs2cuda_global_namespace_ExistingAlgorithm_Select_",
            "__device__ double cs2cuda_global_namespace_ExistingAlgorithm_Select_");
        Assert.DoesNotContain("<T>", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSpecializesClosedGenericStructure()
    {
        var cuda = Translate(Kernel("""
            internal struct Pair<T> where T : unmanaged
            {
                public T First;
                public T Second;

                public readonly T Select(bool first) => first ? First : Second;
            }
            """, "output[0] = values[0].Select(true);", "Pair<int>* values, int* output"));
        AssertContains(cuda, "struct cs2cuda_global_namespace_Pair_", "int First;", "int Second;");
        Assert.DoesNotContain("Pair<T>", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileUsesExactRuntimeSymbolsInsteadOfLookalikeNames()
    {
        var cuda = Translate(Kernel("""
            internal static class MathLookalike
            {
                public static double Abs(double value) => value < 0.0 ? -value : value;
            }
            """, "output[0] = MathLookalike.Abs(input[0]);", "double* input, double* output"));
        AssertContains(cuda, "MathLookalike_Abs_");
        Assert.DoesNotContain("fabs(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileMapsExactFrameworkMathAndBitSymbols()
    {
        var cuda = Translate(Module("""
            [CudaDevice]
            private static double Scalar(double value) => ExistingAlgorithm.Scalar(value);

            [CudaDevice]
            private static float Scalar32(float value) => ExistingAlgorithm.Scalar32(value);

            [CudaDevice]
            private static uint Bits(uint value, int count) => ExistingAlgorithm.Bits(value, count);
            """, """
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
            """, "using System.Numerics;"));
        AssertContains(cuda,
            "floor(",
            "csharp2cuda_f64_maximum(",
            "sqrtf(",
            "csharp2cuda_f32_minimum(",
            "csharp2cuda_u32_rotate_left(",
            "__popc(",
            "0x8000000000000000ull",
            "0x7f800000u");
    }

    [Theory]
    [InlineData("int[] values")]
    [InlineData("System.Span<int> values")]
    [InlineData("ref int value")]
    [InlineData("out int value")]
    public void TranspileRejectsManagedOrByReferenceKernelParameters(string parameter)
    {
        ArgumentNullException.ThrowIfNull(parameter);
        AssertRefusedWithoutCuda($$"""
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
            """, "CS2CUDA028");
    }

    [Theory]
    [InlineData("object value = new object();")]
    [InlineData("object value = 1;")]
    public void TranspileRejectsManagedAllocationAndObjectStorage(string statement) =>
        AssertRefusedWithoutCuda($$"""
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
            """, "CS2CUDA030");

    [Fact]
    public void TranspileLowersRefInOutAndOptionalArguments() =>
        AssertContains(Translate(Module("""
            [CudaGlobal]
            private static void Run(int* input, int* output)
            {
                int state = 1;
                int doubled;
                int value = ExistingAlgorithm.Update(in input[0], ref state, out doubled);
                output[0] = value + doubled;
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int Update(in int input, ref int state, out int doubled, int scale = 2)
                {
                    state += input;
                    doubled = state * scale;
                    return state;
                }
            }
            """)), "const int* input", "int* state", "int* doubled", ", 2)");

    [Fact]
    public void TranspileLowersOrdinaryExtensionMethod()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingExtensions
            {
                public static int Twice(this int value) => value * 2;
            }
            """, "output[0] = input[0].Twice();", "int* input, int* output"));
        AssertContains(cuda, "ExistingExtensions_Twice_");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersDoLoopAndSwitchExpression() =>
        AssertContains(Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Accumulate(count, (Sign)sign);", "int count, byte sign, int* output")),
            "csharp2cuda_do_continue_",
            "switch (",
            "case 0:",
            "default:");

    [Fact]
    public void TranspileLowersNoncapturingLocalFunction() =>
        AssertContains(Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Score(int value)
                {
                    int Double(int item) => item * 2;
                    return Double(value) + 1;
                }
            }
            """, "output[0] = ExistingAlgorithm.Score(input[0]);", "int* input, int* output")), "Double_");

    [Fact]
    public void TranspileLowersStructureConstructor()
    {
        var cuda = Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Add(input[0], input[1]);", "int* input, int* output"));
        AssertContains(cuda, "csharp2cuda_constructed");
        Assert.Contains("Point_ctor_", cuda, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersInternalStructureAutoProperty() =>
        AssertContains(Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Count(value);", "int value, int* output")),
            "int Value;",
            "csharp2cuda_constructed");

    [Fact]
    public void TranspileRejectsAutoPropertyAcrossKernelAbi() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal struct Counter
            {
                public int Value { get; set; }
            }
            """, "values[0].Value++;", "Counter* values"), "CS2CUDA032");

    [Fact]
    public void TranspileLowersSourceDefinedStructureProperty()
    {
        var cuda = Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Normalize(value);", "int value, int* output"));
        Assert.Contains("get_Value", cuda, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Value", cuda, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersSourceDefinedStructureIndexer()
    {
        var cuda = Translate(Kernel("""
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
            """, "output[0] = ExistingAlgorithm.Select(input[0], input[1]);", "int* input, int* output"));
        Assert.Contains("get_Item", cuda, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Item", cuda, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspileLowersSourceDefinedPropertyMutations()
    {
        var cuda = Translate(Module("""
            [CudaDevice]
            private static short Update(short value, short amount) =>
                ExistingAlgorithm.Update(value, amount);
            """, """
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
            """));
        Assert.Contains("get_Value", cuda, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("set_Value", cuda, StringComparison.OrdinalIgnoreCase);
        AssertContains(cuda, "csharp2cuda_i16_from_bits", "csharp2cuda_i16_post_increment");
    }

    [Fact]
    public void TranspileEmitsSequentialKernelAbiLayoutChecks()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(Entry* entries, int* output)
            {
                output[0] = entries[0].Value;
            }
            """, """
            [StructLayout(LayoutKind.Sequential, Pack = 4)]
            internal struct Entry
            {
                public byte Kind;
                public int Value;
            }
            """, "using System.Runtime.InteropServices;"));
        AssertContains(cuda,
            "#pragma pack(push, 4)",
            "static_assert(sizeof(Entry) == 8",
            "CSHARP2CUDA_OFFSETOF(Entry, Kind) == 0",
            "CSHARP2CUDA_OFFSETOF(Entry, Value) == 4");
        Assert.DoesNotContain("stddef.h", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileEmitsAlignedExplicitKernelAbiStorage()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(Bits* values, int* output)
            {
                values[0].Single = 1.0f;
                output[0] = values[0].Integer + values[0].Tail;
            }
            """, """
            [StructLayout(LayoutKind.Explicit, Size = 8)]
            internal struct Bits
            {
                [FieldOffset(0)] public int Integer;
                [FieldOffset(0)] public float Single;
                [FieldOffset(4)] public short Tail;
            }
            """, "using System.Runtime.InteropServices;"));
        AssertContains(cuda,
            "struct alignas(4) Bits",
            "unsigned char csharp2cuda_storage[8];",
            "static_assert(sizeof(Bits) == 8",
            "+ 4)");
        Assert.DoesNotContain("float Single;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsUnalignedExplicitKernelAbiField() =>
        AssertRefusedWithoutCuda(Module("""
            [CudaGlobal]
            private static void Run(InvalidEntry* values)
            {
            }
            """, """
            [StructLayout(LayoutKind.Explicit)]
            internal struct InvalidEntry
            {
                [FieldOffset(1)] public int Value;
            }
            """, "using System.Runtime.InteropServices;"), "CS2CUDA032");

    [Fact]
    public void TranspileValidatesNestedKernelAbiLayouts() =>
        AssertContains(Translate(Kernel("""
            internal struct Inner
            {
                public short Value;
            }

            internal struct Outer
            {
                public byte Kind;
                public Inner Nested;
            }
            """, "output[0] = values[0].Nested.Value;", "Outer* values, short* output")),
            "static_assert(sizeof(Inner) == 2",
            "static_assert(sizeof(Outer) == 4");

    [Fact]
    public void TranspilePreservesNarrowSignedIntegralConversions() =>
        AssertContains(Translate(Module("""
            [CudaDevice]
            private static sbyte ToSByte(long value) => (sbyte)value;

            [CudaDevice]
            private static short ToInt16(ulong value) => (short)value;

            [CudaDevice]
            private static char ToChar(int value) => (char)value;
            """)), "csharp2cuda_i8_from_bits", "csharp2cuda_i16_from_bits", "((unsigned short)");

    [Fact]
    public void TranspilePreservesFloatingToIntegralConversionBoundaries()
    {
        var cuda = Translate(Module("""
            [CudaDevice]
            private static int ToInt32(double value) => (int)value;

            [CudaDevice]
            private static uint ToUInt32(double value) => (uint)value;

            [CudaDevice]
            private static long ToInt64(double value) => (long)value;

            [CudaDevice]
            private static ulong ToUInt64(double value) => (ulong)value;
            """));
        AssertContains(cuda,
            "csharp2cuda_f64_to_i32",
            "csharp2cuda_f64_to_u32",
            "csharp2cuda_f64_to_i64",
            "csharp2cuda_f64_to_u64");
    }

    [Fact]
    public void TranspilePreservesLogicalRightShiftForSignedValues() =>
        AssertContains(Translate(Module("""
            [CudaDevice]
            private static int ShiftInt32(int value, int count) => value >>> count;

            [CudaDevice]
            private static long ShiftInt64(long value, int count) => value >>> count;
            """)), "csharp2cuda_i32_ushr", "csharp2cuda_i64_ushr");

    [Fact]
    public void TranspileUsesNoncontractingFloatingArithmetic()
    {
        var cuda = Translate(Module("""
            [CudaDevice]
            private static double DoubleValue(double left, double right) =>
                ((left + right) * left - right) / left % right;

            [CudaDevice]
            private static float SingleValue(float left, float right) =>
                ((left + right) * left - right) / left % right;
            """));
        AssertContains(cuda,
            "__dadd_rn",
            "__dsub_rn",
            "__dmul_rn",
            "__ddiv_rn",
            "fmod",
            "__fadd_rn",
            "__fsub_rn",
            "__fmul_rn",
            "__fdiv_rn",
            "fmodf");
    }

    [Fact]
    public void TranspilePreservesNarrowIntegralMutation() =>
        AssertContains(Translate(Module("""
            [CudaDevice]
            private static short Update(short value, short amount)
            {
                value += amount;
                value++;
                return value;
            }
            """)), "csharp2cuda_i16_from_bits", "csharp2cuda_i16_post_increment");

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [InlineData("pointer_members")]
    [InlineData("pointer_properties")]
    public void TranspileAcceptsEveryPointerMemberForm(string name) =>
        Translate(CudaTranslationPairs.Source(Pairs, name));

    [Theory]
    [InlineData("p->Bump(x); r = M(r, p->Sum());")]
    [InlineData("At(b, 2)->Bump(x);")]
    public void TranspileRefusesMethodCallsThroughPointersWithDiagnostic(string body) => AssertRefusedWithoutCuda(
        CudaTranslationPairs.Source(Pairs, "pointer_methods")
            .Replace("(*p).Bump(x); r = M(r, (*p).Sum());", body, StringComparison.Ordinal),
        "CS2CUDA005");

    [Theory]
    [InlineData("public ref int Number => ref *Target;", "output[0] = p->Number;")]
    [InlineData("public ref int Number => ref *Target;", "output[0] = (long)p->Number;")]
    [InlineData("public ref readonly int Frozen => ref *Target;", "output[0] = p->Frozen;")]
    [InlineData("public ref bool Bit => ref *Flag;", "if (p->Bit) output[0] = 1;")]
    [InlineData("public ref int Number { get { return ref *Target; } }", "output[0] = p->Number;")]
    [InlineData("public ref bool Bit { get => ref *Flag; }", "if (p->Bit) output[0] = 1;")]
    public void TranspileRefusesRefReturningPropertiesThroughPointersWithDiagnostic(string member, string statement) =>
        AssertRefusedWithoutCuda($$"""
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
            """, "CS2CUDA005");

    // One kernel beside the types, for a test where neither the adapter's name nor the usings matter.
    private static string Kernel(string types, string statement, string parameters = "int seed, int* output") => Module(
        $$"""
        [CudaGlobal]
        private static void Run({{parameters}}) { {{statement}} }
        """,
        types);

    private static void AssertRefusedWithoutCuda(string source, string id)
    {
        var result = Transpile(source);

        AssertRefused(result, id);
        Assert.Empty(result.Source);
    }
}
