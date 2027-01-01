using Microsoft.CodeAnalysis;
using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaPortableProfileExpansionTests
{
    [Fact]
    public void TranspileReadmeThinAdapterExample() =>
        AssertContains(Translate(Module("""
            [CudaGlobal(Name = "apply_values")]
            private static void Kernel(float* input, float* output, int count, float scale)
            {
                int index = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
                if (index < count)
                    output[index] = ExistingAlgorithm.Apply(input[index], scale);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static float Apply(float value, float scale)
                {
                    float positive = MathF.Max(value, 0.0f);
                    return positive * scale;
                }
            }
            """, "using static Supprocom.CSharp2CUDA.Functions.CudaCalls;")),
            "apply_values",
            "csharp2cuda_f32_maximum");

    [Fact]
    public void TranspileRejectsEscapingStackLiftedArrayIdentity() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int[] Create(int value)
                {
                    int[] storage = [value, 2, 3];
                    int[] alias = storage;
                    return alias;
                }
            }
            """, "output[0] = ExistingAlgorithm.Create(value)[0];", "int value, int* output"), "CS2CUDA033");

    [Fact]
    public void TranspileLowersPositionalReadonlyRecordStructBehavior()
    {
        var cuda = Translate(Kernel("""
            internal readonly record struct Vec2(int X, int Y)
            {
                public static Vec2 operator +(Vec2 left, Vec2 right) =>
                    new(left.X + right.X, left.Y + right.Y);

                public int Sum() => X + Y;
            }

            internal static class ExistingAlgorithm
            {
                public static int Calculate(int value)
                {
                    Vec2 left = new(value, 2);
                    Vec2 right = new(3, 4);
                    Vec2 sum = left + right;
                    (Vec2 Vector, int Extra) pair = (sum, 5);
                    var (vector, extra) = pair;
                    var (x, y) = vector;
                    bool equal = vector == sum && vector.Equals(sum);
                    bool tupleEqual = pair == (sum, 5);
                    return x + y + vector.Sum() + extra +
                        (equal ? 1 : 0) + (tupleEqual ? 1 : 0);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(value);", "int value, int* output"));
        AssertContains(cuda, "struct Vec2", "int X;", "int Y;");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersRefLocalsRefReturnsReassignmentAndRefForeach()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                private static ref int Select(int[] values, int index) =>
                    ref values[index];

                public static int Calculate(int seed)
                {
                    int[] values = [seed, 2, 3];
                    ref int current = ref values[0];
                    current += 1;
                    current = ref values[1];
                    ref readonly int read = ref values[2];
                    scoped ref int selected = ref Select(values, 0);

                    foreach (ref int item in values.AsSpan())
                        item++;
                    foreach (ref readonly int item in values.AsSpan())
                        seed += item;

                    return current + read + selected + seed;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertContains(cuda, "int* current", "const int* read", "&((");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileClosureConvertsDirectlyInvokedLambdasWithoutDelegates()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int seed)
                {
                    int total = seed;
                    int read = ((Func<int, int>)(value => value + seed))(2);
                    int written = ((Func<int>)(() =>
                    {
                        total++;
                        return total;
                    }))();
                    return read + written;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertContains(cuda, "csharp2cuda_capture_seed", "csharp2cuda_capture_total");
        Assert.DoesNotContain("System.Func", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileClosureConvertsReadWriteAndTransitiveLocalFunctionCaptures()
    {
        var cuda = Translate(Kernel("""
            internal static unsafe class ExistingAlgorithm
            {
                public static int Calculate(int seed, int* values)
                {
                    int total = seed;

                    int Add(int amount)
                    {
                        total += amount;
                        values[0] += seed;
                        return total + values[0];
                    }

                    int Relay(int amount) => Add(amount);
                    return Relay(2) + Relay(3);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed, values);", "int seed, int* values, int* output"));
        AssertContains(cuda, "csharp2cuda_capture_total", "csharp2cuda_capture_seed", "csharp2cuda_capture_values");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePropagatesWritableArrayAndSpanAliasesThroughClosureCaptures()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.UpdateDirect(view);
                output[1] = ExistingAlgorithm.UpdateTransitive(view);
                output[2] = ExistingAlgorithm.UpdateLambda(view);
                output[3] = ExistingAlgorithm.ReadOnly(view);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int UpdateDirect(int[] values)
                {
                    void Mutate() => values[0]++;
                    Mutate();
                    return values[0];
                }

                public static int UpdateTransitive(int[] values)
                {
                    int[] alias = values;

                    void MutateAlias()
                    {
                        Span<int> view = alias.AsSpan();
                        view[1] += 2;
                    }

                    void Relay() => MutateAlias();
                    Relay();
                    return alias[1];
                }

                public static int UpdateLambda(int[] values)
                {
                    int[] alias = values;
                    return ((Func<int>)(() =>
                    {
                        Span<int> view = alias.AsSpan();
                        view[2] += 3;
                        return view[2];
                    }))();
                }

                public static int ReadOnly(int[] values)
                {
                    int Read() => values[3];
                    return Read();
                }
            }
            """));
        AssertContains(cuda,
            "csharp2cuda_array_view<int>* csharp2cuda_capture_values",
            "csharp2cuda_array_view<int>* csharp2cuda_capture_alias",
            "csharp2cuda_readonly_array_view<int> csharp2cuda_capture_values",
            "csharp2cuda_readonly_array_view<int> values");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersClosedTuplesNestedDeconstructionAndEquality()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                private static (int First, int Second) Pair(int value) =>
                    (value, value + 1);

                public static int Calculate(int value)
                {
                    (int First, int Second) pair = Pair(value++);
                    var (first, second) = pair;
                    (first, second) = (second, first);
                    (int, (int, int)) nested = (first, (second, value));
                    var (x, (y, z)) = nested;
                    bool equal = pair == (second, first);
                    return pair.First + pair.Item2 + x + y + z + (equal ? 1 : 0);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(value);", "int value, int* output"));
        AssertContains(cuda, "struct csharp2cuda_tuple2", ".item1", ".item2");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileLowersRelationalLogicalPatternsBindingsAndGuards()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Classify(int value)
                {
                    bool ordinary = value is not (< 0 or > 100);
                    int statementResult;
                    switch (value)
                    {
                        case < 0:
                            statementResult = -1;
                            break;
                        case var captured when captured > 90:
                            statementResult = captured;
                            break;
                        default:
                            statementResult = ordinary ? value : 0;
                            break;
                    }

                    return statementResult + (value switch
                    {
                        >= 10 and <= 20 => 1,
                        var captured when captured > 50 => captured,
                        0 or 1 => 2,
                        _ => 3
                    });
                }
            }
            """, "output[0] = ExistingAlgorithm.Classify(value);", "int value, int* output"));
        AssertContains(cuda, "&&", "captured", "asm volatile(\"trap;\")");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspilePreservesNestedBreakAndOuterContinueInPatternSwitches()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int value)
                {
                    int result = 0;
                    for (int index = 0; index < 3; index++)
                    {
                        switch (value + index)
                        {
                            case > 10:
                                if (index == 1)
                                    break;
                                result += 100;
                                break;
                            case var current when current > 0:
                                result += current;
                                continue;
                            default:
                                result--;
                                break;
                        }

                        result += 10;
                    }

                    return result;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(value);", "int value, int* output"));
        AssertContains(cuda,
            "goto csharp2cuda_switch_break_",
            "csharp2cuda_switch_break_",
            "goto csharp2cuda_for_continue_");
    }

    [Fact]
    public void TranspileEvaluatesTextuallyEarlyDefaultAfterPatternCases()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int value)
                {
                    int result;
                    switch (value)
                    {
                        default:
                            result = 1;
                            break;
                        case > 0:
                            result = 2;
                            break;
                    }

                    return result;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(value);", "int value, int* output"));
        var relational = cuda.IndexOf("> (0)", StringComparison.Ordinal);
        var fallback = cuda.IndexOf("&& (true)", StringComparison.Ordinal);
        Assert.True(relational >= 0 && fallback > relational, cuda);
    }

    [Fact]
    public void TranspileLowersSourceDefinedOperatorsAndConversionsToDeviceCalls()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public readonly struct Score
                {
                    public readonly int Value;

                    public Score(int value) => Value = value;

                    public static Score operator +(Score left, Score right) =>
                        new(left.Value + right.Value);

                    public static Score operator -(Score value) => new(-value.Value);

                    public static bool operator <(Score left, Score right) =>
                        left.Value < right.Value;

                    public static bool operator >(Score left, Score right) =>
                        left.Value > right.Value;

                    public static Score operator ++(Score value) => new(value.Value + 1);

                    public static implicit operator Score(int value) => new(value);

                    public static explicit operator int(Score value) => value.Value;
                }

                public static int Calculate(int seed)
                {
                    Score value = seed;
                    Score increment = new(2);
                    value += increment;
                    value++;
                    Score negated = -value;
                    return value > negated ? (int)value : (int)negated;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertContains(cuda, "cs2cuda_");
        Assert.DoesNotContain("operator", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileRejectsUserDefinedOperatorsWithoutReachableSourceBodies()
    {
        const string dependencySource = """
            public readonly struct ExternalScore
            {
                public readonly int Value;

                public ExternalScore(int value) => Value = value;

                public static implicit operator ExternalScore(int value) => new(value);
            }
            """;
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class OperatorAdapter
            {
                [CudaGlobal]
                private static void Run(int value, int* output)
                {
                    ExternalScore score = value;
                    output[0] = score.Value;
                }
            }
            """;

        var dependency = CreateCompilation(dependencySource)
            .WithAssemblyName("ExternalPortableOperators");
        using var image = new MemoryStream();
        var emit = dependency.Emit(image);
        Assert.True(
            emit.Success,
            string.Join(Environment.NewLine, emit.Diagnostics));

        var compilation = CreateCompilation(source)
            .AddReferences(MetadataReference.CreateFromImage(image.ToArray()));
        var result = Transpile(compilation);

        AssertRefused(result, "CS2CUDA038");
        Assert.Empty(result.Source);
    }

    [Fact]
    public void TranspileStackLiftsFixedCollectionsAndExpandedParams()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                private static int Sum(params int[] values)
                {
                    int result = 0;
                    foreach (int value in values)
                        result += value;
                    return result;
                }

                private static int SumReadOnly(params ReadOnlySpan<int> values)
                {
                    int result = 0;
                    foreach (int value in values)
                        result += value;
                    return result;
                }

                private static int Relay(int[] values) => Sum(values);

                private static int CountOrMissing(params int[] values) =>
                    values is null ? -1 : values.Length;

                public static int Calculate(int seed)
                {
                    int[] zeroed = new int[3];
                    int[] array = [seed, 2, 3];
                    Span<int> writable = [seed, 4, 5];
                    ReadOnlySpan<int> readOnly = [seed, 6, 7];
                    writable[1] = array[1];
                    return zeroed[0] + writable[1] + readOnly[2] +
                        Sum(seed, 8, 9) + SumReadOnly(seed, 10, 11) +
                        Relay(array) + CountOrMissing(null);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertContains(cuda,
            "_storage[3] = {}",
            "csharp2cuda_array_view<int> array",
            "csharp2cuda_readonly_array_view<int> readOnly",
            "_params[3]",
            "nullptr, 0, true");
    }

    [Fact]
    public void TranspileTracksExpandedParamsStorageThroughHelperReturns()
    {
        Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                private static int[] Echo(params int[] values) => values;

                public static int Calculate(int seed) => Echo(seed, 2)[0];
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                private static int[] Echo(params int[] values) => values;

                public static int[] Create(int seed) => Echo(seed, 2);
            }
            """, "output[0] = ExistingAlgorithm.Create(seed)[0];"), "CS2CUDA033");
    }

    [Fact]
    public void TranspileLowersRangesFromEndIndexesAndSpanOperations()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int replacement, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.Update(
                    view,
                    replacement);
                output[1] = ExistingAlgorithm.UpdateForwarded(
                    view,
                    replacement);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                private static Span<int> Forward(int[] values) => values.AsSpan();

                private static void FillForwarded(Span<int> values, int replacement) =>
                    values.Fill(replacement);

                public static int Update(int[] values, int replacement)
                {
                    Span<int> all = values.AsSpan();
                    Span<int> middle = all[1..^1];
                    middle.Fill(replacement);
                    Span<int> destination = all[..middle.Length];
                    middle.CopyTo(destination);
                    bool copied = middle.TryCopyTo(destination);
                    all[^1] = copied ? all[^2] : -1;
                    all[0..1].Clear();
                    return all[^1];
                }

                public static int UpdateForwarded(int[] values, int replacement)
                {
                    Span<int> forwarded = Forward(values);
                    FillForwarded(forwarded, replacement);
                    return forwarded[0];
                }
            }
            """));
        AssertContains(cuda, "csharp2cuda_array_view<int> values");
        Assert.DoesNotContain("csharp2cuda_readonly_array_view<int> values", cuda, StringComparison.Ordinal);
        AssertContains(cuda,
            ".as_span()",
            ".slice(",
            ".fill(replacement)",
            ".copy_to(",
            ".try_copy_to(",
            ".clear()",
            ".get_length()");
    }

    [Fact]
    public void TranspileCopiesArrayRangesAndRejectsEscapingRangeStorage()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.Calculate(view);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int[] values)
                {
                    int[] copy = values[1..];
                    copy[0] = 9;
                    return values[1] + copy[0];
                }
            }
            """));
        AssertContains(cuda,
            "csharp2cuda_copy_array",
            "csharp2cuda_readonly_array_view<int> values",
            "csharp2cuda_array_view<int> copy = csharp2cuda_copy_array");
        AssertRefusedWithoutCuda(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.Slice(view)[0];
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static int[] Slice(int[] values) => values[1..];
            }
            """), "CS2CUDA039");
        AssertRefusedWithoutCuda(Module("""
            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int[] view = [values[0], values[1], values[2], values[3]];
                output[0] = ExistingAlgorithm.First(view);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static ref int First(int[] values)
                {
                    int[] copy = values[1..];
                    return ref copy[0];
                }
            }
            """), "CS2CUDA039");
    }

    [Fact]
    public void TranspileMapsIntegralMathMathFConstantsAndRemainingBitOperations()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(int value, uint bits, ulong* output)
            {
                output[0] = ExistingAlgorithm.Calculate(value, bits);
            }
            """, """
            internal static class ExistingAlgorithm
            {
                public static ulong Calculate(int value, uint bits)
                {
                    int magnitude = Math.Abs(value);
                    int bounded = Math.Clamp(magnitude, 1, 64);
                    int direction = Math.Sign(value);
                    int smallest = Math.Min(bounded, 32);
                    int largest = Math.Max(smallest, 2);
                    bool power = BitOperations.IsPow2(bits);
                    uint rounded = BitOperations.RoundUpToPowerOf2(bits);
                    float constants = MathF.E + MathF.PI + MathF.Tau;
                    return (ulong)(largest + direction + (power ? 1 : 0) + rounded + (int)constants);
                }
            }
            """, "using System.Numerics;"));
        AssertContains(cuda,
            "csharp2cuda_integral_abs(value)",
            "csharp2cuda_integral_clamp",
            "csharp2cuda_integral_sign",
            "csharp2cuda_integral_minimum",
            "csharp2cuda_integral_maximum",
            "csharp2cuda_is_pow2",
            "csharp2cuda_u32_round_up_to_power_of_two");
    }

    [Fact]
    public void TranspileMapsEveryPortableIntegralMathOverload()
    {
        var cuda = Translate(Module("""
            [CudaGlobal]
            private static void Run(ulong* output) =>
                output[0] = ExistingAlgorithm.Calculate(-1, 2, -3, 4, 8, 8, 16, 16);
            """, """
            internal static class ExistingAlgorithm
            {
                public static ulong Calculate(
                    sbyte i8,
                    byte u8,
                    short i16,
                    ushort u16,
                    int i32,
                    uint u32,
                    long i64,
                    ulong u64)
                {
                    sbyte abs8 = Math.Abs(i8);
                    short abs16 = Math.Abs(i16);
                    int abs32 = Math.Abs(i32);
                    long abs64 = Math.Abs(i64);
                    int signs = Math.Sign(i8) + Math.Sign(i16) +
                        Math.Sign(i32) + Math.Sign(i64);
                    ulong extrema =
                        (ulong)Math.Clamp(Math.Max(Math.Min(i8, (sbyte)7), (sbyte)1), (sbyte)1, (sbyte)7) +
                        Math.Clamp(Math.Max(Math.Min(u8, (byte)7), (byte)1), (byte)1, (byte)7) +
                        (ulong)Math.Clamp(Math.Max(Math.Min(i16, (short)7), (short)1), (short)1, (short)7) +
                        Math.Clamp(Math.Max(Math.Min(u16, (ushort)7), (ushort)1), (ushort)1, (ushort)7) +
                        (ulong)Math.Clamp(Math.Max(Math.Min(i32, 7), 1), 1, 7) +
                        Math.Clamp(Math.Max(Math.Min(u32, 7u), 1u), 1u, 7u) +
                        (ulong)Math.Clamp(Math.Max(Math.Min(i64, 7L), 1L), 1L, 7L) +
                        Math.Clamp(Math.Max(Math.Min(u64, 7UL), 1UL), 1UL, 7UL);
                    bool powers = BitOperations.IsPow2(i32) &&
                        BitOperations.IsPow2(i64) &&
                        BitOperations.IsPow2(u32) &&
                        BitOperations.IsPow2(u64);
                    return extrema + (ulong)(abs8 + abs16 + abs32 + abs64 + signs) +
                        BitOperations.RoundUpToPowerOf2(u32) +
                        BitOperations.RoundUpToPowerOf2(u64) +
                        (powers ? 1UL : 0UL) + (ulong)(MathF.E + MathF.PI + MathF.Tau);
                }
            }
            """, "using System.Numerics;"));
        AssertContains(cuda,
            "csharp2cuda_integral_abs",
            "csharp2cuda_integral_sign",
            "csharp2cuda_u64_round_up_to_power_of_two",
            "2.7182817");
    }

    [Fact]
    public void TranspileDoesNotTreatFixedArrayElementReadsAsStorageEscapes()
    {
        var result = Transpile(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int seed)
                {
                    int[] values = [seed, 2, 3];
                    int first = values[0];
                    bool matched = values[1] == 2;
                    return first + (matched ? values[2] : 0);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        Translated(result);
        Assert.DoesNotContain(result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA033", StringComparison.Ordinal));
    }

    [Fact]
    public void TranspileRejectsFixedArrayEscapeThroughAssignedAlias() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int[] Create(int seed)
                {
                    int[] values = [seed, 2, 3];
                    int[] alias;
                    alias = values;
                    return alias;
                }
            }
            """, "output[0] = ExistingAlgorithm.Create(seed)[0];"), "CS2CUDA033");

    [Fact]
    public void TranspileRejectsFixedManagedStoragePassedToUnknownCode() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate()
                {
                    int[] values = [1, 2];
                    return Array.IndexOf(values, 2);
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate();", "int* output"), "CS2CUDA033");

    [Fact]
    public void TranspileRejectsFixedPointerStorageReturnedFromDeviceFunction() =>
        AssertRefusedWithoutCuda(Module("""
            [CudaDevice]
            private static int* Create()
            {
                int* values = stackalloc int[2];
                return values;
            }

            [CudaGlobal]
            private static void Run(int* output) => output[0] = Create()[0];
            """), "CS2CUDA033");

    [Fact]
    public void TranspileRejectsRefReturnIntoFixedArrayStorage() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static ref int First(int seed)
                {
                    int[] values = [seed, 2, 3];
                    return ref values[0];
                }
            }
            """, "output[0] = ExistingAlgorithm.First(seed);"), "CS2CUDA035");

    [Fact]
    public void TranspileRejectsDeviceInternalTypesBehindAbiPointers()
    {
        var result = Transpile(Module("""
            [CudaExternalDevice]
            private static void External(Pair* pair) =>
                throw new System.NotSupportedException();

            [CudaGlobal]
            private static void Run(Pair* pair)
            {
                External(pair);
            }
            """, """
            internal readonly record struct Pair(int Left, int Right);
            """));
        AssertRefused(result, "CS2CUDA036");
        Assert.Empty(result.Source);
        Assert.True(
            result.Diagnostics.Count(
                static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA036", StringComparison.Ordinal)) >= 2,
            string.Join(Environment.NewLine, result.Diagnostics));
    }

    [Fact]
    public void TranspileRecordEqualityUsesRecordFloatingPointSemantics() =>
        AssertContains(Translate(Kernel("""
            internal readonly record struct Measurement(float Value)
            {
                public int Tag { get; init; }
            }

            internal static class ExistingAlgorithm
            {
                public static bool Equal(float left, float right) =>
                    new Measurement(left) == new Measurement(right);
            }
            """, "output[0] = ExistingAlgorithm.Equal(left, right);", "float left, float right, bool* output")),
            "isnan",
            ".Tag");

    [Fact]
    public void TranspileRepresentsEmptyCollectionsWithoutZeroLengthCudaArrays()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate()
                {
                    int[] array = [];
                    Span<int> span = [];
                    ReadOnlySpan<int> readOnly = [];
                    return array.Length + span.Length + readOnly.Length;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate();", "int* output"));
        Assert.DoesNotContain("_storage[0]", cuda, StringComparison.Ordinal);
        AssertContains(cuda, "(nullptr, 0, false)");
    }

    [Fact]
    public void TranspileRejectsOversizedFixedLocalStorage()
    {
        var elements = string.Join(", ", Enumerable.Repeat("1", 1025));
        AssertRefusedWithoutCuda($$"""
            using Supprocom.CSharp2CUDA;

            internal static class ExistingAlgorithm
            {
                public static int Calculate()
                {
                    int[] values = [{{elements}}];
                    return values[0];
                }
            }

            [TranspileToCUDA]
            internal static unsafe class OversizedAdapter
            {
                [CudaGlobal]
                private static void Run(int* output) =>
                    output[0] = ExistingAlgorithm.Calculate();
            }
            """, "CS2CUDA040");
    }

    [Fact]
    public void TranspileEvaluatesRangeReceiverAndEndpointsOnceInCSharpOrder()
    {
        var cuda = Translate(Module("""
            [CudaDevice(Name = "view_once")]
            private static Span<int> View(Span<int> values, ref int order)
            {
                order = order * 10 + 1;
                return values;
            }

            [CudaDevice(Name = "endpoint_once")]
            private static int Endpoint(ref int order, int digit)
            {
                order = order * 10 + digit;
                return 1;
            }

            [CudaGlobal]
            private static void Run(int* values, int count, int* output)
            {
                int order = 0;
                Span<int> range = View(new Span<int>(values, count), ref order)[
                    Endpoint(ref order, 2)..^Endpoint(ref order, 3)];
                output[0] = order + range.Length;
            }
            """));
        var receiver = cuda.IndexOf(" = view_once(", StringComparison.Ordinal);
        var start = cuda.IndexOf(" = endpoint_once(", receiver + 1, StringComparison.Ordinal);
        var end = cuda.IndexOf(" = endpoint_once(", start + 1, StringComparison.Ordinal);
        Assert.True(receiver >= 0 && start > receiver && end > start, cuda);
        AssertContains(cuda, "csharp2cuda_index_from_end");
    }

    [Fact]
    public void TranspileAppliesUserDefinedCompoundResultConversion()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public readonly struct Counter
                {
                    public readonly int Value;

                    public Counter(int value) => Value = value;

                    public static int operator +(Counter left, int right) =>
                        left.Value + right;

                    public static implicit operator Counter(int value) => new(value);
                }

                public static int Calculate(int seed)
                {
                    Counter value = new(seed);
                    value += 3;
                    return value.Value;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
        Assert.Contains("op_Addition", cuda, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("op_Implicit", cuda, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void TranspilePreservesContextualConversionsAndTupleElementConversions()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                public readonly struct Score
                {
                    public readonly int Value;

                    public Score(int value) => Value = value;

                    public static implicit operator Score(int value) => new(value);
                }

                private static Score Make(int value) => value;

                private static int Read(Score value) => value.Value;

                public static long Calculate(int seed)
                {
                    Score local = seed;
                    Score[] values = [seed + 1];
                    (int First, int Second) pair = (seed + 2, seed + 3);
                    (long First, long Second) widened = pair;
                    return Read(seed) + Make(seed).Value + local.Value +
                        values[0].Value + widened.First + widened.Second;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);", "int seed, long* output"));
        Assert.DoesNotContain("Score local = seed;", cuda, StringComparison.Ordinal);
        Assert.Contains("op_Implicit", cuda, StringComparison.OrdinalIgnoreCase);
        Assert.True(
            cuda.Split("op_Implicit", StringSplitOptions.None).Length >= 7,
            cuda);
        AssertContains(cuda, "csharp2cuda_tuple2<long long, long long>");
    }

    [Fact]
    public void TranspileRejectsObservableDelegateWithClosureDiagnostic() =>
        AssertRefusedWithoutCuda(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static int Calculate(int seed)
                {
                    Func<int> deferred = () => seed + 1;
                    return deferred();
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"), "CS2CUDA034");

    [Fact]
    public void TranspileUsesSpecificDiagnosticsForUnsupportedPatternAndSpanOperation()
    {
        AssertRefused(Transpile(Module("""
            [CudaGlobal]
            private static void Run(int value, int* output)
            {
                output[0] = value is int captured ? captured : 0;
            }
            """)), "CS2CUDA037");
        AssertRefused(Transpile(Kernel("""
            internal static class ExistingAlgorithm
            {
                public static void Reverse(Span<int> values) => values.Reverse();
            }
            """, "ExistingAlgorithm.Reverse(new Span<int>(values, count));", "int* values, int count")), "CS2CUDA039");
    }

    [Fact]
    public void TranspileComposesRangesParamsCapturesRefsConversionsAndTuples()
    {
        var cuda = Translate(Kernel("""
            internal static class ExistingAlgorithm
            {
                private readonly struct Score
                {
                    public readonly int Value;

                    public Score(int value) => Value = value;

                    public static implicit operator Score(int value) => new(value);
                    public static explicit operator int(Score value) => value.Value;
                }

                private static int Sum(params ReadOnlySpan<int> values)
                {
                    int result = 0;
                    foreach (int value in values)
                        result += value;
                    return result;
                }

                private static int Relay(ReadOnlySpan<int> values) => Sum(values);

                public static int Calculate(int seed)
                {
                    int[] values = [seed, 2, 3, 4];
                    int captured = 0;

                    void Add(ref int value)
                    {
                        captured += value;
                        value += 1;
                    }

                    foreach (ref int value in values.AsSpan()[1..^1])
                        Add(ref value);

                    Span<int> source = values.AsSpan()[1..];
                    source.CopyTo(values.AsSpan()[..source.Length]);
                    int sum = Relay(values.AsSpan()[..]);
                    Score score = seed;
                    int selected = seed switch
                    {
                        var value when value > 0 => (int)score,
                        _ => 0
                    };
                    (int First, (int Second, int Third)) tuple =
                        (selected, (captured, sum));
                    var (first, (second, third)) = tuple;
                    return first + second + third;
                }
            }
            """, "output[0] = ExistingAlgorithm.Calculate(seed);"));
        AssertContains(cuda, "csharp2cuda_capture_captured", ".copy_to(", "csharp2cuda_tuple2");
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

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
