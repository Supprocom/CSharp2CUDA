using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaKernelTranslationTests.txt holds the C# of every case and the CUDA it must produce.
public sealed class CudaKernelTranslationTests
{
    private const string Pairs = nameof(CudaKernelTranslationTests);
    private const string ModuleName = "shared_atomic_fence_warp_math_constant_and_view_kernels";

    [Fact]
    public void TranspileProducesCombinedPortableProfileExpansionKernel()
    {
        var result = CudaTestCompiler.Transpile(IntegrationSource);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("portable_profile_expansion", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("PortableScore score = seed;", result.Source, StringComparison.Ordinal);
        Assert.Contains("PortableScore score = cs2cuda_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_copy_array", result.Source, StringComparison.Ordinal);
        Assert.Contains(".as_span()", result.Source, StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_array_view<int> values",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_array_view<int> copy = csharp2cuda_copy_array",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_array_view<int>* csharp2cuda_capture_values",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_array_view<int>* csharp2cuda_capture_alias",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "csharp2cuda_readonly_array_view<int> csharp2cuda_capture_values",
            result.Source,
            StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranslatesTheKernelModuleToTheExpectedCuda() =>
        CudaTranslationPairs.AssertPair(Pairs, ModuleName, IntegrationSource, CudaTestCompiler.Transpile(IntegrationSource));

    [Fact]
    public void EveryTranslationPairIsUsed() => CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, [ModuleName]);

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string IntegrationSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        internal readonly record struct PortableScore(int Value)
        {
            public static PortableScore operator +(PortableScore left, int right) =>
                new(left.Value + right);

            public static implicit operator PortableScore(int value) => new(value);

            public static explicit operator int(PortableScore value) => value.Value;
        }

        internal static class PortableAlgorithm
        {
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
                    value++;
                }

                foreach (ref int value in values.AsSpan()[1..^1])
                    Add(ref value);

                Span<int> source = values.AsSpan()[1..];
                source.CopyTo(values.AsSpan()[..source.Length]);
                int sum = Relay(values.AsSpan()[..]);
                PortableScore score = seed;
                score += 2;
                bool sameScore = score == new PortableScore(seed + 2);
                (PortableScore Score, (int Captured, int Sum)) result =
                    (score, (captured, sum));
                var (selectedScore, (selectedCaptured, selectedSum)) = result;
                int selected = seed switch
                {
                    var value when value > 0 => (int)selectedScore,
                    _ => 0
                };
                ref int alias = ref values[0];
                alias++;
                alias = ref values[1];
                alias++;
                ref readonly int observed = ref values[2];
                int[] copy = values[1..3];
                copy[0] = 10;
                return selected + selectedCaptured + selectedSum + copy[0] +
                    values[1] + observed + (sameScore ? 1 : 0);
            }
        }

        internal static class ParameterViewAlgorithm
        {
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

            public static int CopyAndMutate(int[] values)
            {
                int[] copy = values[1..^1];
                copy[0] += 10;
                return values[1] * 100 + copy[0];
            }
        }

        internal static class CapturedViewAlgorithm
        {
            public static int Update(int[] values)
            {
                void MutateDirect() => values[0]++;
                MutateDirect();

                int[] alias = values;

                void MutateAlias()
                {
                    Span<int> view = alias.AsSpan();
                    view[1] += 2;
                }

                void Relay() => MutateAlias();
                Relay();

                ((Action)(() =>
                {
                    Span<int> view = alias.AsSpan();
                    view[2] += 3;
                }))();

                return values[0] + alias[1] + alias[2] + values[3];
            }

            public static int ReadOnly(int[] values)
            {
                int Read() => values[3];
                return Read();
            }
        }

        [TranspileToCUDA]
        internal static unsafe class RuntimeModule
        {
            [CudaConstant]
            private static readonly int[] ConstantValues = [11, 22, 33];

            [CudaGlobal(Name = "fixed_shared")]
            private static void FixedShared(int* output)
            {
                int lane = Cuda.ThreadIdx.X;
                int sharedTotal = Cuda.Shared<int>();
                int* sharedValues = Cuda.SharedArray<int>(8);
                sharedValues[lane] = lane + 1;
                if (lane == 0)
                    sharedTotal = 0;
                Cuda.SyncThreads();
                if (lane == 0)
                {
                    for (int index = 0; index < 8; index++)
                        sharedTotal += sharedValues[index];
                    output[0] = sharedTotal + ConstantValues[0];
                }
            }

            [CudaGlobal(Name = "dynamic_shared")]
            private static void DynamicShared(double* output)
            {
                int lane = Cuda.ThreadIdx.X;
                byte* storage = Cuda.DynamicSharedBytes(8);
                double* doubles = Cuda.DynamicSharedView<double>(storage, 0UL);
                int* integers = Cuda.DynamicSharedView<int>(storage, 16UL);
                doubles[lane] = lane + 0.5;
                integers[lane] = lane * 2;
                Cuda.SyncThreads();
                if (lane == 0)
                {
                    double doubleTotal = 0.0;
                    int integerTotal = 0;
                    for (int index = 0; index < 8; index++)
                    {
                        doubleTotal += doubles[index];
                        integerTotal += integers[index];
                    }
                    output[0] = doubleTotal;
                    output[1] = integerTotal;
                }
            }

            [CudaGlobal(Name = "atomic_contention")]
            private static void AtomicContention(
                int* signed32,
                uint* unsigned32,
                long* signed64,
                ulong* unsigned64)
            {
                int lane = Cuda.ThreadIdx.X;
                Cuda.AtomicAdd(ref signed32[0], 1);
                Cuda.AtomicExchange(ref signed32[1], 7);
                Cuda.AtomicCompareExchange(ref signed32[2], 0, 9);
                Cuda.AtomicXor(ref signed32[3], 1);
                Cuda.AtomicMin(ref signed32[4], lane);

                Cuda.AtomicAdd(ref unsigned32[0], 1u);
                Cuda.AtomicExchange(ref unsigned32[1], 7u);
                Cuda.AtomicCompareExchange(ref unsigned32[2], 0u, 9u);
                Cuda.AtomicXor(ref unsigned32[3], 1u);
                Cuda.AtomicMin(ref unsigned32[4], (uint)lane);

                Cuda.AtomicAdd(ref signed64[0], 1L);
                Cuda.AtomicExchange(ref signed64[1], 7L);
                Cuda.AtomicCompareExchange(ref signed64[2], 0L, 9L);
                Cuda.AtomicXor(ref signed64[3], 1L);
                Cuda.AtomicMin(ref signed64[4], (long)lane);

                Cuda.AtomicAdd(ref unsigned64[0], 1UL);
                Cuda.AtomicExchange(ref unsigned64[1], 7UL);
                Cuda.AtomicCompareExchange(ref unsigned64[2], 0UL, 9UL);
                Cuda.AtomicXor(ref unsigned64[3], 1UL);
                Cuda.AtomicMin(ref unsigned64[4], (ulong)(uint)lane);
            }

            [CudaGlobal(Name = "device_checkpoint")]
            private static void DeviceCheckpoint(int* output)
            {
                output[0] = 42;
                Cuda.ThreadFence();
                output[1] = 1;
                Cuda.NanoSleep(32u);
            }

            [CudaGlobal(Name = "system_checkpoint")]
            private static void SystemCheckpoint(int* output)
            {
                output[0] = 84;
                Cuda.ThreadFenceSystem();
                output[1] = 1;
                Cuda.NanoSleep(32u);
            }

            [CudaGlobal(Name = "partial_warp")]
            private static void PartialWarp(int* output)
            {
                int lane = Cuda.ThreadIdx.X;
                if (lane < 16)
                {
                    Cuda.SyncWarp(0x0000ffffu);
                    output[lane] = Cuda.ShuffleDownSync(
                        0x0000ffffu,
                        lane + 1,
                        1u,
                        16);
                }
                else
                {
                    output[lane] = -1;
                }
            }

            [CudaGlobal(Name = "exact_double")]
            private static void ExactDouble(
                double left,
                double right,
                double third,
                double* output)
            {
                output[0] = Cuda.DoubleAddRoundNearest(left, right);
                output[1] = Cuda.DoubleSubtractRoundNearest(left, right);
                output[2] = Cuda.DoubleMultiplyRoundNearest(left, right);
                output[3] = Cuda.DoubleDivideRoundNearest(left, right);
                output[4] = Cuda.DoubleAddRoundNearest(
                    Cuda.DoubleMultiplyRoundNearest(left, right),
                    third);
            }

            [CudaGlobal(Name = "named_math")]
            private static void NamedMath(double value, double* output)
            {
                output[0] = Cuda.Log1p(value);
                output[1] = Cuda.Sqrt(value);
                output[2] = Cuda.Exp(value);
                output[3] = Cuda.Pow(value, 3.0);
                output[4] = Cuda.NaN();
            }

            [CudaGlobal(Name = "constant_array")]
            private static void ConstantArray(int* output)
            {
                int lane = Cuda.ThreadIdx.X;
                if (lane < 3)
                    output[lane] = ConstantValues[lane];
            }

            [CudaGlobal(Name = "portable_profile_expansion")]
            private static void PortableProfileExpansion(int seed, int* output)
            {
                output[0] = PortableAlgorithm.Calculate(seed);
            }

            [CudaGlobal(Name = "parameter_span_update")]
            private static void ParameterSpanUpdate(
                int* values,
                int count,
                int replacement,
                int* output)
            {
                output[0] = ParameterViewAlgorithm.Update(
                    Cuda.Array(values, count),
                    replacement);
            }

            [CudaGlobal(Name = "parameter_range_copy")]
            private static void ParameterRangeCopy(int* values, int count, int* output)
            {
                output[0] = ParameterViewAlgorithm.CopyAndMutate(
                    Cuda.Array(values, count));
            }

            [CudaGlobal(Name = "closure_view_captures")]
            private static void ClosureViewCaptures(int* values, int count, int* output)
            {
                int[] view = Cuda.Array(values, count);
                output[0] = CapturedViewAlgorithm.Update(view);
                output[1] = CapturedViewAlgorithm.ReadOnly(view);
            }
        }
        """;
}
