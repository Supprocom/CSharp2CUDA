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
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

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
            public static int Update(Span<int> values, int replacement)
            {
                Span<int> all = values;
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
                int lane = (int)threadIdx.x;
                ref int sharedTotal = ref shared<int>("shared_total");
                Span<int> sharedValues = sharedArray<int>("shared_values", 8);
                sharedValues[lane] = lane + 1;
                if (lane == 0)
                    sharedTotal = 0;
                __syncthreads();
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
                int lane = (int)threadIdx.x;
                Span<double> doubles = sharedDynamic<double>();
                Span<int> integers = sharedDynamic<int>();
                doubles[lane] = lane + 0.5;
                integers[lane] = lane * 2;
                __syncthreads();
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
                int lane = (int)threadIdx.x;
                atomicAdd(ref signed32[0], 1);
                atomicExch(ref signed32[1], 7);
                atomicCAS(ref signed32[2], 0, 9);
                atomicXor(ref signed32[3], 1);
                atomicMin(ref signed32[4], lane);

                atomicAdd(ref unsigned32[0], 1u);
                atomicExch(ref unsigned32[1], 7u);
                atomicCAS(ref unsigned32[2], 0u, 9u);
                atomicXor(ref unsigned32[3], 1u);
                atomicMin(ref unsigned32[4], (uint)lane);

                atomicAdd(ref *(ulong*)&signed64[0], 1UL);
                atomicExch(ref *(ulong*)&signed64[1], 7UL);
                atomicCAS(ref *(ulong*)&signed64[2], 0UL, 9UL);
                atomicXor(ref *(ulong*)&signed64[3], 1UL);
                atomicMin(ref signed64[4], (long)lane);

                atomicAdd(ref unsigned64[0], 1UL);
                atomicExch(ref unsigned64[1], 7UL);
                atomicCAS(ref unsigned64[2], 0UL, 9UL);
                atomicXor(ref unsigned64[3], 1UL);
                atomicMin(ref unsigned64[4], (ulong)(uint)lane);
            }

            [CudaGlobal(Name = "device_checkpoint")]
            private static void DeviceCheckpoint(int* output)
            {
                output[0] = 42;
                __threadfence();
                output[1] = 1;
                __nanosleep(32u);
            }

            [CudaGlobal(Name = "system_checkpoint")]
            private static void SystemCheckpoint(int* output)
            {
                output[0] = 84;
                __threadfence_system();
                output[1] = 1;
                __nanosleep(32u);
            }

            [CudaGlobal(Name = "partial_warp")]
            private static void PartialWarp(int* output)
            {
                int lane = (int)threadIdx.x;
                if (lane < 16)
                {
                    __syncwarp(0x0000ffffu);
                    output[lane] = __shfl_down_sync(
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
                output[0] = left + right;
                output[1] = left - right;
                output[2] = left * right;
                output[3] = left / right;
                output[4] = (left * right) + third;
            }

            [CudaGlobal(Name = "named_math")]
            private static void NamedMath(double value, double* output)
            {
                output[0] = log1p(value);
                output[1] = Math.Sqrt(value);
                output[2] = exp(value);
                output[3] = pow(value, 3.0);
                output[4] = double.NaN;
            }

            [CudaGlobal(Name = "constant_array")]
            private static void ConstantArray(int* output)
            {
                int lane = (int)threadIdx.x;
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
                    new Span<int>(values, count),
                    replacement);
            }

            [CudaGlobal(Name = "parameter_range_copy")]
            private static void ParameterRangeCopy(int* values, int count, int* output)
            {
                Span<int> span = new Span<int>(values, count);
                int[] copy = [span[0], span[1], span[2], span[3]];
                output[0] = ParameterViewAlgorithm.CopyAndMutate(copy);
            }

            [CudaGlobal(Name = "closure_view_captures")]
            private static void ClosureViewCaptures(int* values, int count, int* output)
            {
                Span<int> span = new Span<int>(values, count);
                int[] view = [span[0], span[1], span[2], span[3]];
                output[0] = CapturedViewAlgorithm.Update(view);
                output[1] = CapturedViewAlgorithm.ReadOnly(view);
            }
        }
        """;
}
