using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Regression tests for packed pointer inline-array base pinning and deterministic lowering.
public sealed class CudaLowererPerfRegressionTests
{
    private const string PackedInlineArrayTypes = """
        using System.Runtime.CompilerServices;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;

        [InlineArray(3)]
        public struct A3
        {
            private int e;
        }

        [StructLayout(LayoutKind.Sequential, Pack = 1)]
        public struct P
        {
            public byte B;
            public A3 Items;
        }
        """;

    private const string DeterministicModuleSource = """
        using System;
        using System.Runtime.CompilerServices;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [StructLayout(LayoutKind.Sequential, Pack = 1)]
        public struct PackedHeader
        {
            public byte Kind;
            public int Id;
        }

        public enum Mode : byte
        {
            Add = 1,
            Scale = 2
        }

        public struct Vec3
        {
            public float X;
            public float Y;
            public float Z;
        }

        [InlineArray(4)]
        public struct Lanes4
        {
            private float e;
        }

        public struct Frame
        {
            public PackedHeader Header;
            public Mode Mode;
            public Vec3 Pos;
            public Lanes4 Weights;
        }

        [TranspileToCUDA]
        public static unsafe class Module
        {
            [CudaDevice]
            static (float Sum, int Count) Accumulate(in Frame frame, float gain)
            {
                float sum = frame.Pos.X + frame.Pos.Y + frame.Pos.Z;
                int count = frame.Header.Id;
                foreach (var w in frame.Weights)
                {
                    switch (frame.Mode)
                    {
                        case Mode.Add:
                            sum += w;
                            break;
                        case Mode.Scale:
                            sum += w * gain;
                            break;
                        default:
                            goto done;
                    }
                    count++;
                }
            done:
                return (sum, count);
            }

            [CudaDevice]
            static float ProcessSlice(Span<float> values, int start, int length, Frame frame)
            {
                var window = values.Slice(start, length);
                var (sum, count) = Accumulate(in frame, 2.0f);
                for (int i = 0; i < window.Length; i++)
                    window[i] = sum + count + i;
                return sum;
            }

            [CudaDevice]
            static int SumArray(int[] items, int start, int length)
            {
                var span = items.AsSpan(start, length);
                int total = 0;
                for (int i = 0; i < span.Length; i++)
                    total += span[i];
                return total;
            }

            [CudaGlobal]
            static void Run(float* buffer, int* total, int n, Frame frame)
            {
                int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
                if (index >= n)
                    return;
                var (_, count) = Accumulate(in frame, 1.5f);
                buffer[index] = frame.Pos.X + frame.Pos.Y + frame.Pos.Z + count;
                atomicAdd(ref total[0], count);
            }
        }
        """;

    private static CudaTranspilationResult TranspileNoLines(string source) =>
        CudaTestCompiler.Transpile(
            source,
            new CudaTranspilationOptions { EmitLineDirectives = false });

    private static void AssertSucceeded(CudaTranspilationResult result) =>
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

    private static string ExtractFunctionBody(string source, string headerFragment)
    {
        var start = source.LastIndexOf(headerFragment, StringComparison.Ordinal);
        Assert.True(start >= 0, source);
        var open = source.IndexOf('{', start);
        Assert.True(open >= 0, source);
        var depth = 0;
        for (var index = open; index < source.Length; index++)
        {
            if (source[index] == '{')
                depth++;
            else if (source[index] == '}' && --depth == 0)
                return source[open..(index + 1)];
        }
        Assert.Fail($"Unclosed function body for {headerFragment}.");
        return string.Empty;
    }

    [Fact]
    public void PackedInlineArrayPointerForEachPinsBaseBeforeMutation()
    {
        var result = TranspileNoLines($$"""
            {{PackedInlineArrayTypes}}

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaDevice]
                static int Sum(P* ptr, P* other)
                {
                    int sum = 0;
                    foreach (var x in ptr->Items)
                    {
                        ptr = other;
                        sum += x;
                    }
                    return sum;
                }
            }
            """);
        AssertSucceeded(result);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var sumBody = ExtractFunctionBody(result.Source, "__device__ int Sum(");
        var pinIndex = sumBody.IndexOf("const P* csharp2cuda_temp_", StringComparison.Ordinal);
        var loopIndex = sumBody.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(pinIndex >= 0 && loopIndex > pinIndex, sumBody);
        Assert.DoesNotContain("(ptr)->Items", sumBody[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayPointerForEachPreservesConstOnReadOnlyPointer()
    {
        var result = TranspileNoLines($$"""
            {{PackedInlineArrayTypes}}

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaDevice]
                static int Sum([CudaReadOnly] P* ptr)
                {
                    int sum = 0;
                    foreach (var x in ptr->Items)
                        sum += x;
                    return sum;
                }
            }
            """);
        AssertSucceeded(result);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var sumBody = ExtractFunctionBody(result.Source, "__device__ int Sum(");
        var pinIndex = sumBody.IndexOf("const P* csharp2cuda_temp_", StringComparison.Ordinal);
        var loopIndex = sumBody.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(pinIndex >= 0 && loopIndex > pinIndex, sumBody);
        Assert.DoesNotContain("(ptr)->Items", sumBody[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArraySideEffectingPointerExpressionEvaluatedOnce()
    {
        var result = TranspileNoLines($$"""
            {{PackedInlineArrayTypes}}

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaDevice]
                static P* NextPtr(P* first, P* second, ref int calls)
                {
                    calls++;
                    return calls == 1 ? first : second;
                }

                [CudaDevice]
                static int Sum(P* first, P* second, ref int calls)
                {
                    int sum = 0;
                    foreach (var x in NextPtr(first, second, ref calls)->Items)
                        sum += x;
                    return sum;
                }
            }
            """);
        AssertSucceeded(result);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var sumBody = ExtractFunctionBody(result.Source, "__device__ int Sum(");
        var callIndex = sumBody.IndexOf("NextPtr(", StringComparison.Ordinal);
        var loopIndex = sumBody.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(callIndex >= 0 && loopIndex > callIndex, sumBody);
        Assert.DoesNotContain("NextPtr(", sumBody[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayNestedPointerForEachPinsRootPointer()
    {
        var result = TranspileNoLines($$"""
            {{PackedInlineArrayTypes}}

            [StructLayout(LayoutKind.Sequential, Pack = 1)]
            public struct Outer
            {
                public byte Tag;
                public P Inner;
            }

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaDevice]
                static int Sum(Outer* ptr, Outer* other)
                {
                    int sum = 0;
                    foreach (var x in ptr->Inner.Items)
                    {
                        ptr = other;
                        sum += x;
                    }
                    return sum;
                }
            }
            """);
        AssertSucceeded(result);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var sumBody = ExtractFunctionBody(result.Source, "__device__ int Sum(");
        var pinIndex = sumBody.IndexOf("const Outer* csharp2cuda_temp_", StringComparison.Ordinal);
        var loopIndex = sumBody.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(pinIndex >= 0 && loopIndex > pinIndex, sumBody);
        Assert.DoesNotContain("(ptr)->Inner", sumBody[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayPointerElementPinsBaseBeforeIndexMutation()
    {
        var result = TranspileNoLines($$"""
            {{PackedInlineArrayTypes}}

            [TranspileToCUDA]
            public static unsafe class Module
            {
                [CudaDevice]
                static int Pick(ref P* ptr, P* other)
                {
                    ptr = other;
                    return 1;
                }

                [CudaDevice]
                static int Read(P* ptr, P* other) => ptr->Items[Pick(ref ptr, other)];
            }
            """);
        AssertSucceeded(result);
        Assert.DoesNotContain("A3*", result.Source, StringComparison.Ordinal);
        var readBody = ExtractFunctionBody(result.Source, "__device__ int Read(");
        var pinIndex = readBody.IndexOf("P* csharp2cuda_temp_", StringComparison.Ordinal);
        var callIndex = readBody.IndexOf("Pick(", StringComparison.Ordinal);
        Assert.True(pinIndex >= 0 && callIndex > pinIndex, readBody);
        Assert.DoesNotContain("(ptr)->Items", readBody, StringComparison.Ordinal);
    }

    [Fact]
    public void LargeMultiStructMultiLoopLoweringIsDeterministic()
    {
        var first = TranspileNoLines(DeterministicModuleSource);
        var second = TranspileNoLines(DeterministicModuleSource);
        AssertSucceeded(first);
        AssertSucceeded(second);
        Assert.Equal(first.Source, second.Source);
        Assert.Contains("goto ", first.Source, StringComparison.Ordinal);
        Assert.Contains("case ", first.Source, StringComparison.Ordinal);
        Assert.Contains("default:", first.Source, StringComparison.Ordinal);
        Assert.Contains(".slice(", first.Source, StringComparison.Ordinal);
        Assert.Contains(".as_span().slice(", first.Source, StringComparison.Ordinal);
    }
}
