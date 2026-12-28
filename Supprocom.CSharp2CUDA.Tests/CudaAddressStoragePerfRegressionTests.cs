using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaAddressStoragePerfRegressionTests
{
    private const string Header = """
        using System;
        using System.Runtime.CompilerServices;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;
        """;

    private const string DeepSource = Header + """

        [InlineArray(4)]
        public struct Vec4
        {
            private int _e0;
        }

        [StructLayout(LayoutKind.Sequential)]
        public struct Holder
        {
            public Vec4 Items;
            public int Bias;
        }

        [StructLayout(LayoutKind.Explicit)]
        public struct Overlay
        {
            [FieldOffset(0)] public int AsInt;
            [FieldOffset(0)] public float AsFloat;
        }

        [TranspileToCUDA]
        public static unsafe class DeepModule
        {
            [CudaDevice]
            private static int Accumulate(ref Holder h, int count)
            {
                var total = 0;
                var bias = h.Bias;
                for (var i = 0; i < count; i++)
                {
                    var idx = i & 3;
                    h.Items[idx] = ((Func<int, int>)(x => x + bias))(i);
                    total += h.Items[idx];
                }
                return total;
            }

            [CudaGlobal(Name = "deep_kernel")]
            public static void Run(int* output, int n)
            {
                Holder h = default;
                h.Bias = 3;
                Overlay ov = default;
                ov.AsInt = 7;
                var first = output;
                var second = output + 1;
                var (biasCopy, countCopy) = (h.Bias, n);
                if (countCopy > 1)
                {
                    var diff = Unsafe.ByteOffset(ref h.Items[0], ref h.Items[2]);
                    first[0] = Accumulate(ref h, countCopy) + ov.AsInt + biasCopy + (int)diff;
                    second[0] = first[0];
                }
                else
                {
                    first[0] = h.Items[0];
                }
            }
        }
        """;

    [Fact]
    public void DeepLoopsInlineArraysStructsAndLambdasProduceDeterministicOutput()
    {
        var options = new CudaTranspilationOptions { EmitLineDirectives = false, NewLine = "\n" };
        var first = CudaTestCompiler.Transpile(DeepSource, options);
        var second = CudaTestCompiler.Transpile(DeepSource, options);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(first.Diagnostics.Length, second.Diagnostics.Length);
        Assert.Contains("deep_kernel(", first.Source, StringComparison.Ordinal);
        Assert.Contains("Accumulate(", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InlineArrayComparisonAndPointerOrderingStillReportDiagnostics()
    {
        var distinctOrdering = CudaTestCompiler.Transpile(Header + """

            [TranspileToCUDA]
            public static unsafe class OrderingModule
            {
                [CudaGlobal(Name = "bad_order")]
                public static void BadOrder([CudaReadOnly] int* input, int* output)
                {
                    int* a = stackalloc int[2];
                    int* b = stackalloc int[2];
                    output[0] = (a < b ? 1 : 0) + input[0];
                }
            }
            """);
        CudaTestCompiler.AssertRefused(distinctOrdering, "CS2CUDA005");

        var nullOrdering = CudaTestCompiler.Transpile(Header + """

            [TranspileToCUDA]
            public static unsafe class NullOrderingModule
            {
                [CudaGlobal(Name = "bad_null_order")]
                public static void BadNullOrder([CudaReadOnly] int* p, int* output)
                {
                    int* q = null;
                    output[0] = p < q ? 1 : 0;
                }
            }
            """);
        CudaTestCompiler.AssertRefused(nullOrdering, "CS2CUDA005");

        var distinctByteOffset = CudaTestCompiler.Transpile(Header + """

            [TranspileToCUDA]
            public static unsafe class ByteOffsetModule
            {
                [CudaGlobal(Name = "bad_byte_offset")]
                public static void BadByteOffset(int* a, int* b, int* output)
                {
                    output[0] = (int)Unsafe.ByteOffset(ref a[0], ref b[0]);
                }
            }
            """);
        CudaTestCompiler.AssertRefused(distinctByteOffset, "CS2CUDA005");
    }

    [Fact]
    public void LocalAndLambdaEscapesAndInlineArrayWriteInvalidationRemainSound()
    {
        var source = Header + """

            [InlineArray(2)]
            public struct Buf2
            {
                private int _e0;
            }

            public struct Outer
            {
                public Buf2 Data;
            }

            [TranspileToCUDA]
            public static unsafe class SoundnessModule
            {
                [CudaGlobal(Name = "check_escape")]
                public static void CheckEscape(int* output, int n)
                {
                    var x = 1;
                    int Local(int v)
                    {
                        x += v;
                        return x;
                    }
                    output[0] = Local(n) + ((Func<int, int>)(v => x + v))(2);
                }

                [CudaGlobal(Name = "check_inline_write")]
                public static void CheckInlineWrite(Outer* ptr, int* output)
                {
                    ptr[0].Data[0] = 5;
                    output[0] = ptr[0].Data[0];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            NewLine = "\n"
        });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("check_escape(", result.Source, StringComparison.Ordinal);
        Assert.Contains("check_inline_write(", result.Source, StringComparison.Ordinal);
    }
}
