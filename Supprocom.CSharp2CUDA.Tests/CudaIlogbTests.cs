using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaIlogbTests
{
    [Fact]
    public void ILogBMapsToHelpersThatReturnIntMaxForNaN()
    {
        var result = CudaTestCompiler.Transpile(Source);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("= csharp2cuda_f64_ilogb(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.Contains("= csharp2cuda_f32_ilogb(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.Contains("return isnan(value) ? 2147483647 : ilogb(value);", result.Source, StringComparison.Ordinal);
        Assert.Contains("return isnan(value) ? 2147483647 : ilogbf(value);", result.Source, StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaILogBMatchesManagedBitsIncludingNaNPayloads()
    {
        var result = CudaTestCompiler.Transpile(Source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        var doubles = DoubleBits().Select(BitConverter.UInt64BitsToDouble).ToArray();
        var singles = SingleBits().Select(BitConverter.UInt32BitsToSingle).ToArray();
        var doubleInput = runtime.Allocate<double>(doubles);
        var doubleOutput = runtime.Allocate<int>(new int[doubles.Length]);
        var singleInput = runtime.Allocate<float>(singles);
        var singleOutput = runtime.Allocate<int>(new int[singles.Length]);
        try
        {
            runtime.Launch("ilogb64", 1, 1, 0, doubleInput, doubleOutput, (ulong)doubles.Length);
            runtime.Launch("ilogb32", 1, 1, 0, singleInput, singleOutput, (ulong)singles.Length);

            Assert.Equal(doubles.Select(Math.ILogB).ToArray(), runtime.Read<int>(doubleOutput, doubles.Length));
            Assert.Equal(singles.Select(MathF.ILogB).ToArray(), runtime.Read<int>(singleOutput, singles.Length));
        }
        finally
        {
            runtime.Free(singleOutput);
            runtime.Free(singleInput);
            runtime.Free(doubleOutput);
            runtime.Free(doubleInput);
        }
    }

    private static SortedSet<ulong> DoubleBits()
    {
        var doubleBits = new SortedSet<ulong>();
        foreach (var sign in new[] { 0UL, 1UL << 63 })
        {
            for (var bit = 0; bit < 63; bit++)
            {
                var power = 1UL << bit;
                doubleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            for (var exponent = 1UL; exponent <= 2046; exponent++)
            {
                var power = exponent << 52;
                doubleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            doubleBits.UnionWith(
            [
                sign, sign | 0x7FEFFFFFFFFFFFFFUL, sign | 0x7FF0000000000000UL, sign | 0x000FFFFFFFFFFFFFUL,
                sign | 0x3FF0000000000000UL, sign | 0x7FF8000000000000UL, sign | 0x7FF0000000000001UL,
                sign | 0x7FFFFFFFFFFFFFFFUL, sign | 0x7FF8000000001234UL, sign | 0x7FF4000000000000UL
            ]);
        }
        return doubleBits;
    }

    private static SortedSet<uint> SingleBits()
    {
        var singleBits = new SortedSet<uint>();
        foreach (var sign in new[] { 0U, 1U << 31 })
        {
            for (var bit = 0; bit < 31; bit++)
            {
                var power = 1U << bit;
                singleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            for (var exponent = 1U; exponent <= 254; exponent++)
            {
                var power = exponent << 23;
                singleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            singleBits.UnionWith(
            [
                sign, sign | 0x7F7FFFFFU, sign | 0x7F800000U, sign | 0x007FFFFFU, sign | 0x3F800000U,
                sign | 0x7FC00000U, sign | 0x7F800001U, sign | 0x7FFFFFFFU, sign | 0x7FC01234U, sign | 0x7FA00000U
            ]);
        }
        return singleBits;
    }

    private const string Source = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class IlogbModule
        {
            [CudaGlobal(Name = "ilogb64")]
            private static void Ilogb64(double* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                    output[i] = Math.ILogB(input[i]);
            }

            [CudaGlobal(Name = "ilogb32")]
            private static void Ilogb32(float* input, int* output, int count)
            {
                for (int i = 0; i < count; i++)
                    output[i] = MathF.ILogB(input[i]);
            }
        }
        """;
}
