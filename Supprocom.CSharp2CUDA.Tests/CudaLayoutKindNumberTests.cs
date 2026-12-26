using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaLayoutKindNumberTests
{
    // A number binds to the constructor of StructLayoutAttribute that takes a short. 3 is LayoutKind.Auto, and .NET
    // then places the fields as it likes.
    [Theory]
    [InlineData("3")]
    [InlineData("(short)3")]
    [InlineData("(LayoutKind)3")]
    public void AnAutomaticLayoutIsRefusedHoweverItIsWritten(string layout)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                [StructLayout({{layout}})]
                private struct Pair
                {
                    public byte Left;
                    public int Right;
                }

                [CudaGlobal]
                private static void Run(int* output)
                {
                    Pair pair = default;
                    pair.Right = output[0];
                    output[1] = pair.Right;
                }
            }
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA032");
        Assert.Contains(
            result.Diagnostics,
            static item => item.ToString().Contains("automatic layout is not supported", StringComparison.Ordinal));
    }
}
