using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMisalignedMessageTests
{
    [Theory]
    [InlineData("Bump(ref pair.Right);")]
    [InlineData("Set(out pair.Right);")]
    public void TheRefusalOfAMisalignedMemberSaysWhatToWrite(string statement)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                [StructLayout(LayoutKind.Sequential, Pack = 1)]
                private struct Pair
                {
                    public byte Left;
                    public int Right;
                }

                private static void Bump(ref int value) => value++;

                private static void Set(out int value) => value = 1;

                [CudaGlobal]
                private static void Run(int* output)
                {
                    Pair pair = default;
                    {{statement}}
                    output[0] = pair.Right;
                }
            }
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA064");
        Assert.Contains(
            result.Diagnostics,
            static item => item.ToString().Contains(
                "'pair.Right' is not aligned to its size in its packed layout, so CUDA cannot use an address of it. " +
                "Use a local copy and assign it back: 'var copy = pair.Right;', pass 'ref copy' or use the copy, " +
                "then 'pair.Right = copy;'.",
                StringComparison.Ordinal));
    }
}
