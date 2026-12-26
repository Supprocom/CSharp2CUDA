using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaArgListTests
{
    [Theory]
    [InlineData("output[0] = First(output[1], __arglist(output[2]));")]
    [InlineData("output[0] = First(output[1], __arglist());")]
    [InlineData("output[0] = new Holder(output[1], __arglist(output[2])).Value;")]
    public void ArgListIsRefusedByName(string statement)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            internal struct Holder
            {
                public int Value;
                public Holder(int value, __arglist) { Value = value; }
            }

            [TranspileToCUDA]
            internal static unsafe class ArgListModule
            {
                private static int First(int value, __arglist) => value;

                [CudaGlobal]
                private static void Run(int* output)
                {
                    {{statement}}
                }
            }
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.Contains(
            result.Diagnostics,
            static item => item.ToString().Contains("'__arglist'", StringComparison.Ordinal));
    }
}
