using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Source that the translator read past without a record.
public sealed class CudaDroppedInputTests
{
    [Theory]
    [InlineData("result[0] = First(input[0], __arglist(input[1]));")]
    [InlineData("result[0] = new Holder(input[0], __arglist(input[1])).Value;")]
    public void TranspileRefusesAValuePassedThroughArgList(string statement)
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

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    {{statement}}
                }
            }
            """);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static diagnostic => diagnostic.Id == "CS2CUDA005");
    }

    // The indexer's parameter is written through its address after C# has read it.
    [Fact]
    public void TranspileSavesAParameterThatAnExpressionBodiedIndexerChanges()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;

            internal struct Cell
            {
                public unsafe int this[int index] => index + Bump(&index);

                private static unsafe int Bump(int* value)
                {
                    *value += 100;
                    return 0;
                }
            }

            [TranspileToCUDA]
            internal static unsafe class IndexerModule
            {
                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    Cell cell = default;
                    result[0] = cell[input[0]];
                }
            }
            """);

        Assert.True(result.Succeeded, string.Join('\n', result.Diagnostics));
        Assert.Matches(@"int csharp2cuda_temp_\d+ = index;", result.Source);
    }
}
