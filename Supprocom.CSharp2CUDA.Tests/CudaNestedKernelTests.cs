using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaNestedKernelTests.txt.
public sealed class CudaNestedKernelTests
{
    private const string NestedClass = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            internal static class Inner
            {
                private static int Twice(int value) => value * 2;

                [CudaGlobal]
                private static void Run(int* output) => output[0] = Twice(output[1]);
            }
        }
        """;

    private const string NestedTwice = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            internal static class Middle
            {
                internal static class Inner
                {
                    [CudaGlobal]
                    private static void Run(int* output) => output[0] = 1;
                }
            }
        }
        """;

    [Theory]
    [InlineData("NestedClass", NestedClass)]
    [InlineData("NestedTwice", NestedTwice)]
    public void AKernelInANestedTypeIsTranslated(string name, string csharp) =>
        CudaTranslationPairs.AssertPair(nameof(CudaNestedKernelTests), name, csharp, CudaTestCompiler.Transpile(csharp));

    [Fact]
    public void AKernelThatIsALocalFunctionIsRefused() =>
        CudaTestCompiler.AssertRefused(
            CudaTestCompiler.Transpile("""
                using Supprocom.CSharp2CUDA;

                [TranspileToCUDA]
                internal static unsafe class Module
                {
                    [CudaGlobal]
                    private static void Run(int* output)
                    {
                        [CudaGlobal]
                        static void Inner(int* other) => other[0] = 1;
                        output[0] = 1;
                    }
                }
                """),
            "CS2CUDA003");

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(nameof(CudaNestedKernelTests), ["NestedClass", "NestedTwice"]);
}
