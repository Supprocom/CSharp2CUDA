using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaNestedKernelTests.txt.
public sealed class CudaNestedKernelTests
{
    private const string Pairs = nameof(CudaNestedKernelTests);

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void AKernelInANestedTypeIsTranslated(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Fact]
    public void AKernelThatIsALocalFunctionIsRefused() =>
        AssertRefused(
            Transpile("""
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
}
