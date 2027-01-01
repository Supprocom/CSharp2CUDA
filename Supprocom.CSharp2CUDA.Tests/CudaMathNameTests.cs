using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaMathNameTests.txt.
public sealed class CudaMathNameTests
{
    private const string Pairs = nameof(CudaMathNameTests);

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void ADeviceFunctionNamedLikeOneOfCudaGetsANameOfItsOwn(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [InlineData("[CudaDevice(Name = \"cos\")] private static float Own(float value) => value;")]
    [InlineData("[CudaGlobal] private static unsafe void sinf(float* output) => output[0] = 1f;")]
    [InlineData("[CudaGlobal(Name = \"round\")] private static unsafe void Own(float* output) => output[0] = 1f;")]
    public void ANameOfCudaThatTheSourceMustKeepIsRefused(string member) =>
        AssertRefused(
            Transpile($$"""
                using Supprocom.CSharp2CUDA;

                [TranspileToCUDA]
                internal static class Module
                {
                    {{member}}
                }
                """),
            "CS2CUDA010");
}
