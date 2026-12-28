using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaMathNameTests.txt.
public sealed class CudaMathNameTests
{
    private const string DeviceFunctions = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaDevice]
            private static float sin(float value) => value;

            [CudaDevice]
            private static double atan2(double y, double x) => y + x;

            [CudaDevice]
            private static float expf(float value) => value + 1f;

            [CudaDevice]
            private static int max(int left, int right) => left;

            [CudaGlobal]
            private static void Run(float* output) =>
                output[0] = sin(output[1]) + (float)atan2(1.0, 2.0) + expf(output[2]) + max(1, 2);
        }
        """;

    [Fact]
    public void ADeviceFunctionNamedLikeOneOfCudaGetsANameOfItsOwn() =>
        CudaTranslationPairs.AssertPair(
            nameof(CudaMathNameTests),
            "DeviceFunctions",
            DeviceFunctions,
            CudaTestCompiler.Transpile(DeviceFunctions));

    [Theory]
    [InlineData("[CudaDevice(Name = \"cos\")] private static float Own(float value) => value;")]
    [InlineData("[CudaGlobal] private static unsafe void sinf(float* output) => output[0] = 1f;")]
    [InlineData("[CudaGlobal(Name = \"round\")] private static unsafe void Own(float* output) => output[0] = 1f;")]
    public void ANameOfCudaThatTheSourceMustKeepIsRefused(string member) =>
        CudaTestCompiler.AssertRefused(
            CudaTestCompiler.Transpile($$"""
                using Supprocom.CSharp2CUDA;

                [TranspileToCUDA]
                internal static class Module
                {
                    {{member}}
                }
                """),
            "CS2CUDA010");

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(nameof(CudaMathNameTests), ["DeviceFunctions"]);
}
