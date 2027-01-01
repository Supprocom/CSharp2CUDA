using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaDeviceBoundaryTranslationTests.txt holds the C# of every case and the CUDA it must produce.
public sealed class CudaDeviceBoundaryTranslationTests
{
    private const string Pairs = nameof(CudaDeviceBoundaryTranslationTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Fact]
    public void TranspileAcceptsFixedPointerStorageAtExternalDeviceBoundary()
    {
        var source = CudaTranslationPairs.Source(Pairs, "external_device_function_and_fixed_pointer_storage");

        var result = CudaTestCompiler.Transpile(source, path: "ExternalDeviceConsumerModule.cs");
        var cuda = CudaTestCompiler.Translated(result);

        CudaTestCompiler.AssertContains(cuda, "_storage[3]", "external_operation_dispatch");
    }
}
