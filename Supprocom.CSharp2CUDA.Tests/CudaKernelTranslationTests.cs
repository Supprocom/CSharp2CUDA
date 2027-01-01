using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaKernelTranslationTests.txt holds the C# of every case and the CUDA it must produce.
public sealed class CudaKernelTranslationTests
{
    private const string Pairs = nameof(CudaKernelTranslationTests);
    private const string ModuleName = "shared_atomic_fence_warp_math_constant_and_view_kernels";

    [Fact]
    public void TranspileProducesCombinedPortableProfileExpansionKernel()
    {
        var cuda = CudaTestCompiler.Translate(CudaTranslationPairs.Source(Pairs, ModuleName));

        CudaTestCompiler.AssertContains(
            cuda,
            "portable_profile_expansion",
            "PortableScore score = cs2cuda_",
            "csharp2cuda_copy_array",
            ".as_span()",
            "csharp2cuda_array_view<int> values",
            "csharp2cuda_array_view<int> copy = csharp2cuda_copy_array",
            "csharp2cuda_array_view<int>* csharp2cuda_capture_values",
            "csharp2cuda_array_view<int>* csharp2cuda_capture_alias",
            "csharp2cuda_readonly_array_view<int> csharp2cuda_capture_values");
        Assert.DoesNotContain("PortableScore score = seed;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
    }

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesTheKernelModuleToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);
}
