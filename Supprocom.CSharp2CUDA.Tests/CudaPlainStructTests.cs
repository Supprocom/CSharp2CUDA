using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The expected CUDA of each case is in Translations/CudaPlainStructTests.txt.
public sealed class CudaPlainStructTests
{
    private const string Pairs = nameof(CudaPlainStructTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void OrdinaryCSharpOfAStructIsTranslated(string name) => CudaTranslationPairs.AssertPair(Pairs, name);
}
