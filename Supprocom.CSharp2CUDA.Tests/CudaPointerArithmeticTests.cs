using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// ++, --, +=, -=, + and - on pointers, with int, uint, long and ulong offsets.
// The C# of each case reads through the pointer or takes an address difference; it never returns an address.
// Translations/CudaPointerArithmeticTests.txt holds the C# of every case and the CUDA it must produce.
public sealed class CudaPointerArithmeticTests
{
    private const string Pairs = nameof(CudaPointerArithmeticTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranspileAcceptsTheCase(string name) =>
        CudaTestCompiler.Translate(CudaTranslationPairs.Source(Pairs, name));
}
