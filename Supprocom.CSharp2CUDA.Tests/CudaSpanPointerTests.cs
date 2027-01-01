using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// new Span<T>(pointer, length): C# takes the pointer as void*, which must not lose that it may only be read.
// Translations/CudaSpanPointerTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaSpanPointerTests
{
    private const string Pairs = nameof(CudaSpanPointerTests);

    [Theory]
    [InlineData("var s = new Span<int>(input, 2);")]
    [InlineData("var s = new Span<int>(input + 1, 1);")]
    [InlineData("var s = new Span<int>((void*)input, 2);")]
    [InlineData("var s = new Span<byte>((byte*)input, 8);")]
    [InlineData("int* q = input; var s = new Span<int>(q, 2);")]
    [InlineData("var s = new Span<int>(result[0] == 0 ? input : input + 1, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { 0 => input, _ => input + 1 }, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { < 1 => input, _ => input + 1 }, 1);")]
    public void TranspileRefusesAWritableSpanOverAReadOnlyPointer(string declaration)
    {
        var source = CudaTranslationPairs.InFrame(Pairs, declaration + " result[0] = s.Length;");

        AssertRefused(Transpile(source), "CS2CUDA031");
    }

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesASpanOverAPointerToTheExpectedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);
}
