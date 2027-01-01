using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// One module per form, so that one form cannot hide another. Translations/CudaFormComparisonTests.txt holds the C# of
// every translated case and the CUDA it must produce.
public sealed class CudaFormComparisonTests
{
    private const string Pairs = nameof(CudaFormComparisonTests);

    private const string Table = "[CudaConstant] static readonly int[] T = [10, 20, 30, 40];";

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [InlineData("System.Span<int> s = T; s[0] = p0; return s[0];")]
    [InlineData("Write(T); return p0;")]
    public void TranspileRefusesWritesToAConstantArrayUsedAsAValue(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body, Table + " static void Write(int[] a) => a[0] = 1;"));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
    }

    [Fact]
    public void TranspileKeepsTheNameOfALocalFunctionThatCollidesWithNothing()
    {
        var cuda = CudaTestCompiler.Translate(Source("int L(int v) => v + 1; return L(p0);"));

        Assert.DoesNotContain("F_L", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("F_cs2cuda", cuda, StringComparison.Ordinal);
    }

    // The frame of the translated cases, with members before F and another body.
    private static string Source(string body, string members = "") =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"]
            .Replace("{{types}}", string.Empty, StringComparison.Ordinal)
            .Replace("\n    \n\n    public static", $"\n    {members}\n\n    public static", StringComparison.Ordinal)
            .Replace("{{C#}}", body, StringComparison.Ordinal);
}
