using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where a remainder throws in C#, the CUDA holds a check that traps.
// Translations/CudaRemainderTests.txt holds the C# of every kernel and the CUDA it must produce.
public sealed class CudaRemainderTests
{
    private const string Pairs = nameof(CudaRemainderTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesARemainderToTheExpectedCheckedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    [Fact]
    public void TranspileEmitsTrapForSignedMinValueRemainderMinusOne()
    {
        var entries = CudaTranslationPairs.Read(Pairs);
        var kernels = entries.Where(static entry => entry.Key.StartsWith("case ", StringComparison.Ordinal))
            .Select(static entry => entry.Value["C#"]);

        var cuda = CudaTestCompiler.Translate(
            entries["frame"]["C#"].Replace("{{C#}}", string.Join("\n\n", kernels), StringComparison.Ordinal));

        CudaTestCompiler.AssertContains(
            cuda,
            "if (left == (-2147483647 - 1) && right == -1)\n    {\n        __trap();\n        return 0;\n    }\n    return left % right;",
            "if (left == (-9223372036854775807LL - 1LL) && right == -1LL)\n    {\n        __trap();\n        return 0LL;\n    }\n    return left % right;");
    }

    [Fact]
    public void ManagedMinValueRemainderMinusOneThrows()
    {
        int[] ints = [int.MinValue, -1];
        long[] longs = [long.MinValue, -1];

        Assert.Throws<OverflowException>(() => ints[0] % ints[1]);
        Assert.Throws<OverflowException>(() => longs[0] % longs[1]);
    }
}
