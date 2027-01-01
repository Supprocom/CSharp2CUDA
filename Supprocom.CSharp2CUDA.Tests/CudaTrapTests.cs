using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where a supported operation throws in C#, the CUDA holds a check that traps.
// Translations/CudaTrapTests.txt holds the C# of every kernel and the CUDA it must produce.
public sealed class CudaTrapTests
{
    private const string Pairs = nameof(CudaTrapTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesAThrowingOperationToTheExpectedCheckedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    // Forms that could throw and that have no translation, so no kernel can give a value for them.
    [Theory]
    [InlineData("int quotient = Math.DivRem(left[0], right[0], out int rest); result[0] = quotient + rest;")]
    [InlineData("result[0] = checked(left[0] + right[0]);")]
    [InlineData("result[0] = checked((short)left[0]);")]
    [InlineData("int[] values = new int[left[0]]; result[0] = values.Length;")]
    public void TranspileRefusesAThrowingFormWithoutATranslation(string body) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Module(body)));

    // The frame of the translated cases around another kernel of int.
    private static string Module(string body) =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"]
            .Replace("{{types}}", string.Empty, StringComparison.Ordinal)
            .Replace(
                "{{C#}}",
                $$"""
                [CudaGlobal(Name = "k")]
                public static void K(int* left, int* right, int* result)
                {
                    {{body}}
                }
                """,
                StringComparison.Ordinal);
}
