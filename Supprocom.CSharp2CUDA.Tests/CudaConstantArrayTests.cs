using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaConstantArrayTests.txt holds the C# of every kernel that reads a constant array and the CUDA it
// must produce.
public sealed class CudaConstantArrayTests
{
    private const string Pairs = nameof(CudaConstantArrayTests);

    [Fact]
    public void TranspileChecksVariableConstantArrayIndexesAndKeepsTheTableInConstantMemory()
    {
        var entries = CudaTranslationPairs.Read(Pairs);
        string[] names = ["c_read", "c_loop", "c_ref_readonly"];
        var kernels = string.Join("\n\n", names.Select(name => entries["case " + name]["C#"]));

        var source = entries["frame"]["C#"].Replace("{{C#}}", kernels, StringComparison.Ordinal);
        var cuda = CudaTestCompiler.Translate(source);

        CudaTestCompiler.AssertContains(
            cuda,
            "__device__ __constant__ int Table[4] = { 10, 20, 30, 40 };",
            ") >= 4ULL");
    }

    [Fact]
    public void TranspileEmitsNoCheckForAnIndexRoslynProvesInRange()
    {
        var cuda = CudaTestCompiler.TranslateModule("""
        [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "c_constant_in_range")]
            private static void InRange(int* index, int* unused, int* result)
            {
                result[0] = Table[0] + Table[3];
            }
            """);

        CudaTestCompiler.AssertContains(cuda, "(Table)[0]", "(Table)[3]");
        Assert.DoesNotContain(">= 4ULL", cuda, StringComparison.Ordinal);
    }

    // A read that C# guards is checked inside the guard, so the check does not run where C# never reads.
    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesAConstantArrayReadToTheExpectedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);
}
