using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where a remainder throws in C#, the CUDA holds a check that traps.
// Translations/CudaRemainderTests.txt holds the C# of every kernel and the CUDA it must produce.
public sealed class CudaRemainderTests
{
    private const string Pairs = nameof(CudaRemainderTests);

    [Fact]
    public void TranspileEmitsTrapForSignedMinValueRemainderMinusOne()
    {
        var result = CudaTestCompiler.Transpile(Module(string.Join("\n\n", Kernels.Values)));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(
            "if (left == (-2147483647 - 1) && right == -1)\n    {\n        __trap();\n        return 0;\n    }\n    return left % right;",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "if (left == (-9223372036854775807LL - 1LL) && right == -1LL)\n    {\n        __trap();\n        return 0LL;\n    }\n    return left % right;",
            result.Source,
            StringComparison.Ordinal);
    }

    [Fact]
    public void ManagedMinValueRemainderMinusOneThrows()
    {
        int[] ints = [int.MinValue, -1];
        long[] longs = [long.MinValue, -1];

        Assert.Throws<OverflowException>(() => ints[0] % ints[1]);
        Assert.Throws<OverflowException>(() => longs[0] % longs[1]);
    }

    public static TheoryData<string> KernelNames() => new(Kernels.Keys);

    [Theory]
    [MemberData(nameof(KernelNames))]
    public void TranslatesARemainderToTheExpectedCheckedCuda(string name)
    {
        var kernel = Kernels[name];

        CudaTranslationPairs.AssertPair(Pairs, name, kernel, CudaTestCompiler.Transpile(Module(kernel)));
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, ModuleTemplate);
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Kernels.Keys);
    }

    private static string Module(string kernels) =>
        ModuleTemplate.Replace("{{kernel}}", kernels, StringComparison.Ordinal);

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string ModuleTemplate = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class RemainderModule
        {
        {{kernel}}
        }
        """;

    private static readonly Dictionary<string, string> Kernels = new(StringComparer.Ordinal)
    {
        ["rem_i32"] = """
            [CudaGlobal(Name = "rem_i32")]
            private static void RemI32(int* left, int* right, int* result)
            {
                result[0] = left[0] % right[0];
            }
            """,
        ["remas_i32"] = """
            [CudaGlobal(Name = "remas_i32")]
            private static void RemAssignI32(int* left, int* right, int* result)
            {
                int value = left[0];
                value %= right[0];
                result[0] = value;
            }
            """,
        ["rem_i64"] = """
            [CudaGlobal(Name = "rem_i64")]
            private static void RemI64(long* left, long* right, long* result)
            {
                result[0] = left[0] % right[0];
            }
            """,
        ["remas_i64"] = """
            [CudaGlobal(Name = "remas_i64")]
            private static void RemAssignI64(long* left, long* right, long* result)
            {
                long value = left[0];
                value %= right[0];
                result[0] = value;
            }
            """,
    };
}
