using Microsoft.CodeAnalysis;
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
        var result = CudaTestCompiler.Transpile(Module(string.Join("\n\n", Read, Loop, RefReadOnly)));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ __constant__ int Table[4] = { 10, 20, 30, 40 };", result.Source, StringComparison.Ordinal);
        Assert.Contains(") >= 4ULL", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileEmitsNoCheckForAnIndexRoslynProvesInRange()
    {
        var result = CudaTestCompiler.Transpile(InRangeIndexSource);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("(Table)[0]", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Table)[3]", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(">= 4ULL", result.Source, StringComparison.Ordinal);
    }

    public static TheoryData<string> KernelNames() => new(Kernels.Keys);

    // A read that C# guards is checked inside the guard, so the check does not run where C# never reads.
    [Theory]
    [MemberData(nameof(KernelNames))]
    public void TranslatesAConstantArrayReadToTheExpectedCuda(string name)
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
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantArrayModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

        {{kernel}}
        }
        """;

    private const string Read = """
        [CudaGlobal(Name = "c_read")]
        private static void Read(int* index, int* unused, int* result)
        {
            result[0] = Table[index[0]];
        }
        """;

    private const string Loop = """
        [CudaGlobal(Name = "c_loop")]
        private static void Loop(int* count, int* unused, int* result)
        {
            int sum = 0;
            for (int i = 0; i < count[0]; i++)
                sum += Table[i];
            result[0] = sum;
        }
        """;

    private const string RefReadOnly = """
        [CudaGlobal(Name = "c_ref_readonly")]
        private static void RefReadOnly(int* index, int* unused, int* result)
        {
            ref readonly int element = ref Table[index[0]];
            result[0] = element;
        }
        """;

    private const string FromEnd = """
        [CudaGlobal(Name = "c_from_end")]
        private static void FromEnd(int* index, int* unused, int* result)
        {
            result[0] = Table[^index[0]];
        }
        """;

    private const string Ternary = """
        [CudaGlobal(Name = "g_ternary")]
        private static void Ternary(int* index, int* unused, int* result)
        {
            int i = index[0];
            result[0] = i < 4 ? Table[i] : 0;
        }
        """;

    private const string And = """
        [CudaGlobal(Name = "g_and")]
        private static void And(int* index, int* unused, int* result)
        {
            int i = index[0];
            result[0] = i < 4 && Table[i] > 0 ? 1 : 0;
        }
        """;

    private const string Or = """
        [CudaGlobal(Name = "g_or")]
        private static void Or(int* index, int* unused, int* result)
        {
            int i = index[0];
            result[0] = i >= 4 || Table[i] > 15 ? 1 : 0;
        }
        """;

    private const string While = """
        [CudaGlobal(Name = "g_while")]
        private static void While(int* index, int* unused, int* result)
        {
            int i = index[0];
            while (i < 4 && Table[i] != 0)
                i++;
            result[0] = i;
        }
        """;

    private const string Switch = """
        [CudaGlobal(Name = "g_switch")]
        private static void Switch(int* index, int* unused, int* result)
        {
            int i = index[0];
            switch (i < 4 ? 1 : 0)
            {
                case 1:
                    result[0] = Table[i];
                    break;
                default:
                    result[0] = -1;
                    break;
            }
        }
        """;

    private const string SwitchExpression = """
        [CudaGlobal(Name = "g_switch_expression")]
        private static void SwitchExpression(int* index, int* unused, int* result)
        {
            int i = index[0];
            result[0] = (i < 4 ? 1 : 0) switch { 1 => Table[i], _ => -1 };
        }
        """;

    private const string For = """
        [CudaGlobal(Name = "g_for")]
        private static void For(int* index, int* unused, int* result)
        {
            int sum = 0;
            for (int i = index[0]; i < 4; i++)
                sum += Table[i];
            result[0] = sum;
        }
        """;

    private const string ConstantOutOfRange = """
        [CudaGlobal(Name = "c_constant_out_of_range")]
        private static void OutOfRange(int* index, int* unused, int* result)
        {
            result[0] = Table[4];
        }
        """;

    private const string InRangeIndexSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantIndexModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "c_constant_in_range")]
            private static void InRange(int* index, int* unused, int* result)
            {
                result[0] = Table[0] + Table[3];
            }
        }
        """;

    private static readonly Dictionary<string, string> Kernels = new(StringComparer.Ordinal)
    {
        ["c_read"] = Read,
        ["c_loop"] = Loop,
        ["c_ref_readonly"] = RefReadOnly,
        ["c_from_end"] = FromEnd,
        ["g_ternary"] = Ternary,
        ["g_and"] = And,
        ["g_or"] = Or,
        ["g_while"] = While,
        ["g_switch"] = Switch,
        ["g_switch_expression"] = SwitchExpression,
        ["g_for"] = For,
        ["c_constant_out_of_range"] = ConstantOutOfRange,
    };
}
