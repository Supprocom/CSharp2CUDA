using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaConstantArrayTests
{
    private static readonly int[] Table = [10, 20, 30, 40];

    [Fact]
    public void TranspileChecksVariableConstantArrayIndexesAndKeepsTheTableInConstantMemory()
    {
        var result = CudaTestCompiler.Transpile(KernelSource);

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

    [CudaFact]
    public void CudaConstantArrayReadsMatchManagedForIndexesInRange()
    {
        var result = CudaTestCompiler.Transpile(KernelSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var index in new[] { 0, 1, Table.Length - 1 })
        {
            Assert.Equal(Table[index], Run(runtime, "c_read", index));
            Assert.Equal(Table[index], Run(runtime, "c_ref_readonly", index));
        }
        foreach (var count in new[] { 0, 1, Table.Length })
            Assert.Equal(Table.Take(count).Sum(), Run(runtime, "c_loop", count));
    }

    // Own module: on 0.3.5 this form does not compile in NVRTC ((Table).get_length() on a raw array); the fix makes it work.
    [CudaFact]
    public void CudaConstantArrayFromEndReadsMatchManagedForIndexesInRange()
    {
        var result = CudaTestCompiler.Transpile(FromEndSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var fromEnd in new[] { 1, Table.Length })
            Assert.Equal(Table[^fromEnd], Run(runtime, "c_from_end", fromEnd));
    }

    [CudaFact]
    public void CudaConstantArrayChecksDoNotFireWhereManagedCodeNeverReads()
    {
        var result = CudaTestCompiler.Transpile(GuardedSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var index in new[] { 0, 1, 2, 3, 4, 5, 100, int.MaxValue })
        {
            Assert.Equal(index < 4 ? Table[index] : 0, Run(runtime, "g_ternary", index));
            Assert.Equal(index < 4 && Table[Math.Min(index, 3)] > 0 ? 1 : 0, Run(runtime, "g_and", index));
            Assert.Equal(index >= 4 || Table[index] > 15 ? 1 : 0, Run(runtime, "g_or", index));
            Assert.Equal(Math.Max(index, 4), Run(runtime, "g_while", index));
            Assert.Equal(index < 4 ? Table[index] : -1, Run(runtime, "g_switch", index));
            Assert.Equal(index < 4 ? Table[index] : -1, Run(runtime, "g_switch_expression", index));
            Assert.Equal(index < 4 ? Table.Skip(index).Sum() : 0, Run(runtime, "g_for", index));
        }
    }

    [CudaTheory]
    [InlineData("c_read", -1)]
    [InlineData("c_read", 4)]
    [InlineData("c_read", 5)]
    [InlineData("c_read", 1000)]
    [InlineData("c_read", int.MinValue)]
    [InlineData("c_read", int.MaxValue)]
    [InlineData("c_from_end", 0)]
    [InlineData("c_from_end", 5)]
    [InlineData("c_from_end", -1)]
    [InlineData("c_from_end", int.MinValue)]
    [InlineData("c_loop", 5)]
    [InlineData("c_ref_readonly", 4)]
    [InlineData("c_ref_readonly", int.MinValue)]
    public async Task CudaConstantArrayReadOutOfRangeTrapsTheLaunch(string kernel, int argument)
    {
        Assert.ThrowsAny<Exception>(() => ManagedRun(kernel, argument));
        var result = CudaTestCompiler.Transpile(SourceFor(kernel));
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, kernel, argument).ConfigureAwait(false);

        CudaTrapChild.AssertTrapped(line);
    }

    [CudaFact]
    public async Task CudaConstantArrayConstantIndexOutOfRangeTrapsTheLaunch()
    {
        var result = CudaTestCompiler.Transpile(OutOfRangeIndexSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, "c_constant_out_of_range", 0).ConfigureAwait(false);

        Assert.StartsWith("error ", line, StringComparison.Ordinal);
    }

    private static string SourceFor(string kernel) => string.Equals(kernel, "c_from_end", StringComparison.Ordinal) ? FromEndSource : KernelSource;

    private static int ManagedRun(string kernel, int argument)
    {
        switch (kernel)
        {
            case "c_read":
            case "c_ref_readonly":
                return Table[argument];
            case "c_from_end":
                return Table[^argument];
            default:
                return Enumerable.Range(0, argument).Sum(static index => Table[index]);
        }
    }

    private static int Run(CudaTestRuntime runtime, string kernel, int argument)
    {
        var input = runtime.Allocate<int>([argument]);
        var unused = runtime.Allocate<int>([0]);
        var output = runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, input, unused, output);
            return runtime.Read<int>(output, 1)[0];
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(unused);
            runtime.Free(input);
        }
    }

    private static Task<string> RunChildAsync(string source, string kernel, int argument) =>
        CudaTrapChild.RunAsync(source, kernel, "32", argument, 0, TimeSpan.FromSeconds(300));

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string KernelSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantArrayModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "c_read")]
            private static void Read(int* index, int* unused, int* result)
            {
                result[0] = Table[index[0]];
            }

            [CudaGlobal(Name = "c_loop")]
            private static void Loop(int* count, int* unused, int* result)
            {
                int sum = 0;
                for (int i = 0; i < count[0]; i++)
                    sum += Table[i];
                result[0] = sum;
            }

            [CudaGlobal(Name = "c_ref_readonly")]
            private static void RefReadOnly(int* index, int* unused, int* result)
            {
                ref readonly int element = ref Table[index[0]];
                result[0] = element;
            }
        }
        """;

    private const string FromEndSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantFromEndModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "c_from_end")]
            private static void FromEnd(int* index, int* unused, int* result)
            {
                result[0] = Table[^index[0]];
            }
        }
        """;

    // Every read here is guarded the way C# guards it: the check must not fire where C# never reads.
    private const string GuardedSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantGuardedModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "g_ternary")]
            private static void Ternary(int* index, int* unused, int* result)
            {
                int i = index[0];
                result[0] = i < 4 ? Table[i] : 0;
            }

            [CudaGlobal(Name = "g_and")]
            private static void And(int* index, int* unused, int* result)
            {
                int i = index[0];
                result[0] = i < 4 && Table[i] > 0 ? 1 : 0;
            }

            [CudaGlobal(Name = "g_or")]
            private static void Or(int* index, int* unused, int* result)
            {
                int i = index[0];
                result[0] = i >= 4 || Table[i] > 15 ? 1 : 0;
            }

            [CudaGlobal(Name = "g_while")]
            private static void While(int* index, int* unused, int* result)
            {
                int i = index[0];
                while (i < 4 && Table[i] != 0)
                    i++;
                result[0] = i;
            }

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

            [CudaGlobal(Name = "g_switch_expression")]
            private static void SwitchExpression(int* index, int* unused, int* result)
            {
                int i = index[0];
                result[0] = (i < 4 ? 1 : 0) switch { 1 => Table[i], _ => -1 };
            }

            [CudaGlobal(Name = "g_for")]
            private static void For(int* index, int* unused, int* result)
            {
                int sum = 0;
                for (int i = index[0]; i < 4; i++)
                    sum += Table[i];
                result[0] = sum;
            }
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

    private const string OutOfRangeIndexSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConstantIndexModule
        {
            [CudaConstant]
            private static readonly int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "c_constant_out_of_range")]
            private static void OutOfRange(int* index, int* unused, int* result)
            {
                result[0] = Table[4];
            }
        }
        """;
}
