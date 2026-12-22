using System.Diagnostics;
using System.Globalization;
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

    [Fact]
    public void TranspileChecksRuntimeArrayParameterIndexesAgainstTheLengthSymbol()
    {
        var result = CudaTestCompiler.Transpile(
            ParameterSource,
            new CudaTranspilationOptions { RuntimeParameters = ["ParameterArrayModule.Table"] });

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(">= (unsigned long long)(Table_length)", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_index_from_end(Table_length, ", result.Source, StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaArrayParameterFromEndReadsMatchManagedForIndexesInRange()
    {
        var result = CudaTestCompiler.Transpile(ParameterSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var fromEnd in new[] { 1, Table.Length })
            Assert.Equal(Table[^fromEnd], Run(runtime, "p_from_end", fromEnd));
    }

    [Theory]
    [InlineData(false, "(Table, 4)")]
    [InlineData(true, "(Table, Table_length)")]
    public void TranspileGivesAnArrayParameterUsedAsAValueItsLength(bool runtimeParameter, string view)
    {
        var result = CudaTestCompiler.Transpile(
            ParameterValueSource,
            runtimeParameter ? new CudaTranspilationOptions { RuntimeParameters = ["ParameterValueModule.Table"] } : null);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("csharp2cuda_readonly_array_view<int>" + view, result.Source, StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaArrayParameterUsedAsAValueMatchesManaged()
    {
        var result = CudaTestCompiler.Transpile(ParameterValueSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var index in new[] { 0, Table.Length - 1 })
        {
            var expected = Table.Length;
            foreach (var item in Table)
                expected = expected * 31 + item;
            expected = expected * 31 + Table[index];
            foreach (var item in Table[1..3])
                expected = expected * 31 + item;
            expected = expected * 31 + Table.Aggregate(0, static (total, item) => total * 31 + item);
            Assert.Equal(expected, Run(runtime, "p_value", index));
        }
    }

    // An array or span parameter passed by reference has no translation, whatever the argument is.
    [Theory]
    [InlineData("[CudaConstant] private static readonly int[] Table = [10, 20];", "in int[]", "Table")]
    [InlineData("[CudaConstant] private static readonly int[] Table = [10, 20];", "in int[]", "in Table")]
    [InlineData("[CudaParameter] public static int[] Table = [10, 20];", "in int[]", "Table")]
    [InlineData("[CudaParameter] public static int[] Table = [10, 20];", "ref readonly int[]", "in Table")]
    public void TranspileRefusesAnArrayParameterPassedByReference(string field, string parameter, string argument)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class ArrayByReferenceModule
            {
                {{field}}

                [CudaDevice]
                private static int Read({{parameter}} values)
                {
                    return values.Length;
                }

                [CudaGlobal(Name = "k")]
                private static void Run(int* result)
                {
                    result[0] = Read({{argument}});
                }
            }
            """);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA005", StringComparison.Ordinal));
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
    [InlineData("p_read", 4)]
    public async Task CudaConstantArrayReadOutOfRangeTrapsTheLaunch(string kernel, int argument)
    {
        Assert.ThrowsAny<Exception>(() => ManagedRun(kernel, argument));
        var result = CudaTestCompiler.Transpile(SourceFor(kernel));
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, kernel, argument).ConfigureAwait(false);

        Assert.StartsWith("error ", line, StringComparison.Ordinal);
        Assert.True(
            line.EndsWith(" cuCtxSynchronize", StringComparison.Ordinal) ||
            line.EndsWith(" cuLaunchKernel", StringComparison.Ordinal),
            line);
    }

    [CudaFact]
    public async Task CudaConstantArrayConstantIndexOutOfRangeTrapsTheLaunch()
    {
        var result = CudaTestCompiler.Transpile(OutOfRangeIndexSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, "c_constant_out_of_range", 0).ConfigureAwait(false);

        Assert.StartsWith("error ", line, StringComparison.Ordinal);
    }

    private static string SourceFor(string kernel) => kernel switch
    {
        "c_from_end" => FromEndSource,
        "p_read" => ParameterSource,
        _ => KernelSource
    };

    private static int ManagedRun(string kernel, int argument)
    {
        switch (kernel)
        {
            case "c_read":
            case "c_ref_readonly":
            case "p_read":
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

    private static async Task<string> RunChildAsync(string source, string kernel, int argument)
    {
        // A device trap poisons every later context of the process that hit it.
        var childAssembly = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Tests.CudaChild.dll");
        var processPath = Environment.ProcessPath;
        var host = processPath is not null && Path.GetFileNameWithoutExtension(processPath) is "dotnet"
            ? processPath
            : "dotnet";
        var startInfo = new ProcessStartInfo(host)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        startInfo.ArgumentList.Add("exec");
        startInfo.ArgumentList.Add(childAssembly);
        startInfo.ArgumentList.Add(kernel);
        startInfo.ArgumentList.Add("32");
        startInfo.ArgumentList.Add(argument.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add("0");

        using var child = Process.Start(startInfo) ??
            throw new InvalidOperationException($"{startInfo.FileName} did not start.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(300));
        await child.StandardInput.WriteAsync(source.AsMemory(), timeout.Token).ConfigureAwait(false);
        child.StandardInput.Close();
        var output = child.StandardOutput.ReadToEndAsync(timeout.Token);
        var error = child.StandardError.ReadToEndAsync(timeout.Token);
        await child.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        var errorText = await error.ConfigureAwait(false);
        Assert.True(
            child.ExitCode == 0,
            string.Create(CultureInfo.InvariantCulture, $"Child exited with {child.ExitCode}: {errorText}"));
        return (await output.ConfigureAwait(false)).Trim();
    }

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

    private const string ParameterSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ParameterArrayModule
        {
            [CudaParameter]
            public static int[] Table = [10, 20, 30, 40];

            [CudaGlobal(Name = "p_read")]
            private static void Read(int* index, int* unused, int* result)
            {
                result[0] = Table[index[0]];
            }

            [CudaGlobal(Name = "p_from_end")]
            private static void FromEnd(int* index, int* unused, int* result)
            {
                result[0] = Table[^index[0]];
            }
        }
        """;

    private const string ParameterValueSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ParameterValueModule
        {
            [CudaParameter]
            public static int[] Table = [10, 20, 30, 40];

            private static int Sum(ReadOnlySpan<int> values)
            {
                var total = 0;
                foreach (var item in values)
                    total = total * 31 + item;
                return total;
            }

            [CudaGlobal(Name = "p_value")]
            private static void Value(int* index, int* unused, int* result)
            {
                var total = Table.Length;
                foreach (var item in Table)
                    total = total * 31 + item;
                ReadOnlySpan<int> all = Table;
                total = total * 31 + all[index[0]];
                foreach (var item in Table[1..3])
                    total = total * 31 + item;
                result[0] = total * 31 + Sum(Table);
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

    private const string SpecialValuesSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class SpecialValuesModule
        {
            [CudaConstant]
            private static readonly float[] Singles =
                [float.PositiveInfinity, float.NegativeInfinity, float.NaN, -float.NaN, -0.0f, 1.5f];

            [CudaParameter]
            public static double[] Doubles =
                [double.PositiveInfinity, double.NegativeInfinity, double.NaN, -double.NaN, -0.0, 1.5];

            [CudaGlobal(Name = "special_values")]
            private static void Run(float* singles, double* doubles)
            {
                for (int k = 0; k < 6; k++)
                {
                    singles[k] = Singles[k];
                    doubles[k] = Doubles[k];
                }
            }
        }
        """;

    [Fact]
    public void TranspileInitializesTablesWithConstantExpressions()
    {
        var result = CudaTestCompiler.Transpile(SpecialValuesSource);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(
            "{ __builtin_huge_valf(), -__builtin_huge_valf(), -__builtin_nanf(\"0x0\"), __builtin_nanf(\"0x0\"), -0.0f, 1.5f }",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains(
            "{ __builtin_huge_val(), -__builtin_huge_val(), -__builtin_nan(\"0x0\"), __builtin_nan(\"0x0\"), -0.0, 1.5 }",
            result.Source,
            StringComparison.Ordinal);
    }

    [CudaFact]
    public void CudaTablesHoldTheBitsOfTheManagedValues()
    {
        var result = CudaTestCompiler.Transpile(SpecialValuesSource);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        float[] singles = [float.PositiveInfinity, float.NegativeInfinity, float.NaN, -float.NaN, -0.0f, 1.5f];
        double[] doubles = [double.PositiveInfinity, double.NegativeInfinity, double.NaN, -double.NaN, -0.0, 1.5];
        using var runtime = CudaTestRuntime.Create(result.Source);
        var singleOutput = runtime.Allocate<float>(new float[6]);
        var doubleOutput = runtime.Allocate<double>(new double[6]);
        try
        {
            runtime.Launch("special_values", 1, 1, 0, singleOutput, doubleOutput);

            Assert.Equal(
                singles.Select(BitConverter.SingleToUInt32Bits),
                runtime.Read<float>(singleOutput, 6).Select(BitConverter.SingleToUInt32Bits));
            Assert.Equal(
                doubles.Select(BitConverter.DoubleToUInt64Bits),
                runtime.Read<double>(doubleOutput, 6).Select(BitConverter.DoubleToUInt64Bits));
        }
        finally
        {
            runtime.Free(doubleOutput);
            runtime.Free(singleOutput);
        }
    }
}
