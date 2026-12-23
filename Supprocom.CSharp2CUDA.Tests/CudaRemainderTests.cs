using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaRemainderTests
{
    [Fact]
    public void TranspileEmitsTrapForSignedMinValueRemainderMinusOne()
    {
        var result = CudaTestCompiler.Transpile(KernelSource);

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

    [CudaFact]
    public void CudaRemainderMatchesManagedForNonTrappingOperands()
    {
        var result = CudaTestCompiler.Transpile(KernelSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        (int Left, int Right)[] cases =
        [
            (7, 3), (-7, 3), (7, -3), (-7, -3), (int.MinValue, 1), (int.MinValue, 2), (5, -1), (0, -1),
            (int.MinValue, -2), (int.MaxValue, -1), (int.MinValue + 1, -1)
        ];
        foreach (var (left, right) in cases)
        {
            var expected = left % right;
            foreach (var kernel in new[] { "rem_i32", "remas_i32" })
                Assert.Equal(expected, Run32(runtime, kernel, left, right));
            foreach (var kernel in new[] { "rem_i64", "remas_i64" })
                Assert.Equal((long)expected, Run64(runtime, kernel, left, right));
        }

        (long Left, long Right)[] wideCases =
        [
            (7, 3), (-7, 3), (long.MinValue, 1), (long.MinValue, 2), (5, -1), (long.MinValue, -2),
            (long.MaxValue, -1), (long.MinValue + 1, -1), (long.MinValue, 4294967296)
        ];
        foreach (var (left, right) in wideCases)
        {
            var expected = left % right;
            foreach (var kernel in new[] { "rem_i64", "remas_i64" })
                Assert.Equal(expected, Run64(runtime, kernel, left, right));
        }
    }

    [CudaTheory]
    [InlineData("rem_i32", "32", int.MinValue, -1)]
    [InlineData("remas_i32", "32", int.MinValue, -1)]
    [InlineData("rem_i64", "64", long.MinValue, -1)]
    [InlineData("remas_i64", "64", long.MinValue, -1)]
    [InlineData("rem_i32", "32", 5, 0)]
    [InlineData("remas_i32", "32", 5, 0)]
    [InlineData("rem_i64", "64", 5, 0)]
    [InlineData("remas_i64", "64", 5, 0)]
    public async Task CudaRemainderThatThrowsInManagedCodeTrapsTheLaunch(
        string kernel,
        string width,
        long left,
        long right)
    {
        var result = CudaTestCompiler.Transpile(KernelSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, kernel, width, left, right).ConfigureAwait(false);

        CudaTrapChild.AssertTrapped(line);
    }

    [CudaFact]
    public async Task CudaChildReportsTheManagedRemainderWhenNothingTraps()
    {
        var result = CudaTestCompiler.Transpile(KernelSource);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var line = await RunChildAsync(result.Source, "rem_i32", "32", -7, 3).ConfigureAwait(false);

        Assert.Equal("ok -1", line);
    }

    private static int Run32(CudaTestRuntime runtime, string kernel, int left, int right)
    {
        var leftBuffer = runtime.Allocate<int>([left]);
        var rightBuffer = runtime.Allocate<int>([right]);
        var resultBuffer = runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, leftBuffer, rightBuffer, resultBuffer);
            return runtime.Read<int>(resultBuffer, 1)[0];
        }
        finally
        {
            runtime.Free(resultBuffer);
            runtime.Free(rightBuffer);
            runtime.Free(leftBuffer);
        }
    }

    private static long Run64(CudaTestRuntime runtime, string kernel, long left, long right)
    {
        var leftBuffer = runtime.Allocate<long>([left]);
        var rightBuffer = runtime.Allocate<long>([right]);
        var resultBuffer = runtime.Allocate<long>([-1L]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, leftBuffer, rightBuffer, resultBuffer);
            return runtime.Read<long>(resultBuffer, 1)[0];
        }
        finally
        {
            runtime.Free(resultBuffer);
            runtime.Free(rightBuffer);
            runtime.Free(leftBuffer);
        }
    }

    private static Task<string> RunChildAsync(string source, string kernel, string width, long left, long right) =>
        CudaTrapChild.RunAsync(source, kernel, width, left, right, TimeSpan.FromSeconds(120));

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private const string KernelSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class RemainderModule
        {
            [CudaGlobal(Name = "rem_i32")]
            private static void RemI32(int* left, int* right, int* result)
            {
                result[0] = left[0] % right[0];
            }

            [CudaGlobal(Name = "remas_i32")]
            private static void RemAssignI32(int* left, int* right, int* result)
            {
                int value = left[0];
                value %= right[0];
                result[0] = value;
            }

            [CudaGlobal(Name = "rem_i64")]
            private static void RemI64(long* left, long* right, long* result)
            {
                result[0] = left[0] % right[0];
            }

            [CudaGlobal(Name = "remas_i64")]
            private static void RemAssignI64(long* left, long* right, long* result)
            {
                long value = left[0];
                value %= right[0];
                result[0] = value;
            }
        }
        """;
}
