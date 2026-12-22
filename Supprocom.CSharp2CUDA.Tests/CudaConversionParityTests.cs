using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// B6 (saturating floating point to integer conversions), B7 (int.MinValue % -1 traps) and
// B8 (the floating point configuration guard).
// Real files needed in the two host tests: g++ compiles a .cpp that includes the emitted module.inc and writes an executable; each test owns one small temp directory (a few KB) and deletes it in finally.
public sealed class CudaConversionParityTests
{
    private static readonly string[] TargetNames =
        ["byte", "sbyte", "short", "ushort", "char", "int", "uint", "long", "ulong"];

    internal const string ConversionKernelSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ConversionKernels
        {
            [CudaGlobal(Name = "convert_f64")]
            private static void ConvertF64(double* inputs, int count, ulong* output)
            {
                for (int i = 0; i < count; i++)
                {
                    double x = inputs[i];
                    output[i * 9 + 0] = (ulong)(long)(byte)x;
                    output[i * 9 + 1] = (ulong)(long)(sbyte)x;
                    output[i * 9 + 2] = (ulong)(long)(short)x;
                    output[i * 9 + 3] = (ulong)(long)(ushort)x;
                    output[i * 9 + 4] = (ulong)(long)(char)x;
                    output[i * 9 + 5] = (ulong)(long)(int)x;
                    output[i * 9 + 6] = (ulong)(long)(uint)x;
                    output[i * 9 + 7] = (ulong)(long)x;
                    output[i * 9 + 8] = (ulong)x;
                }
            }

            [CudaGlobal(Name = "convert_f32")]
            private static void ConvertF32(float* inputs, int count, ulong* output)
            {
                for (int i = 0; i < count; i++)
                {
                    float x = inputs[i];
                    output[i * 9 + 0] = (ulong)(long)(byte)x;
                    output[i * 9 + 1] = (ulong)(long)(sbyte)x;
                    output[i * 9 + 2] = (ulong)(long)(short)x;
                    output[i * 9 + 3] = (ulong)(long)(ushort)x;
                    output[i * 9 + 4] = (ulong)(long)(char)x;
                    output[i * 9 + 5] = (ulong)(long)(int)x;
                    output[i * 9 + 6] = (ulong)(long)(uint)x;
                    output[i * 9 + 7] = (ulong)(long)x;
                    output[i * 9 + 8] = (ulong)x;
                }
            }
        }
        """;

    // ---- Edge inputs and the CPU reference (the same conversions, run by .NET) ----

    internal static double[] DoubleInputs()
    {
        List<double> values =
        [
            double.NaN, double.PositiveInfinity, double.NegativeInfinity,
            0.0, -0.0, 0.5, -0.5, 0.9999999, -0.9999999, 1.0, -1.0, 1.5, -1.5,
            255.9, 256.0, -0.9, 127.9, 128.0, -128.9, -129.0, 32767.9, 32768.0, -32768.9,
            -32769.0, 65535.9, 65536.0, 300.0, -300.0, 1e30, -1e30, 1e300, -1e300,
            double.MaxValue, double.MinValue, double.Epsilon, -double.Epsilon,
            2147483647.0, 2147483647.9, 2147483648.0, -2147483648.0, -2147483648.9,
            -2147483649.0, 4294967295.0, 4294967295.9, 4294967296.0,
            9223372036854775807.0, 9223372036854774784.0, -9223372036854775808.0,
            -9223372036854777856.0, 18446744073709551615.0, 18446744073709549568.0,
            18446744073709551616.0, 123.456, -123.456, 42.0,
            BitConverter.UInt64BitsToDouble(0xfff8000000000000UL),
            BitConverter.UInt64BitsToDouble(0x7ff8000000000001UL),
        ];
        foreach (var edge in new double[]
        {
            byte.MinValue, byte.MaxValue, sbyte.MinValue, sbyte.MaxValue, short.MinValue,
            short.MaxValue, ushort.MinValue, ushort.MaxValue, char.MinValue, char.MaxValue,
            int.MinValue, int.MaxValue, uint.MinValue, uint.MaxValue, long.MinValue,
            long.MaxValue, ulong.MinValue, ulong.MaxValue,
        })
        {
            values.Add(edge - 1.0);
            values.Add(edge);
            values.Add(edge + 1.0);
        }
        return [.. values];
    }

    internal static float[] FloatInputs()
    {
        List<float> values =
        [
            float.NaN, float.PositiveInfinity, float.NegativeInfinity,
            0.0f, -0.0f, 0.5f, -0.5f, 0.9999999f, -0.9999999f, 1.0f, -1.0f, 255.9f, 256.0f,
            -0.9f, 300.0f, -300.0f, 1e30f, -1e30f, float.MaxValue, float.MinValue,
            float.Epsilon, -float.Epsilon, 2147483520.0f, 2147483648.0f, -2147483648.0f,
            -2147483904.0f, 4294967040.0f, 4294967296.0f, 9223371487098961920.0f,
            9223372036854775808.0f, -9223372036854775808.0f, -9223373136366403584.0f,
            18446742974197923840.0f, 18446744073709551616.0f, 123.456f, -123.456f, 42.0f,
            32767.0f, 32768.0f, -32768.0f, -32769.0f, 65535.0f, 65536.0f,
            BitConverter.UInt32BitsToSingle(0xffc00000U),
        ];
        return [.. values];
    }

    internal static ulong[] Cpu(double x) =>
    [
        (ulong)(long)(byte)x, (ulong)(long)(sbyte)x, (ulong)(long)(short)x,
        (ulong)(long)(ushort)x, (ulong)(long)(char)x, (ulong)(long)(int)x,
        (ulong)(long)(uint)x, (ulong)(long)x, (ulong)x,
    ];

    internal static ulong[] Cpu(float x) =>
    [
        (ulong)(long)(byte)x, (ulong)(long)(sbyte)x, (ulong)(long)(short)x,
        (ulong)(long)(ushort)x, (ulong)(long)(char)x, (ulong)(long)(int)x,
        (ulong)(long)(uint)x, (ulong)(long)x, (ulong)x,
    ];

    // ---- GPU parity (Category Gpu; the Supervisor runs it) ----

    [CudaFact]
    [Trait("Category", "Gpu")]
    public void GpuFloatingPointToIntegerConversionsMatchTheCpuBitForBit()
    {
        var result = CudaTestCompiler.Transpile(ConversionKernelSource);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        using var runtime = CudaTestRuntime.Create(result.Source);
        var doubles = DoubleInputs();
        var floats = FloatInputs();
        var doubleInput = runtime.Allocate<double>(doubles);
        var floatInput = runtime.Allocate<float>(floats);
        var doubleOutput = runtime.Allocate<ulong>(new ulong[doubles.Length * 9]);
        var floatOutput = runtime.Allocate<ulong>(new ulong[floats.Length * 9]);
        try
        {
            runtime.Launch("convert_f64", 1, 1, 0, doubleInput, (ulong)doubles.Length, doubleOutput);
            runtime.Launch("convert_f32", 1, 1, 0, floatInput, (ulong)floats.Length, floatOutput);

            var gpuDouble = runtime.Read<ulong>(doubleOutput, doubles.Length * 9);
            var gpuFloat = runtime.Read<ulong>(floatOutput, floats.Length * 9);
            var failures = new List<string>();
            for (var index = 0; index < doubles.Length; index++)
                Compare("double", doubles[index].ToString("R", CultureInfo.InvariantCulture), Cpu(doubles[index]), gpuDouble.AsSpan(index * 9, 9), failures);
            for (var index = 0; index < floats.Length; index++)
                Compare("float", floats[index].ToString("R", CultureInfo.InvariantCulture), Cpu(floats[index]), gpuFloat.AsSpan(index * 9, 9), failures);
            Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        }
        finally
        {
            runtime.Free(floatOutput);
            runtime.Free(doubleOutput);
            runtime.Free(floatInput);
            runtime.Free(doubleInput);
        }
    }

    private static void Compare(
        string source,
        string input,
        ulong[] expected,
        ReadOnlySpan<ulong> actual,
        List<string> failures)
    {
        for (var target = 0; target < 9; target++)
        {
            if (expected[target] != actual[target])
            {
                failures.Add(string.Create(
                    CultureInfo.InvariantCulture,
                    $"({TargetNames[target]}){source} {input}: cpu 0x{expected[target]:x16} gpu 0x{actual[target]:x16}"));
            }
        }
    }

    // ---- The same emitted kernels, run on the host C++ compiler (red/green without a GPU) ----

    [HostCompilerFact]
    public async Task EmittedConversionKernelsRunOnTheHostMatchTheCpuBitForBit()
    {
        var result = CudaTestCompiler.Transpile(ConversionKernelSource);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        var doubles = DoubleInputs();
        var floats = FloatInputs();
        var directory = Directory.CreateTempSubdirectory("c2c-parity-");
        try
        {
            await File.WriteAllTextAsync(Path.Combine(directory.FullName, "module.inc"), result.Source).ConfigureAwait(false);
            var mainPath = Path.Combine(directory.FullName, "main.cpp");
            await File.WriteAllTextAsync(mainPath, BuildHostMain(doubles, floats)).ConfigureAwait(false);
            var exe = Path.Combine(directory.FullName, "parity");

            // -O0 and no -ffast-math: the host is only a vehicle for the emitted helper text.
            var compile = await RunAsync("g++", ["-std=c++17", "-O0", "-fno-fast-math", "-w", mainPath, "-o", exe]).ConfigureAwait(false);
            Assert.True(compile.ExitCode == 0, compile.Output);
            var run = await RunAsync(exe, []).ConfigureAwait(false);
            Assert.True(run.ExitCode == 0, run.Output);

            var lines = run.Output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(static line => ulong.Parse(line, NumberStyles.HexNumber, CultureInfo.InvariantCulture))
                .ToArray();
            Assert.Equal((doubles.Length + floats.Length) * 9, lines.Length);
            var failures = new List<string>();
            for (var index = 0; index < doubles.Length; index++)
                Compare("double", doubles[index].ToString("R", CultureInfo.InvariantCulture), Cpu(doubles[index]), lines.AsSpan(index * 9, 9), failures);
            var offset = doubles.Length * 9;
            for (var index = 0; index < floats.Length; index++)
                Compare("float", floats[index].ToString("R", CultureInfo.InvariantCulture), Cpu(floats[index]), lines.AsSpan(offset + index * 9, 9), failures);
            Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    private static string BuildHostMain(double[] doubles, float[] floats)
    {
        var doubleBits = string.Join(",", doubles.Select(static v => "0x" + BitConverter.DoubleToUInt64Bits(v).ToString("x16", CultureInfo.InvariantCulture) + "ull"));
        var floatBits = string.Join(",", floats.Select(static v => "0x" + BitConverter.SingleToUInt32Bits(v).ToString("x8", CultureInfo.InvariantCulture) + "u"));
        var doubleCount = doubles.Length;
        var floatCount = floats.Length;
        return string.Create(CultureInfo.InvariantCulture, $$"""
            #include <cmath>
            #include <cstdio>
            #include <cstdlib>
            #include <cstring>
            #define __device__
            #define __global__
            #define __forceinline__ inline
            #define __noinline__
            #define __trap() abort()
            #define __ffs __builtin_ffs
            #define __ffsll __builtin_ffsll
            #define __clz(x) ((x) == 0 ? 32 : __builtin_clz(x))
            #define __clzll(x) ((x) == 0 ? 64 : __builtin_clzll(x))
            using namespace std;
            #include "module.inc"
            int main() {
              unsigned long long d[] = {{{doubleBits}}};
              unsigned int f[] = {{{floatBits}}};
              double dv[sizeof(d) / 8]; float fv[sizeof(f) / 4];
              memcpy(dv, d, sizeof(d)); memcpy(fv, f, sizeof(f));
              static unsigned long long od[{{doubleCount}} * 9]; static unsigned long long of[{{floatCount}} * 9];
              convert_f64(dv, {{doubleCount}}, od);
              convert_f32(fv, {{floatCount}}, of);
              for (int i = 0; i < {{doubleCount}} * 9; i++) printf("%llx\n", od[i]);
              for (int i = 0; i < {{floatCount}} * 9; i++) printf("%llx\n", of[i]);
              return 0; }
            """);
    }

    private static async Task<(int ExitCode, string Output)> RunAsync(string fileName, IReadOnlyList<string> arguments)
    {
        var startInfo = new ProcessStartInfo(fileName)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (var argument in arguments)
            startInfo.ArgumentList.Add(argument);
        using var process = Process.Start(startInfo) ??
            throw new InvalidOperationException($"{startInfo.FileName} did not start.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(120));
        var output = process.StandardOutput.ReadToEndAsync(timeout.Token);
        var error = process.StandardError.ReadToEndAsync(timeout.Token);
        await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        return (process.ExitCode, await output.ConfigureAwait(false) + await error.ConfigureAwait(false));
    }

    // Runs the emitted division helpers on the host; __trap() becomes abort().
    [HostCompilerTheory]
    [InlineData("csharp2cuda_i32_rem", "-2147483648", "-1", true)]
    [InlineData("csharp2cuda_i32_rem", "-2147483648", "1", false)]
    [InlineData("csharp2cuda_i32_rem", "7", "-1", false)]
    [InlineData("csharp2cuda_i32_div", "-2147483648", "-1", true)]
    [InlineData("csharp2cuda_i32_div", "-2147483648", "1", false)]
    [InlineData("csharp2cuda_i64_rem", "-9223372036854775808", "-1", true)]
    [InlineData("csharp2cuda_i64_rem", "-9223372036854775808", "1", false)]
    [InlineData("csharp2cuda_i64_div", "-9223372036854775808", "-1", true)]
    [InlineData("csharp2cuda_i64_div", "-9223372036854775808", "1", false)]
    public async Task EmittedDivisionHelpersTrapOnMinValueByMinusOneOnTheHost(
        string helper,
        string dividend,
        string divisor,
        bool traps)
    {
        ArgumentNullException.ThrowIfNull(helper);
        var result = Transpile(MinimalSource);
        var directory = Directory.CreateTempSubdirectory("c2c-divide-");
        try
        {
            await File.WriteAllTextAsync(Path.Combine(directory.FullName, "module.inc"), result.Source).ConfigureAwait(false);
            var mainPath = Path.Combine(directory.FullName, "main.cpp");
            var main = string.Create(CultureInfo.InvariantCulture, $$"""
                #include <cmath>
                #include <cstdio>
                #include <cstdlib>
                #define __device__
                #define __global__
                #define __forceinline__ inline
                #define __noinline__
                #define __trap() abort()
                #define __ffs __builtin_ffs
                #define __ffsll __builtin_ffsll
                #define __clz(x) ((x) == 0 ? 32 : __builtin_clz(x))
                #define __clzll(x) ((x) == 0 ? 64 : __builtin_clzll(x))
                using namespace std;
                #include "module.inc"
                int main(int argc, char** argv) {
                  long long a = atoll(argv[1]); long long b = atoll(argv[2]);
                  volatile long long result = {{(helper.Contains("i32", StringComparison.Ordinal) ? "(long long)" : string.Empty)}}{{helper}}(({{(helper.Contains("i32", StringComparison.Ordinal) ? "int" : "long long")}})a, ({{(helper.Contains("i32", StringComparison.Ordinal) ? "int" : "long long")}})b);
                  printf("%lld\n", (long long)result);
                  return 0; }
                """);
            await File.WriteAllTextAsync(mainPath, main).ConfigureAwait(false);
            var exe = Path.Combine(directory.FullName, "divide");
            var compile = await RunAsync("g++", ["-std=c++17", "-O0", "-w", mainPath, "-o", exe]).ConfigureAwait(false);
            Assert.True(compile.ExitCode == 0, compile.Output);

            var run = await RunAsync(exe, [dividend, divisor]).ConfigureAwait(false);

            if (traps)
                Assert.NotEqual(0, run.ExitCode);
            else
                Assert.True(run.ExitCode == 0, run.Output);
        }
        finally
        {
            directory.Delete(recursive: true);
        }
    }

    // ---- Emitted text (Core) ----

    [Theory]
    [InlineData("double", "byte", "csharp2cuda_f64_to_u8")]
    [InlineData("double", "sbyte", "csharp2cuda_f64_to_i8")]
    [InlineData("double", "short", "csharp2cuda_f64_to_i16")]
    [InlineData("double", "ushort", "csharp2cuda_f64_to_u16")]
    [InlineData("double", "char", "csharp2cuda_f64_to_u16")]
    [InlineData("double", "int", "csharp2cuda_f64_to_i32")]
    [InlineData("double", "uint", "csharp2cuda_f64_to_u32")]
    [InlineData("double", "long", "csharp2cuda_f64_to_i64")]
    [InlineData("double", "ulong", "csharp2cuda_f64_to_u64")]
    [InlineData("float", "byte", "csharp2cuda_f64_to_u8")]
    [InlineData("float", "sbyte", "csharp2cuda_f64_to_i8")]
    [InlineData("float", "short", "csharp2cuda_f64_to_i16")]
    [InlineData("float", "ushort", "csharp2cuda_f64_to_u16")]
    [InlineData("float", "char", "csharp2cuda_f64_to_u16")]
    [InlineData("float", "int", "csharp2cuda_f64_to_i32")]
    [InlineData("float", "uint", "csharp2cuda_f64_to_u32")]
    [InlineData("float", "long", "csharp2cuda_f64_to_i64")]
    [InlineData("float", "ulong", "csharp2cuda_f64_to_u64")]
    public void EveryFloatingPointToIntegerPairCallsItsSaturatingHelper(
        string source,
        string target,
        string helper)
    {
        var result = Transpile(string.Create(CultureInfo.InvariantCulture, $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Convert
            {
                [CudaDevice]
                public static {{target}} Run({{source}} value) => ({{target}})value;
            }
            """));

        Assert.Contains($"return {helper}(value);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void IntegerToIntegerAndWideningConversionsKeepTheirText()
    {
        var result = Transpile("""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Convert
            {
                [CudaDevice] public static byte A(int value) => (byte)value;
                [CudaDevice] public static sbyte B(int value) => (sbyte)value;
                [CudaDevice] public static short C(long value) => (short)value;
                [CudaDevice] public static ushort D(int value) => (ushort)value;
                [CudaDevice] public static double E(int value) => (double)value;
                [CudaDevice] public static float F(double value) => (float)value;
                [CudaDevice] public static int G(uint value) => (int)value;
            }
            """);

        Assert.Contains("return ((unsigned char)(value));", result.Source, StringComparison.Ordinal);
        Assert.Contains("return csharp2cuda_i8_from_bits(value);", result.Source, StringComparison.Ordinal);
        Assert.Contains("return csharp2cuda_i16_from_bits(value);", result.Source, StringComparison.Ordinal);
        Assert.Contains("return ((unsigned short)(value));", result.Source, StringComparison.Ordinal);
        Assert.Contains("return ((double)(value));", result.Source, StringComparison.Ordinal);
        Assert.Contains("return ((float)(value));", result.Source, StringComparison.Ordinal);
        Assert.Contains("return csharp2cuda_i32_from_bits(value);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CheckedFloatingPointConversionsAreStillRejected()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Convert
            {
                [CudaDevice] public static byte Run(double value) => checked((byte)value);
            }
            """);

        Assert.False(result.Succeeded);
    }

    [Theory]
    [InlineData("int", "%", "csharp2cuda_i32_rem")]
    [InlineData("long", "%", "csharp2cuda_i64_rem")]
    [InlineData("int", "/", "csharp2cuda_i32_div")]
    [InlineData("long", "/", "csharp2cuda_i64_div")]
    public void IntegerDivisionAndRemainderUseTheTrappingHelpers(string type, string op, string helper)
    {
        var result = Transpile(string.Create(CultureInfo.InvariantCulture, $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Divide
            {
                [CudaDevice]
                public static {{type}} Run({{type}} a, {{type}} b) => a {{op}} b;
            }
            """));

        Assert.Contains($"return {helper}(a, b);", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("int", "csharp2cuda_i32_rem", "(-2147483647 - 1)", "-1")]
    [InlineData("long long", "csharp2cuda_i64_rem", "(-9223372036854775807LL - 1LL)", "-1LL")]
    [InlineData("int", "csharp2cuda_i32_div", "(-2147483647 - 1)", "-1")]
    [InlineData("long long", "csharp2cuda_i64_div", "(-9223372036854775807LL - 1LL)", "-1LL")]
    public void MinValueByMinusOneTrapsInTheHelper(string type, string helper, string min, string minusOne)
    {
        var result = Transpile(MinimalSource);

        var start = result.Source.IndexOf($"{type} {helper}({type} left, {type} right)", StringComparison.Ordinal);
        Assert.True(start >= 0, helper);
        var end = result.Source.IndexOf("\n}", start, StringComparison.Ordinal);
        var body = result.Source[start..end];
        var guard = $"left == {min} && right == {minusOne}";
        var guardIndex = body.IndexOf(guard, StringComparison.Ordinal);
        Assert.True(guardIndex >= 0, body);
        Assert.Contains("__trap();", body[guardIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void FloatingPointConfigurationGuardIsEmittedOnceBeforeTheIntegerSemantics()
    {
        var result = Transpile(MinimalSource);

        const string guard = """
            #if defined(__CUDACC_RTC__)
            #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
            #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
            #endif
            #endif
            """;
        var normalized = guard.Replace("\r\n", "\n", StringComparison.Ordinal);
        var index = result.Source.IndexOf(normalized, StringComparison.Ordinal);
        Assert.True(index >= 0, "guard missing");
        Assert.Equal(index, result.Source.LastIndexOf(normalized, StringComparison.Ordinal));
        Assert.True(index < result.Source.IndexOf("#ifndef CSHARP2CUDA_INTEGER_SEMANTICS_", StringComparison.Ordinal));
    }

    [Fact]
    public void IntegerSemanticsIncludeGuardIsNamedByItsContents()
    {
        var source = Transpile(MinimalSource).Source;

        const string Start = "#ifndef CSHARP2CUDA_INTEGER_SEMANTICS_";
        var start = source.IndexOf(Start, StringComparison.Ordinal);
        Assert.True(start >= 0, source);
        var name = source[(start + "#ifndef ".Length)..source.IndexOf('\n', start)];
        var header = $"#ifndef {name}\n#define {name}\n";
        Assert.Equal(start, source.IndexOf(header, StringComparison.Ordinal));
        var bodyStart = start + header.Length;
        var body = source[bodyStart..source.IndexOf("\n#endif", bodyStart, StringComparison.Ordinal)];
        var hash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(body)), 0, 8);
        Assert.Equal("CSHARP2CUDA_INTEGER_SEMANTICS_" + hash, name);
    }

    [Fact]
    public void DisablingTheExactMathRequirementRemovesOnlyTheGuard()
    {
        var withGuard = Transpile(MinimalSource);
        var withoutGuard = CudaTestCompiler.Transpile(
            MinimalSource,
            new CudaTranspilationOptions { RequireExactMathOptions = false });
        Assert.True(withoutGuard.Succeeded, string.Join(Environment.NewLine, withoutGuard.Diagnostics));

        const string Guard =
            "// Required compiler options: --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false.\n" +
            "// NVRTC is checked below. nvcc defines no macro for these options: pass them yourself.\n" +
            "#if defined(__CUDACC_RTC__)\n" +
            "#if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ\n" +
            "#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"\n" +
            "#endif\n" +
            "#endif";
        Assert.Contains(Guard, withGuard.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__USE_FAST_MATH__", withoutGuard.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#error", withoutGuard.Source, StringComparison.Ordinal);
        // The guard section is followed by the section separator, a blank line.
        Assert.Equal(withGuard.Source.Replace(Guard + "\n\n", string.Empty, StringComparison.Ordinal), withoutGuard.Source);
    }

    // ---- B7 trap (Category Gpu; child process) ----

    private const string TrapKernelSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class DivisionKernels
        {
            // The dividend is read from memory so that it is a run-time value: the buffer is zero.
            [CudaGlobal(Name = "i32_rem")]
            private static void I32Rem(int* data, int divisor)
            {
                int dividend = (int)(0x80000000u | (uint)data[1]);
                data[0] = (dividend % divisor) + 5;
            }

            [CudaGlobal(Name = "i32_div")]
            private static void I32Div(int* data, int divisor)
            {
                int dividend = (int)(0x80000000u | (uint)data[1]);
                data[0] = (dividend / divisor) + 5;
            }

            [CudaGlobal(Name = "i64_rem")]
            private static void I64Rem(long* data, long divisor)
            {
                long dividend = (long)(0x8000000000000000ul | (ulong)data[1]);
                data[0] = (dividend % divisor) + 5;
            }

            [CudaGlobal(Name = "i64_div")]
            private static void I64Div(long* data, long divisor)
            {
                long dividend = (long)(0x8000000000000000ul | (ulong)data[1]);
                data[0] = (dividend / divisor) + 5;
            }
        }
        """;

    [CudaTheory]
    [Trait("Category", "Gpu")]
    [InlineData("i32_rem", 0, 5)]
    [InlineData("i32_div", 0, int.MinValue + 5)]
    [InlineData("i64_rem", 0, 5)]
    [InlineData("i64_div", 1, int.MinValue)]
    public async Task MinValueByMinusOneTrapsTheLaunchAndMinValueByOneDoesNot(string kernel, int readIndex, int expected)
    {
        var result = CudaTestCompiler.Transpile(TrapKernelSource);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        // A device trap poisons the process that hits it, so the launch runs in a child.
        var childAssembly = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Tests.CudaChild.dll");
        var processPath = Environment.ProcessPath;
        var host = processPath is not null && Path.GetFileNameWithoutExtension(processPath) is "dotnet" ? processPath : "dotnet";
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
        startInfo.ArgumentList.Add("64");
        startInfo.ArgumentList.Add("1");
        startInfo.ArgumentList.Add(ulong.MaxValue.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add(readIndex.ToString(CultureInfo.InvariantCulture));

        using var child = Process.Start(startInfo) ??
            throw new InvalidOperationException($"{startInfo.FileName} did not start.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(120));
        await child.StandardInput.WriteAsync(result.Source.AsMemory(), timeout.Token).ConfigureAwait(false);
        child.StandardInput.Close();
        var output = child.StandardOutput.ReadToEndAsync(timeout.Token);
        var error = child.StandardError.ReadToEndAsync(timeout.Token);
        await child.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        var lines = (await output.ConfigureAwait(false)).Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        var errorText = await error.ConfigureAwait(false);
        Assert.True(
            child.ExitCode == 0,
            string.Create(CultureInfo.InvariantCulture, $"Child exited with {child.ExitCode}: {errorText}"));
        Assert.Equal(2, lines.Length);
        Assert.Equal(string.Create(CultureInfo.InvariantCulture, $"inrange ok {expected}"), lines[0]);
        Assert.StartsWith("outofrange error ", lines[1], StringComparison.Ordinal);
    }

    private const string MinimalSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static class Minimal
        {
            [CudaDevice]
            public static int Run(int value) => value + 1;
        }
        """;

    private static CudaTranspilationResult Transpile(string source)
    {
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        return result;
    }
}
