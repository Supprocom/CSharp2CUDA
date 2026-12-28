using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// B6 (saturating floating point to integer conversions), B7 (int.MinValue % -1 traps) and
// B8 (the floating point configuration guard).
public sealed class CudaConversionParityTests
{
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
            #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
            #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
            #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
            #endif
            #endif
            """;
        var normalized = guard.Replace("\r\n", "\n", StringComparison.Ordinal);
        var index = result.Source.IndexOf(normalized, StringComparison.Ordinal);
        Assert.True(index >= 0, "guard missing");
        Assert.Equal(index, result.Source.LastIndexOf(normalized, StringComparison.Ordinal));
        Assert.True(index < result.Source.IndexOf("#ifndef CSHARP2CUDA_INTEGER_SEMANTICS_0_1", StringComparison.Ordinal));
    }

    [Fact]
    public void DisablingTheExactMathRequirementRemovesOnlyTheGuard()
    {
        var withGuard = Transpile(MinimalSource);
        var withoutGuard = CudaTestCompiler.Transpile(
            MinimalSource,
            new CudaTranspilationOptions { RequireExactMathOptions = false });
        Assert.True(withoutGuard.Succeeded, string.Join(Environment.NewLine, withoutGuard.Diagnostics));

        const string Guard = "#if defined(__CUDACC_RTC__) || defined(__CUDACC__)\n" +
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
