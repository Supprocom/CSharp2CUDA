using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Supprocom.CSharp2CUDA.DotNet;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The helpers translated from .NET are what the translator makes of the C# files in DotNet, and that C# gives what
// System.Math and System.MathF give. A NaN stays a NaN and its bits may differ; every other result has the same bits.
public sealed class CudaDotNetMathTests
{
    private const int RandomValues = 200_000;
    private const ulong Seed = 20261225;

    [Theory]
    [InlineData("IsNegativeHelpers", "is_negative")]
    [InlineData("IsNormalHelpers", "is_normal")]
    [InlineData("ScaleBHelpers", "scale_b")]
    [InlineData("IeeeRemainderHelpers", "ieee_remainder")]
    [InlineData("ILogBHelpers", "ilogb")]
    public void TheHelperIsTheTranslationOfTheCSharpFile(string helper, string method)
    {
        var text = CudaTranslationPairs.Read("Helpers")["helper " + helper]["CUDA"];
        var lines = text.Split('\n');
        var translated = string.Join("\n\n", Definition("DotNetMath", "f64", method), Definition("DotNetMathF", "f32", method));

        // The guard and the origin line are the helper's own.
        Assert.Equal(string.Join('\n', lines[..3]) + "\n" + translated + "\n#endif", text);
        Assert.StartsWith("// Translated from .NET 10.0.0 ", lines[2], StringComparison.Ordinal);
    }

    [Fact]
    public void ScaleBGivesWhatDotNetGives()
    {
        int[] exponents =
        [
            int.MinValue, int.MinValue + 1, -2200, -2098, -2097, -1100, -1076, -1075, -1074, -1073, -1023, -1022, -1021,
            -277, -276, -254, -253, -150, -149, -127, -126, -125, -54, -53, -25, -24, -1, 0, 1, 23, 24, 52, 53, 127, 128,
            254, 255, 277, 1022, 1023, 1024, 2046, 2047, 2098, 3069, 3070, int.MaxValue - 1, int.MaxValue
        ];
        foreach (var x in Doubles())
        {
            foreach (var n in exponents)
                Same(Math.ScaleB(x, n), DotNetMath.ScaleB(x, n), x, n);
        }

        foreach (var x in Singles())
        {
            foreach (var n in exponents)
                Same(MathF.ScaleB(x, n), DotNetMathF.ScaleB(x, n), x, n);
        }

        foreach (var (first, second, third) in RandomBits())
        {
            var x = BitConverter.UInt64BitsToDouble(first);
            var y = BitConverter.UInt32BitsToSingle((uint)second);
            var n = (int)(third % 4401) - 2200;
            Same(Math.ScaleB(x, n), DotNetMath.ScaleB(x, n), x, n);
            Same(MathF.ScaleB(y, n / 8), DotNetMathF.ScaleB(y, n / 8), y, n / 8);
        }
    }

    [Fact]
    public void IeeeRemainderGivesWhatDotNetGives()
    {
        foreach (var x in Doubles())
        {
            foreach (var y in Doubles())
                Same(Math.IEEERemainder(x, y), DotNetMath.IEEERemainder(x, y), x, y);
        }

        foreach (var x in Singles())
        {
            foreach (var y in Singles())
                Same(MathF.IEEERemainder(x, y), DotNetMathF.IEEERemainder(x, y), x, y);
        }

        foreach (var (first, second, third) in RandomBits())
        {
            var x = BitConverter.UInt64BitsToDouble(first);
            var y = BitConverter.UInt64BitsToDouble(second);
            var a = BitConverter.UInt32BitsToSingle((uint)third);
            var b = BitConverter.UInt32BitsToSingle((uint)(third >> 32));
            Same(Math.IEEERemainder(x, y), DotNetMath.IEEERemainder(x, y), x, y);
            Same(MathF.IEEERemainder(a, b), DotNetMathF.IEEERemainder(a, b), a, b);

            // Small whole numbers of halves give the ties and the exact multiples.
            double p = ((int)(first % 129) - 64) / 2.0, q = ((int)(second % 129) - 64) / 2.0;
            Same(Math.IEEERemainder(p, q), DotNetMath.IEEERemainder(p, q), p, q);
            Same(MathF.IEEERemainder((float)p, (float)q), DotNetMathF.IEEERemainder((float)p, (float)q), p, q);
        }
    }

    [Fact]
    public void ILogBGivesWhatDotNetGives()
    {
        var doubles = Doubles().Concat(RandomBits().Select(static item => BitConverter.UInt64BitsToDouble(item.First)));
        var singles = Singles().Concat(RandomBits().Select(static item => BitConverter.UInt32BitsToSingle((uint)item.Second)));

        // Every power of two and its neighbours, down through the subnormal numbers.
        doubles = doubles.Concat(Enumerable.Range(-1074, 2098).SelectMany(static n =>
        {
            var power = Math.ScaleB(1.0, n);
            return new[] { power, -power, Math.BitIncrement(power), Math.BitDecrement(power) };
        }));
        singles = singles.Concat(Enumerable.Range(-149, 277).SelectMany(static n =>
        {
            var power = MathF.ScaleB(1.0f, n);
            return new[] { power, -power, MathF.BitIncrement(power), MathF.BitDecrement(power) };
        }));

        Assert.All(doubles, static x => Assert.Equal(Math.ILogB(x), DotNetMath.ILogB(x)));
        Assert.All(singles, static x => Assert.Equal(MathF.ILogB(x), DotNetMathF.ILogB(x)));
    }

    private static string Definition(string file, string scalar, string method)
    {
        var source = File.ReadAllText(Path.Combine(AppContext.BaseDirectory, "DotNet", file + ".cs"), Encoding.UTF8);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var found = Regex.Match(
            result.Source,
            $@"^__device__ \w+ net_{scalar}_{method}\([^;{{]*?\)\n\{{\n.*?^\}}",
            RegexOptions.Multiline | RegexOptions.Singleline,
            TimeSpan.FromSeconds(10));
        Assert.True(found.Success, result.Source);

        // The names the translator gives the file's methods carry the library's prefix in a developer's module.
        return "static __device__ __forceinline__ " + Regex.Replace(
            found.Value["__device__ ".Length..],
            "(?<![A-Za-z0-9_])net_",
            "csharp2cuda_net_",
            RegexOptions.None,
            TimeSpan.FromSeconds(10));
    }

    // SplitMix64 from a fixed seed: the same bit patterns on every run and every .NET.
    private static IEnumerable<(ulong First, ulong Second, ulong Third)> RandomBits()
    {
        var state = Seed;
        for (var index = 0; index < RandomValues; index++)
            yield return (Next(ref state), Next(ref state), Next(ref state));
    }

    private static ulong Next(ref ulong state)
    {
        var value = state += 0x9E3779B97F4A7C15UL;
        value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9UL;
        value = (value ^ (value >> 27)) * 0x94D049BB133111EBUL;
        return value ^ (value >> 31);
    }

    private static double[] Doubles()
    {
        double[] positive =
        [
            0.0, double.Epsilon, 2 * double.Epsilon, 3 * double.Epsilon, Math.BitDecrement(2.2250738585072014E-308),
            2.2250738585072014E-308, Math.BitIncrement(2.2250738585072014E-308), 4.450147717014403E-308, 1E-300,
            0.5, 1.0, Math.BitDecrement(1.0), Math.BitIncrement(1.0), 1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 7.0, Math.PI,
            4503599627370495.5, 4503599627370496.0, 9007199254740993.0, 1E300, 8.98846567431158E+307,
            Math.BitDecrement(double.MaxValue), double.MaxValue, double.PositiveInfinity
        ];
        return [.. positive, .. positive.Select(static x => -x), double.NaN, -double.NaN];
    }

    private static float[] Singles()
    {
        float[] positive =
        [
            0.0f, float.Epsilon, 2 * float.Epsilon, 3 * float.Epsilon, MathF.BitDecrement(1.1754944E-38f),
            1.1754944E-38f, MathF.BitIncrement(1.1754944E-38f), 2.3509887E-38f, 1E-30f,
            0.5f, 1.0f, MathF.BitDecrement(1.0f), MathF.BitIncrement(1.0f), 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 5.0f, 7.0f,
            MathF.PI, 8388607.5f, 8388608.0f, 16777216.0f, 1E30f, 1.7014118E+38f,
            MathF.BitDecrement(float.MaxValue), float.MaxValue, float.PositiveInfinity
        ];
        return [.. positive, .. positive.Select(static x => -x), float.NaN, -float.NaN];
    }

    private static void Same(double expected, double actual, double x, double y) => Assert.True(
        double.IsNaN(expected)
            ? double.IsNaN(actual)
            : BitConverter.DoubleToInt64Bits(expected) == BitConverter.DoubleToInt64Bits(actual),
        string.Create(CultureInfo.InvariantCulture, $"({x:R}, {y:R}): .NET gives {expected:R}, the file gives {actual:R}."));
}
