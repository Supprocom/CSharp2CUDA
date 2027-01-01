using Supprocom.CSharp2CUDA.DotNet;
using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaIlogbTests.txt holds the C# of the ILogB module and the CUDA it must produce.
public sealed class CudaIlogbTests
{
    private const string Pairs = nameof(CudaIlogbTests);

    public static TheoryData<string> Cases() => CudaTranslationPairs.Cases(Pairs);

    [Fact]
    public void ILogBMapsToTheHelpersTranslatedFromDotNet()
    {
        var cuda = Translate(CudaTranslationPairs.Source(Pairs, "ilogb_of_double_and_float"));
        AssertContains(
            cuda,
            "= csharp2cuda_net_f64_ilogb(csharp2cuda_temp_",
            "= csharp2cuda_net_f32_ilogb(csharp2cuda_temp_",
            CudaTranslationPairs.Read("Helpers")["helper ILogBHelpers"]["CUDA"]);
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesILogBOfDoubleAndFloatToTheExpectedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    // C# against C#: the source the helpers are translated from, on every power of two and its neighbors.
    [Fact]
    public void ILogBOfTheTranslatedSourceMatchesDotNetAtEveryExponent()
    {
        var doubles = DoubleBits().Select(BitConverter.UInt64BitsToDouble).ToArray();
        var singles = SingleBits().Select(BitConverter.UInt32BitsToSingle).ToArray();

        Assert.Equal(doubles.Select(Math.ILogB).ToArray(), doubles.Select(DotNetMath.ILogB).ToArray());
        Assert.Equal(singles.Select(MathF.ILogB).ToArray(), singles.Select(DotNetMathF.ILogB).ToArray());
    }

    private static SortedSet<ulong> DoubleBits()
    {
        var doubleBits = new SortedSet<ulong>();
        foreach (var sign in new[] { 0UL, 1UL << 63 })
        {
            for (var bit = 0; bit < 63; bit++)
            {
                var power = 1UL << bit;
                doubleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            for (var exponent = 1UL; exponent <= 2046; exponent++)
            {
                var power = exponent << 52;
                doubleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            doubleBits.UnionWith(
            [
                sign, sign | 0x7FEFFFFFFFFFFFFFUL, sign | 0x7FF0000000000000UL, sign | 0x000FFFFFFFFFFFFFUL,
                sign | 0x3FF0000000000000UL, sign | 0x7FF8000000000000UL, sign | 0x7FF0000000000001UL,
                sign | 0x7FFFFFFFFFFFFFFFUL, sign | 0x7FF8000000001234UL, sign | 0x7FF4000000000000UL
            ]);
        }
        return doubleBits;
    }

    private static SortedSet<uint> SingleBits()
    {
        var singleBits = new SortedSet<uint>();
        foreach (var sign in new[] { 0U, 1U << 31 })
        {
            for (var bit = 0; bit < 31; bit++)
            {
                var power = 1U << bit;
                singleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            for (var exponent = 1U; exponent <= 254; exponent++)
            {
                var power = exponent << 23;
                singleBits.UnionWith([sign | power, sign | (power - 1), sign | (power + 1)]);
            }
            singleBits.UnionWith(
            [
                sign, sign | 0x7F7FFFFFU, sign | 0x7F800000U, sign | 0x007FFFFFU, sign | 0x3F800000U,
                sign | 0x7FC00000U, sign | 0x7F800001U, sign | 0x7FFFFFFFU, sign | 0x7FC01234U, sign | 0x7FA00000U
            ]);
        }
        return singleBits;
    }
}
