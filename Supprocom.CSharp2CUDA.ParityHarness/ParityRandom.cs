namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>SplitMix64: a fixed, documented generator, so a seed gives the same inputs on every runtime.</summary>
internal sealed class ParityRandom(ulong seed)
{
    private ulong state = seed;

    public ulong NextBits()
    {
        state += 0x9E37_79B9_7F4A_7C15UL;
        var z = state;
        z = (z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9UL;
        z = (z ^ (z >> 27)) * 0x94D0_49BB_1331_11EBUL;
        return z ^ (z >> 31);
    }

    /// <summary>A uniform integer in [0, bound).</summary>
    public ulong NextBelow(ulong bound)
    {
        if (bound <= 1)
            return 0;
        var limit = ulong.MaxValue - (ulong.MaxValue % bound);
        ulong value;
        do
        {
            value = NextBits();
        }
        while (value >= limit);
        return value % bound;
    }

    /// <summary>A uniform double in [0, 1).</summary>
    public double NextUnit() => (NextBits() >> 11) * (1.0 / (1UL << 53));
}
