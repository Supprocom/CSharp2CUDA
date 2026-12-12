namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The fixed edge values of each type, as raw bits.</summary>
internal static class ParityEdges
{
    private static readonly double[] FloatingBases =
    [
        0.0, 1.0, 0.5, 1.5, 2.0, 2.5, 3.0, 0.1, 0.9999999, 1.0000001, 0.25, 0.75, 3.5, 10.0, 100.0, 0.001,
        Math.PI, Math.E, Math.PI / 2.0, Math.PI / 4.0, Math.Sqrt(2.0), 1.0 / 3.0,
        // Powers of two and their neighbours, around the integer widths.
        127.0, 127.5, 128.0, 129.0, 255.0, 255.5, 256.0, 257.0, 32767.0, 32767.5, 32768.0, 32769.0,
        65535.0, 65535.5, 65536.0, 65537.0, 8388607.0, 8388608.0, 8388609.0, 16777215.0, 16777216.0, 16777217.0,
        2147483519.0, 2147483520.0, 2147483647.0, 2147483647.5, 2147483648.0, 2147483649.0, 4294967295.0, 4294967296.0,
        4294967297.0, 9007199254740991.0, 9007199254740992.0, 9007199254740993.0,
        9223372036854774784.0, 9223372036854775807.0, 9223372036854775808.0, 18446744073709549568.0,
        18446744073709551615.0, 18446744073709551616.0,
        // Large and small magnitudes.
        1e10, 1e20, 1e30, 1e38, 1e100, 1e300, 1e-10, 1e-20, 1e-30, 1e-38, 1e-300,
    ];

    public static ulong[] For(ParityType type)
    {
        var values = new List<ulong>();
        var seen = new HashSet<ulong>();
        void Add(ulong bits)
        {
            var masked = ParityTypes.Mask(type, bits);
            if (seen.Add(masked))
                values.Add(masked);
        }

        switch (type)
        {
            case ParityType.Bool:
                Add(0);
                Add(1);
                break;
            case ParityType.F32:
                AddFloats(Add);
                break;
            case ParityType.F64:
                AddDoubles(Add);
                break;
            default:
                AddIntegers(type, Add);
                break;
        }
        return [.. values];
    }

    private static void AddIntegers(ParityType type, Action<ulong> add)
    {
        var width = ParityTypes.Size(type) * 8;
        if (width == 8)
        {
            foreach (var core in new[] { 0UL, 1UL, 255UL, 128UL, 127UL, 2UL, 254UL, 129UL })
                add(core);
            for (var value = 0UL; value < 256; value++)
                add(value);
            return;
        }
        var all = ParityTypes.Mask(type, ulong.MaxValue);
        var signBit = 1UL << (width - 1);
        // The first entries are the ones every cross product includes: keep the values that trap or wrap first.
        foreach (var core in new[] { 0UL, 1UL, all, signBit, signBit - 1, 2UL, all - 1, signBit + 1, 3UL, 10UL })
            add(core);
        foreach (var small in new ulong[] { 0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100 })
        {
            add(small);
            add(unchecked(0UL - small));
        }
        add(all);
        add(signBit);
        add(signBit - 1);
        add(signBit + 1);
        add(signBit - 2);
        add(all - 1);
        for (var bit = 1; bit < width; bit++)
        {
            var power = 1UL << bit;
            add(power);
            add(power - 1);
            add(power + 1);
            add(unchecked(0UL - power));
        }
        add(0x5555_5555_5555_5555UL);
        add(0xAAAA_AAAA_AAAA_AAAAUL);
        add(0x1234_5678_9ABC_DEF0UL);
        add(0xDEAD_BEEF_DEAD_BEEFUL);
        add(0x00FF_00FF_00FF_00FFUL);
        add(0xFF00_FF00_FF00_FF00UL);
        // Values that a narrowing conversion from a wider type turns over.
        add(127);
        add(128);
        add(255);
        add(256);
        add(32767);
        add(32768);
        add(65535);
        add(65536);
    }

    private static void AddFloats(Action<ulong> add)
    {
        foreach (var core in new[]
        {
            0x0000_0000UL, 0x8000_0000UL, 0x3F80_0000UL, 0xBF80_0000UL, 0x7FC0_0000UL, 0x7F80_0000UL, 0xFF80_0000UL, 0x3F00_0000UL,
            0xBF00_0000UL, 0x4000_0000UL, 0x7F7F_FFFFUL, 0xFF7F_FFFFUL, 0x0000_0001UL, 0x0080_0000UL, 0x007F_FFFFUL, 0x4049_0FDBUL,
        })
        {
            add(core);
        }
        foreach (var value in FloatingBases)
        {
            var single = (float)value;
            AddWithNegative(add, BitConverter.SingleToUInt32Bits(single), 0x8000_0000UL);
        }
        AddWithNegative(add, BitConverter.SingleToUInt32Bits(float.MaxValue), 0x8000_0000UL);
        AddWithNegative(add, 0x0080_0000UL, 0x8000_0000UL); // smallest normal
        AddWithNegative(add, 0x0000_0001UL, 0x8000_0000UL); // smallest denormal
        AddWithNegative(add, 0x007F_FFFFUL, 0x8000_0000UL); // largest denormal
        AddWithNegative(add, 0x0040_0000UL, 0x8000_0000UL);
        AddWithNegative(add, 0x7F80_0000UL, 0x8000_0000UL); // infinity
        add(0x7FC0_0000UL); // the default NaN
        add(0xFFC0_0000UL);
        add(0x7FC0_0001UL); // a NaN with a payload
        add(0x7F80_0001UL); // a signaling NaN
        add(0xFFA5_A5A5UL);
        for (var bit = 1; bit < 64; bit++)
        {
            var power = Math.ScaleB(1.0, bit);
            AddWithNegative(add, BitConverter.SingleToUInt32Bits((float)power), 0x8000_0000UL);
            AddWithNegative(add, BitConverter.SingleToUInt32Bits(MathF.BitDecrement((float)power)), 0x8000_0000UL);
            AddWithNegative(add, BitConverter.SingleToUInt32Bits(MathF.BitIncrement((float)power)), 0x8000_0000UL);
        }
    }

    private static void AddDoubles(Action<ulong> add)
    {
        foreach (var core in new[]
        {
            0x0000_0000_0000_0000UL, 0x8000_0000_0000_0000UL, 0x3FF0_0000_0000_0000UL, 0xBFF0_0000_0000_0000UL, 0x7FF8_0000_0000_0000UL,
            0x7FF0_0000_0000_0000UL, 0xFFF0_0000_0000_0000UL, 0x3FE0_0000_0000_0000UL, 0xBFE0_0000_0000_0000UL, 0x4000_0000_0000_0000UL,
            0x7FEF_FFFF_FFFF_FFFFUL, 0xFFEF_FFFF_FFFF_FFFFUL, 0x0000_0000_0000_0001UL, 0x0010_0000_0000_0000UL, 0x000F_FFFF_FFFF_FFFFUL,
            0x4009_21FB_5444_2D18UL,
        })
        {
            add(core);
        }
        foreach (var value in FloatingBases)
            AddWithNegative(add, BitConverter.DoubleToUInt64Bits(value), 0x8000_0000_0000_0000UL);
        AddWithNegative(add, BitConverter.DoubleToUInt64Bits(double.MaxValue), 0x8000_0000_0000_0000UL);
        AddWithNegative(add, 0x0010_0000_0000_0000UL, 0x8000_0000_0000_0000UL); // smallest normal
        AddWithNegative(add, 0x0000_0000_0000_0001UL, 0x8000_0000_0000_0000UL); // smallest denormal
        AddWithNegative(add, 0x000F_FFFF_FFFF_FFFFUL, 0x8000_0000_0000_0000UL); // largest denormal
        AddWithNegative(add, 0x0008_0000_0000_0000UL, 0x8000_0000_0000_0000UL);
        AddWithNegative(add, 0x7FF0_0000_0000_0000UL, 0x8000_0000_0000_0000UL); // infinity
        add(0x7FF8_0000_0000_0000UL); // the default NaN
        add(0xFFF8_0000_0000_0000UL);
        add(0x7FF8_0000_0000_0001UL); // a NaN with a payload
        add(0x7FF0_0000_0000_0001UL); // a signaling NaN
        add(0xFFF5_A5A5_A5A5_A5A5UL);
        for (var bit = 1; bit < 128; bit++)
        {
            var power = Math.ScaleB(1.0, bit);
            AddWithNegative(add, BitConverter.DoubleToUInt64Bits(power), 0x8000_0000_0000_0000UL);
            AddWithNegative(add, BitConverter.DoubleToUInt64Bits(Math.BitDecrement(power)), 0x8000_0000_0000_0000UL);
            AddWithNegative(add, BitConverter.DoubleToUInt64Bits(Math.BitIncrement(power)), 0x8000_0000_0000_0000UL);
        }
    }

    private static void AddWithNegative(Action<ulong> add, ulong bits, ulong signBit)
    {
        add(bits);
        add(bits | signBit);
    }
}
