// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.

// ===================================================================================================
// Portions of the code implemented below are based on the 'Berkeley SoftFloat Release 3e' algorithms.
// ===================================================================================================

// Bodies of dotnet/runtime v10.0.0 MathF.cs and Single.cs, which CSharp2CUDA translates into its CUDA helpers.
// They are .NET's, except at the places marked "CSharp2CUDA", which say what .NET has there.
// CudaDotNetMathTests translates this file, compares it with the helpers and compares it with .NET.

using System;
using System.Numerics;
using static System.MathF;

namespace Supprocom.CSharp2CUDA.DotNet;

[TranspileToCUDA]
internal static class DotNetMathF
{
    private const float SCALEB_C1 = 1.7014118E+38f; // 0x1p127f
    private const float SCALEB_C2 = 1.1754944E-38f; // 0x1p-126f
    private const float SCALEB_C3 = 16777216f; // 0x1p24f
    private const uint PositiveInfinityBits = 0x7F80_0000; // CSharp2CUDA: float.PositiveInfinityBits is internal
    private const uint SmallestNormalBits = 0x0080_0000; // CSharp2CUDA: float.SmallestNormalBits is internal

    [CudaDevice(Name = "net_f32_is_negative")]
    public static bool IsNegative(float f)
    {
        return BitConverter.SingleToInt32Bits(f) < 0;
    }

    [CudaDevice(Name = "net_f32_is_normal")]
    public static bool IsNormal(float f)
    {
        // CSharp2CUDA: .NET has BitConverter.SingleToUInt32Bits here, which it defines as this cast.
        uint bits = (uint)BitConverter.SingleToInt32Bits(Abs(f));
        return (bits - SmallestNormalBits) < (PositiveInfinityBits - SmallestNormalBits);
    }

    [CudaDevice(Name = "net_f32_scale_b")]
    public static float ScaleB(float x, int n)
    {
        // Implementation based on https://git.musl-libc.org/cgit/musl/tree/src/math/scalblnf.c
        //
        // Performs the calculation x * 2^n efficiently. It constructs a float from 2^n by building
        // the correct biased exponent. If n is greater than the maximum exponent (127) or less than
        // the minimum exponent (-126), adjust x and n to compute correct result.

        float y = x;
        if (n > 127)
        {
            y *= SCALEB_C1;
            n -= 127;
            if (n > 127)
            {
                y *= SCALEB_C1;
                n -= 127;
                if (n > 127)
                {
                    n = 127;
                }
            }
        }
        else if (n < -126)
        {
            y *= SCALEB_C2 * SCALEB_C3;
            n += 126 - 24;
            if (n < -126)
            {
                y *= SCALEB_C2 * SCALEB_C3;
                n += 126 - 24;
                if (n < -126)
                {
                    n = -126;
                }
            }
        }

        float u = BitConverter.Int32BitsToSingle(((int)(0x7f + n) << 23));
        return y * u;
    }

    [CudaDevice(Name = "net_f32_ieee_remainder")]
    public static float IEEERemainder(float x, float y)
    {
        if (float.IsNaN(x))
        {
            return x; // IEEE 754-2008: NaN payload must be preserved
        }

        if (float.IsNaN(y))
        {
            return y; // IEEE 754-2008: NaN payload must be preserved
        }

        float regularMod = x % y;

        if (float.IsNaN(regularMod))
        {
            return float.NaN;
        }

        if ((regularMod == 0) && IsNegative(x) /* CSharp2CUDA: .NET has float.IsNegative here, whose body is above */)
        {
            return float.NegativeZero;
        }

        float alternativeResult = (regularMod - (Abs(y) * Sign(x)));

        if (Abs(alternativeResult) == Abs(regularMod))
        {
            float divisionResult = x / y;
            float roundedResult = Round(divisionResult);

            if (Abs(roundedResult) > Abs(divisionResult))
            {
                return alternativeResult;
            }
            else
            {
                return regularMod;
            }
        }

        if (Abs(alternativeResult) < Abs(regularMod))
        {
            return alternativeResult;
        }
        else
        {
            return regularMod;
        }
    }

    [CudaDevice(Name = "net_f32_ilogb")]
    public static int ILogB(float x)
    {
        // This code is based on `ilogbf` from amd/aocl-libm-ose
        // Copyright (C) 2008-2022 Advanced Micro Devices, Inc. All rights reserved.
        //
        // Licensed under the BSD 3-Clause "New" or "Revised" License
        // See THIRD-PARTY-NOTICES.TXT for the full license text

        // CSharp2CUDA: .NET has float.IsNormal here, whose body is above.
        if (!IsNormal(x)) // x is zero, subnormal, infinity, or NaN
        {
            if (x == 0 /* CSharp2CUDA: .NET has float.IsZero here, which is internal */)
            {
                return int.MinValue;
            }

            if (!float.IsFinite(x)) // infinity or NaN
            {
                return int.MaxValue;
            }

            // CSharp2CUDA: .NET has Debug.Assert(float.IsSubnormal(x)) here, which its released build does not contain.
            // CSharp2CUDA: .NET has float.MinExponent, x.TrailingSignificand and float.BiasedExponentLength here, which are internal.
            return -126 - (BitOperations.LeadingZeroCount((uint)BitConverter.SingleToInt32Bits(x) & 0x007F_FFFFU) - 8);
        }

        // CSharp2CUDA: .NET has x.Exponent here, which is internal.
        return (sbyte)((int)((BitConverter.SingleToInt32Bits(x) >> 23) & 0xFF) - 127);
    }
}
