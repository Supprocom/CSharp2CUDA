// Licensed to the .NET Foundation under one or more agreements.
// The .NET Foundation licenses this file to you under the MIT license.

// ===================================================================================================
// Portions of the code implemented below are based on the 'Berkeley SoftFloat Release 3e' algorithms.
// ===================================================================================================

// Bodies of dotnet/runtime v10.0.0 Math.cs and Double.cs, which CSharp2CUDA translates into its CUDA helpers.
// They are .NET's, except at the places marked "CSharp2CUDA", which say what .NET has there.
// CudaDotNetMathTests translates this file, compares it with the helpers and compares it with .NET.

using System;
using System.Numerics;
using static System.Math;

namespace Supprocom.CSharp2CUDA.DotNet;

[TranspileToCUDA]
internal static class DotNetMath
{
    private const double SCALEB_C1 = 8.98846567431158E+307; // 0x1p1023
    private const double SCALEB_C2 = 2.2250738585072014E-308; // 0x1p-1022
    private const double SCALEB_C3 = 9007199254740992; // 0x1p53
    private const ulong PositiveInfinityBits = 0x7FF0_0000_0000_0000; // CSharp2CUDA: double.PositiveInfinityBits is internal
    private const ulong SmallestNormalBits = 0x0010_0000_0000_0000; // CSharp2CUDA: double.SmallestNormalBits is internal

    [CudaDevice(Name = "net_f64_is_negative")]
    public static bool IsNegative(double d)
    {
        return BitConverter.DoubleToInt64Bits(d) < 0;
    }

    [CudaDevice(Name = "net_f64_is_normal")]
    public static bool IsNormal(double d)
    {
        // CSharp2CUDA: .NET has BitConverter.DoubleToUInt64Bits here, which it defines as this cast.
        ulong bits = (ulong)BitConverter.DoubleToInt64Bits(Abs(d));
        return (bits - SmallestNormalBits) < (PositiveInfinityBits - SmallestNormalBits);
    }

    [CudaDevice(Name = "net_f64_scale_b")]
    public static double ScaleB(double x, int n)
    {
        // Implementation based on https://git.musl-libc.org/cgit/musl/tree/src/math/scalbln.c
        //
        // Performs the calculation x * 2^n efficiently. It constructs a double from 2^n by building
        // the correct biased exponent. If n is greater than the maximum exponent (1023) or less than
        // the minimum exponent (-1022), adjust x and n to compute correct result.

        double y = x;
        if (n > 1023)
        {
            y *= SCALEB_C1;
            n -= 1023;
            if (n > 1023)
            {
                y *= SCALEB_C1;
                n -= 1023;
                if (n > 1023)
                {
                    n = 1023;
                }
            }
        }
        else if (n < -1022)
        {
            y *= SCALEB_C2 * SCALEB_C3;
            n += 1022 - 53;
            if (n < -1022)
            {
                y *= SCALEB_C2 * SCALEB_C3;
                n += 1022 - 53;
                if (n < -1022)
                {
                    n = -1022;
                }
            }
        }

        double u = BitConverter.Int64BitsToDouble(((long)(0x3ff + n) << 52));
        return y * u;
    }

    [CudaDevice(Name = "net_f64_ieee_remainder")]
    public static double IEEERemainder(double x, double y)
    {
        if (double.IsNaN(x))
        {
            return x; // IEEE 754-2008: NaN payload must be preserved
        }

        if (double.IsNaN(y))
        {
            return y; // IEEE 754-2008: NaN payload must be preserved
        }

        double regularMod = x % y;

        if (double.IsNaN(regularMod))
        {
            return double.NaN;
        }

        if ((regularMod == 0) && IsNegative(x) /* CSharp2CUDA: .NET has double.IsNegative here, whose body is above */)
        {
            return double.NegativeZero;
        }

        double alternativeResult = (regularMod - (Abs(y) * Sign(x)));

        if (Abs(alternativeResult) == Abs(regularMod))
        {
            double divisionResult = x / y;
            double roundedResult = Round(divisionResult);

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

    [CudaDevice(Name = "net_f64_ilogb")]
    public static int ILogB(double x)
    {
        // This code is based on `ilogb` from amd/aocl-libm-ose
        // Copyright (C) 2008-2022 Advanced Micro Devices, Inc. All rights reserved.
        //
        // Licensed under the BSD 3-Clause "New" or "Revised" License
        // See THIRD-PARTY-NOTICES.TXT for the full license text

        // CSharp2CUDA: .NET has double.IsNormal here, whose body is above.
        if (!IsNormal(x)) // x is zero, subnormal, infinity, or NaN
        {
            if (x == 0 /* CSharp2CUDA: .NET has double.IsZero here, which is internal */)
            {
                return int.MinValue;
            }

            if (!double.IsFinite(x)) // infinity or NaN
            {
                return int.MaxValue;
            }

            // CSharp2CUDA: .NET has Debug.Assert(double.IsSubnormal(x)) here, which its released build does not contain.
            // CSharp2CUDA: .NET has double.MinExponent, x.TrailingSignificand and double.BiasedExponentLength here, which are internal.
            return -1022 - (BitOperations.LeadingZeroCount((ulong)BitConverter.DoubleToInt64Bits(x) & 0x000F_FFFF_FFFF_FFFFUL) - 11);
        }

        // CSharp2CUDA: .NET has x.Exponent here, which is internal.
        return (short)((int)((BitConverter.DoubleToInt64Bits(x) >> 52) & 0x7FF) - 1023);
    }
}
