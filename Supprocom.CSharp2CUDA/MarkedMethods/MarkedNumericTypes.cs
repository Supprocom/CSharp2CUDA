using System.Globalization;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Exact .NET numeric type helpers (<c>decimal</c>, <c>Half</c>, <c>Int128</c>/<c>UInt128</c>,
/// <c>Complex</c>, <c>BigInteger</c>, and scalarized <c>Vector64/128/256/Vector&lt;T&gt;</c>)
/// for marked methods.
/// </summary>
internal static class MarkedNumericTypes
{
    internal enum NumericTypeKind
    {
        None,
        Decimal,
        Half,
        Int128,
        UInt128,
        Complex,
        BigInteger,
        Vector64,
        Vector128,
        Vector256,
        Vector
    }

    public const string DecimalHelper = """
        // Licensed to the .NET Foundation under one or more agreements.
        // The .NET Foundation licenses this file to you under the MIT license.
        // Exact 96-bit base-10 decimal arithmetic matching System.Decimal semantics and decimal.GetBits layout.
        struct csharp2cuda_decimal
        {
            unsigned int lo;
            unsigned int mid;
            unsigned int hi;
            unsigned int flags;
        };
        struct csharp2cuda_dec_u192
        {
            unsigned int w[6];
        };
        static __device__ __forceinline__ int csharp2cuda_dec_scale(csharp2cuda_decimal d) { return (int)((d.flags >> 16) & 0xffu); }
        static __device__ __forceinline__ bool csharp2cuda_dec_neg(csharp2cuda_decimal d) { return (d.flags & 0x80000000u) != 0u; }
        static __device__ __forceinline__ bool csharp2cuda_dec_is_zero(csharp2cuda_decimal d) { return (d.lo | d.mid | d.hi) == 0u; }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_dec_pack(unsigned int lo, unsigned int mid, unsigned int hi, int scale, bool negative)
        {
            csharp2cuda_decimal r = { lo, mid, hi, ((unsigned int)scale << 16) | (negative ? 0x80000000u : 0u) };
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u192 csharp2cuda_dec_u192_from96(unsigned int lo, unsigned int mid, unsigned int hi)
        {
            csharp2cuda_dec_u192 r = { { lo, mid, hi, 0u, 0u, 0u } };
            return r;
        }
        static __device__ __forceinline__ bool csharp2cuda_dec_u192_is_zero(csharp2cuda_dec_u192 a)
        {
            return (a.w[0] | a.w[1] | a.w[2] | a.w[3] | a.w[4] | a.w[5]) == 0u;
        }
        static __device__ __forceinline__ bool csharp2cuda_dec_u192_fits96(csharp2cuda_dec_u192 a)
        {
            return (a.w[3] | a.w[4] | a.w[5]) == 0u;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u192_mul10(csharp2cuda_dec_u192* a)
        {
            unsigned long long carry = 0ull;
            for (int i = 0; i < 6; i++)
            {
                unsigned long long cur = (unsigned long long)a->w[i] * 10ull + carry;
                a->w[i] = (unsigned int)cur;
                carry = cur >> 32;
            }
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u192_scale10(csharp2cuda_dec_u192* a, int count)
        {
            for (int i = 0; i < count; i++) csharp2cuda_dec_u192_mul10(a);
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_dec_u192_div10(csharp2cuda_dec_u192* a)
        {
            unsigned long long rem = 0ull;
            for (int i = 5; i >= 0; i--)
            {
                unsigned long long cur = (rem << 32) | (unsigned long long)a->w[i];
                a->w[i] = (unsigned int)(cur / 10ull);
                rem = cur % 10ull;
            }
            return (unsigned int)rem;
        }
        static __device__ __forceinline__ int csharp2cuda_dec_u192_cmp(csharp2cuda_dec_u192 a, csharp2cuda_dec_u192 b)
        {
            for (int i = 5; i >= 0; i--)
            {
                if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
            }
            return 0;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u192 csharp2cuda_dec_u192_add(csharp2cuda_dec_u192 a, csharp2cuda_dec_u192 b)
        {
            csharp2cuda_dec_u192 r = {};
            unsigned long long carry = 0ull;
            for (int i = 0; i < 6; i++)
            {
                unsigned long long cur = (unsigned long long)a.w[i] + (unsigned long long)b.w[i] + carry;
                r.w[i] = (unsigned int)cur;
                carry = cur >> 32;
            }
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u192 csharp2cuda_dec_u192_sub(csharp2cuda_dec_u192 a, csharp2cuda_dec_u192 b)
        {
            csharp2cuda_dec_u192 r = {};
            unsigned long long borrow = 0ull;
            for (int i = 0; i < 6; i++)
            {
                unsigned long long ai = (unsigned long long)a.w[i];
                unsigned long long bi = (unsigned long long)b.w[i] + borrow;
                if (ai >= bi) { r.w[i] = (unsigned int)(ai - bi); borrow = 0ull; }
                else { r.w[i] = (unsigned int)((1ull << 32) + ai - bi); borrow = 1ull; }
            }
            return r;
        }
        static __device__ __forceinline__ bool csharp2cuda_dec_u96_inc(unsigned int* lo, unsigned int* mid, unsigned int* hi)
        {
            if (++(*lo) != 0u) return false;
            if (++(*mid) != 0u) return false;
            return ++(*hi) == 0u;
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_dec_normalize_192(csharp2cuda_dec_u192 mag, int scale, bool negative, csharp2cuda_error* error, int ovf_code)
        {
            bool sticky = false;
            unsigned int last_digit = 0u;
            bool rounded = false;
            while (!csharp2cuda_dec_u192_fits96(mag) || scale > 28)
            {
                if (scale == 0)
                {
                    csharp2cuda_throw(error, ovf_code);
                    return {};
                }
                if (rounded && last_digit != 0u) sticky = true;
                last_digit = csharp2cuda_dec_u192_div10(&mag);
                rounded = true;
                scale--;
            }
            unsigned int lo = mag.w[0];
            unsigned int mid = mag.w[1];
            unsigned int hi = mag.w[2];
            if (rounded && (last_digit > 5u || (last_digit == 5u && (sticky || (lo & 1u) != 0u))))
            {
                if (csharp2cuda_dec_u96_inc(&lo, &mid, &hi))
                {
                    if (scale == 0)
                    {
                        csharp2cuda_throw(error, ovf_code);
                        return {};
                    }
                    lo = 0x9999999Au;
                    mid = 0x99999999u;
                    hi = 0x19999999u;
                    scale--;
                }
            }
            return csharp2cuda_dec_pack(lo, mid, hi, scale, negative);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_neg(csharp2cuda_decimal a)
        {
            a.flags ^= 0x80000000u;
            return a;
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_abs(csharp2cuda_decimal a)
        {
            a.flags &= ~0x80000000u;
            return a;
        }
        static __device__ __forceinline__ int csharp2cuda_decimal_compare(csharp2cuda_decimal a, csharp2cuda_decimal b)
        {
            bool za = csharp2cuda_dec_is_zero(a);
            bool zb = csharp2cuda_dec_is_zero(b);
            if (za && zb) return 0;
            if (za) return csharp2cuda_dec_neg(b) ? 1 : -1;
            if (zb) return csharp2cuda_dec_neg(a) ? -1 : 1;
            bool na = csharp2cuda_dec_neg(a);
            bool nb = csharp2cuda_dec_neg(b);
            if (na != nb) return na ? -1 : 1;
            int sa = csharp2cuda_dec_scale(a);
            int sb = csharp2cuda_dec_scale(b);
            csharp2cuda_dec_u192 ma = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            csharp2cuda_dec_u192 mb = csharp2cuda_dec_u192_from96(b.lo, b.mid, b.hi);
            if (sa < sb) csharp2cuda_dec_u192_scale10(&ma, sb - sa);
            else if (sb < sa) csharp2cuda_dec_u192_scale10(&mb, sa - sb);
            int cmp = csharp2cuda_dec_u192_cmp(ma, mb);
            return na ? -cmp : cmp;
        }
        static __device__ __forceinline__ bool csharp2cuda_decimal_equals(csharp2cuda_decimal a, csharp2cuda_decimal b)
        {
            return csharp2cuda_decimal_compare(a, b) == 0;
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_add_core(csharp2cuda_decimal a, csharp2cuda_decimal b, bool subtract, csharp2cuda_error* error, int ovf_code)
        {
            int sa = csharp2cuda_dec_scale(a);
            int sb = csharp2cuda_dec_scale(b);
            bool na = csharp2cuda_dec_neg(a);
            bool nb = csharp2cuda_dec_neg(b) ^ subtract;
            int s = sa > sb ? sa : sb;
            csharp2cuda_dec_u192 ma = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            csharp2cuda_dec_u192 mb = csharp2cuda_dec_u192_from96(b.lo, b.mid, b.hi);
            if (sa < s) csharp2cuda_dec_u192_scale10(&ma, s - sa);
            if (sb < s) csharp2cuda_dec_u192_scale10(&mb, s - sb);
            if (na == nb)
            {
                csharp2cuda_dec_u192 sum = csharp2cuda_dec_u192_add(ma, mb);
                return csharp2cuda_dec_normalize_192(sum, s, na, error, ovf_code);
            }
            int cmp = csharp2cuda_dec_u192_cmp(ma, mb);
            if (cmp == 0)
            {
                bool zero_neg = sa == sb ? na : (sa < sb ? (csharp2cuda_dec_is_zero(a) ? nb : na) : (csharp2cuda_dec_is_zero(b) ? na : nb));
                return csharp2cuda_dec_pack(0u, 0u, 0u, s, zero_neg);
            }
            if (cmp > 0)
                return csharp2cuda_dec_normalize_192(csharp2cuda_dec_u192_sub(ma, mb), s, na, error, ovf_code);
            return csharp2cuda_dec_normalize_192(csharp2cuda_dec_u192_sub(mb, ma), s, nb, error, ovf_code);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_add(csharp2cuda_decimal a, csharp2cuda_decimal b, csharp2cuda_error* error, int ovf_code)
        {
            return csharp2cuda_decimal_add_core(a, b, false, error, ovf_code);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_sub(csharp2cuda_decimal a, csharp2cuda_decimal b, csharp2cuda_error* error, int ovf_code)
        {
            return csharp2cuda_decimal_add_core(a, b, true, error, ovf_code);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_mul(csharp2cuda_decimal a, csharp2cuda_decimal b, csharp2cuda_error* error, int ovf_code)
        {
            int s = csharp2cuda_dec_scale(a) + csharp2cuda_dec_scale(b);
            if ((a.mid | a.hi | b.mid | b.hi) == 0u)
            {
                if (s > 47) return {};
            }
            else if (csharp2cuda_dec_is_zero(a) || csharp2cuda_dec_is_zero(b))
            {
                return {};
            }
            unsigned int aw[3] = { a.lo, a.mid, a.hi };
            unsigned int bw[3] = { b.lo, b.mid, b.hi };
            csharp2cuda_dec_u192 prod = {};
            for (int i = 0; i < 3; i++)
            {
                unsigned long long carry = 0ull;
                for (int j = 0; j < 3; j++)
                {
                    unsigned long long cur = (unsigned long long)prod.w[i + j] + (unsigned long long)aw[i] * (unsigned long long)bw[j] + carry;
                    prod.w[i + j] = (unsigned int)cur;
                    carry = cur >> 32;
                }
                prod.w[i + 3] = (unsigned int)((unsigned long long)prod.w[i + 3] + carry);
            }
            bool neg = csharp2cuda_dec_neg(a) != csharp2cuda_dec_neg(b);
            return csharp2cuda_dec_normalize_192(prod, s, neg, error, ovf_code);
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u128_shl1(unsigned int w[4])
        {
            w[3] = (w[3] << 1) | (w[2] >> 31);
            w[2] = (w[2] << 1) | (w[1] >> 31);
            w[1] = (w[1] << 1) | (w[0] >> 31);
            w[0] <<= 1;
        }
        static __device__ __forceinline__ bool csharp2cuda_dec_u128_ge(const unsigned int a[4], const unsigned int b[4])
        {
            for (int i = 3; i >= 0; i--)
            {
                if (a[i] != b[i]) return a[i] > b[i];
            }
            return true;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u128_sub_inplace(unsigned int a[4], const unsigned int b[4])
        {
            unsigned long long borrow = 0ull;
            for (int i = 0; i < 4; i++)
            {
                unsigned long long ai = (unsigned long long)a[i];
                unsigned long long bi = (unsigned long long)b[i] + borrow;
                if (ai >= bi) { a[i] = (unsigned int)(ai - bi); borrow = 0ull; }
                else { a[i] = (unsigned int)((1ull << 32) + ai - bi); borrow = 1ull; }
            }
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u96_div_rem(const unsigned int a[3], const unsigned int b[3], unsigned int q[3], unsigned int r[3])
        {
            q[0] = q[1] = q[2] = 0u;
            unsigned int rem[4] = { 0u, 0u, 0u, 0u };
            unsigned int div[4] = { b[0], b[1], b[2], 0u };
            for (int bit = 95; bit >= 0; bit--)
            {
                csharp2cuda_dec_u128_shl1(rem);
                rem[0] |= (a[bit >> 5] >> (bit & 31)) & 1u;
                if (csharp2cuda_dec_u128_ge(rem, div))
                {
                    csharp2cuda_dec_u128_sub_inplace(rem, div);
                    q[bit >> 5] |= 1u << (bit & 31);
                }
            }
            r[0] = rem[0]; r[1] = rem[1]; r[2] = rem[2];
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_div(csharp2cuda_decimal a, csharp2cuda_decimal b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (csharp2cuda_dec_is_zero(b))
            {
                csharp2cuda_throw(error, div0_code);
                return {};
            }
            bool neg = csharp2cuda_dec_neg(a) != csharp2cuda_dec_neg(b);
            int scale = csharp2cuda_dec_scale(a) - csharp2cuda_dec_scale(b);
            if (csharp2cuda_dec_is_zero(a)) return csharp2cuda_dec_pack(0u, 0u, 0u, scale > 0 ? scale : 0, neg);
            unsigned int ma[3] = { a.lo, a.mid, a.hi };
            unsigned int mb[3] = { b.lo, b.mid, b.hi };
            unsigned int q[3] = { 0u, 0u, 0u };
            unsigned int r[3] = { 0u, 0u, 0u };
            csharp2cuda_dec_u96_div_rem(ma, mb, q, r);
            bool had_rem = (r[0] | r[1] | r[2]) != 0u;
            unsigned int div4[4] = { mb[0], mb[1], mb[2], 0u };
            while (scale < 0 || ((r[0] | r[1] | r[2]) != 0u && scale < 28))
            {
                unsigned int r10[4] = { 0u, 0u, 0u, 0u };
                unsigned long long carry = 0ull;
                for (int i = 0; i < 3; i++)
                {
                    unsigned long long cur = (unsigned long long)r[i] * 10ull + carry;
                    r10[i] = (unsigned int)cur;
                    carry = cur >> 32;
                }
                r10[3] = (unsigned int)carry;
                unsigned int digit = 0u;
                unsigned int next_r[4] = { 0u, 0u, 0u, 0u };
                for (int bit = 99; bit >= 0; bit--)
                {
                    csharp2cuda_dec_u128_shl1(next_r);
                    next_r[0] |= (r10[bit >> 5] >> (bit & 31)) & 1u;
                    if (csharp2cuda_dec_u128_ge(next_r, div4))
                    {
                        csharp2cuda_dec_u128_sub_inplace(next_r, div4);
                        digit |= 1u << (bit & 31);
                    }
                }
                unsigned int nq[3] = { 0u, 0u, 0u };
                unsigned long long qc = (unsigned long long)digit;
                for (int i = 0; i < 3; i++)
                {
                    unsigned long long cur = (unsigned long long)q[i] * 10ull + qc;
                    nq[i] = (unsigned int)cur;
                    qc = cur >> 32;
                }
                if (qc != 0ull)
                {
                    if (scale < 0)
                    {
                        csharp2cuda_throw(error, ovf_code);
                        return {};
                    }
                    break;
                }
                q[0] = nq[0]; q[1] = nq[1]; q[2] = nq[2];
                r[0] = next_r[0]; r[1] = next_r[1]; r[2] = next_r[2];
                scale++;
            }
            if ((r[0] | r[1] | r[2]) != 0u)
            {
                unsigned int r2[4] = { r[0], r[1], r[2], 0u };
                csharp2cuda_dec_u128_shl1(r2);
                int cmp = 0;
                for (int i = 3; i >= 0; i--)
                {
                    if (r2[i] != div4[i]) { cmp = r2[i] > div4[i] ? 1 : -1; break; }
                }
                if (cmp > 0 || (cmp == 0 && (q[0] & 1u) != 0u))
                {
                    if (csharp2cuda_dec_u96_inc(&q[0], &q[1], &q[2]))
                    {
                        if (scale == 0)
                        {
                            csharp2cuda_throw(error, ovf_code);
                            return {};
                        }
                        q[0] = 0x9999999Au;
                        q[1] = 0x99999999u;
                        q[2] = 0x19999999u;
                        scale--;
                    }
                }
            }
            if (had_rem)
            {
                while (scale > 0)
                {
                    unsigned long long rem10 = 0ull;
                    unsigned int tq[3] = { q[0], q[1], q[2] };
                    for (int i = 2; i >= 0; i--)
                    {
                        unsigned long long cur = (rem10 << 32) | (unsigned long long)tq[i];
                        tq[i] = (unsigned int)(cur / 10ull);
                        rem10 = cur % 10ull;
                    }
                    if (rem10 != 0ull) break;
                    q[0] = tq[0]; q[1] = tq[1]; q[2] = tq[2];
                    scale--;
                }
            }
            return csharp2cuda_dec_pack(q[0], q[1], q[2], scale, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_rem(csharp2cuda_decimal a, csharp2cuda_decimal b, csharp2cuda_error* error, int div0_code)
        {
            if (csharp2cuda_dec_is_zero(b))
            {
                csharp2cuda_throw(error, div0_code);
                return {};
            }
            if (csharp2cuda_dec_is_zero(a)) return a;
            int sa = csharp2cuda_dec_scale(a);
            int sb = csharp2cuda_dec_scale(b);
            int s = sa > sb ? sa : sb;
            bool neg = csharp2cuda_dec_neg(a);
            csharp2cuda_dec_u192 ma = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            csharp2cuda_dec_u192 mb = csharp2cuda_dec_u192_from96(b.lo, b.mid, b.hi);
            if (sa < s) csharp2cuda_dec_u192_scale10(&ma, s - sa);
            if (sb < s) csharp2cuda_dec_u192_scale10(&mb, s - sb);
            if (csharp2cuda_dec_u192_cmp(ma, mb) < 0) return a;
            csharp2cuda_dec_u192 rem = {};
            for (int bit = 191; bit >= 0; bit--)
            {
                for (int i = 5; i > 0; i--) rem.w[i] = (rem.w[i] << 1) | (rem.w[i - 1] >> 31);
                rem.w[0] = (rem.w[0] << 1) | ((ma.w[bit >> 5] >> (bit & 31)) & 1u);
                if (csharp2cuda_dec_u192_cmp(rem, mb) >= 0)
                    rem = csharp2cuda_dec_u192_sub(rem, mb);
            }
            return csharp2cuda_dec_pack(rem.w[0], rem.w[1], rem.w[2], s, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_truncate(csharp2cuda_decimal a)
        {
            int s = csharp2cuda_dec_scale(a);
            if (s == 0) return a;
            csharp2cuda_dec_u192 mag = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            for (int i = 0; i < s; i++) csharp2cuda_dec_u192_div10(&mag);
            return csharp2cuda_dec_pack(mag.w[0], mag.w[1], mag.w[2], 0, csharp2cuda_dec_neg(a));
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_floor(csharp2cuda_decimal a)
        {
            int s = csharp2cuda_dec_scale(a);
            if (s == 0) return a;
            csharp2cuda_dec_u192 mag = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            bool has_rem = false;
            for (int i = 0; i < s; i++)
            {
                if (csharp2cuda_dec_u192_div10(&mag) != 0u) has_rem = true;
            }
            unsigned int lo = mag.w[0];
            unsigned int mid = mag.w[1];
            unsigned int hi = mag.w[2];
            bool neg = csharp2cuda_dec_neg(a);
            if (neg && has_rem) csharp2cuda_dec_u96_inc(&lo, &mid, &hi);
            return csharp2cuda_dec_pack(lo, mid, hi, 0, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_ceiling(csharp2cuda_decimal a)
        {
            int s = csharp2cuda_dec_scale(a);
            if (s == 0) return a;
            csharp2cuda_dec_u192 mag = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            bool has_rem = false;
            for (int i = 0; i < s; i++)
            {
                if (csharp2cuda_dec_u192_div10(&mag) != 0u) has_rem = true;
            }
            unsigned int lo = mag.w[0];
            unsigned int mid = mag.w[1];
            unsigned int hi = mag.w[2];
            bool neg = csharp2cuda_dec_neg(a);
            if (!neg && has_rem) csharp2cuda_dec_u96_inc(&lo, &mid, &hi);
            return csharp2cuda_dec_pack(lo, mid, hi, 0, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_round(csharp2cuda_decimal a, int decimals, int mode, csharp2cuda_error* error, int arg_err_code)
        {
            if (decimals < 0 || decimals > 28 || mode < 0 || mode > 4)
            {
                csharp2cuda_throw(error, arg_err_code);
                return {};
            }
            int s = csharp2cuda_dec_scale(a);
            if (decimals >= s) return a;
            int drop = s - decimals;
            csharp2cuda_dec_u192 mag = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            bool sticky = false;
            for (int i = 0; i < drop - 1; i++)
            {
                if (csharp2cuda_dec_u192_div10(&mag) != 0u) sticky = true;
            }
            unsigned int digit = csharp2cuda_dec_u192_div10(&mag);
            unsigned int lo = mag.w[0];
            unsigned int mid = mag.w[1];
            unsigned int hi = mag.w[2];
            bool neg = csharp2cuda_dec_neg(a);
            bool has_fraction = digit != 0u || sticky;
            bool round_up = false;
            if (mode == 0) round_up = digit > 5u || (digit == 5u && (sticky || (lo & 1u) != 0u));
            else if (mode == 1) round_up = digit >= 5u;
            else if (mode == 2) round_up = false;
            else if (mode == 3) round_up = neg && has_fraction;
            else round_up = !neg && has_fraction;
            if (round_up) csharp2cuda_dec_u96_inc(&lo, &mid, &hi);
            return csharp2cuda_dec_pack(lo, mid, hi, decimals, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_i32(int v)
        {
            if (v < 0) return csharp2cuda_dec_pack((unsigned int)(0u - (unsigned int)v), 0u, 0u, 0, true);
            return csharp2cuda_dec_pack((unsigned int)v, 0u, 0u, 0, false);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_u32(unsigned int v)
        {
            return csharp2cuda_dec_pack(v, 0u, 0u, 0, false);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_i64(long long v)
        {
            bool neg = v < 0LL;
            unsigned long long mag = neg ? (0ull - (unsigned long long)v) : (unsigned long long)v;
            return csharp2cuda_dec_pack((unsigned int)mag, (unsigned int)(mag >> 32), 0u, 0, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_u64(unsigned long long v)
        {
            return csharp2cuda_dec_pack((unsigned int)v, (unsigned int)(v >> 32), 0u, 0, false);
        }
        static __device__ __forceinline__ int csharp2cuda_decimal_to_i32(csharp2cuda_decimal a, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_decimal t = csharp2cuda_decimal_truncate(a);
            if (t.hi != 0u || t.mid != 0u) { csharp2cuda_throw(error, ovf_code); return 0; }
            bool neg = csharp2cuda_dec_neg(t);
            if (!neg && t.lo > 0x7fffffffu) { csharp2cuda_throw(error, ovf_code); return 0; }
            if (neg && t.lo > 0x80000000u) { csharp2cuda_throw(error, ovf_code); return 0; }
            return neg ? csharp2cuda_i32_from_bits(0u - t.lo) : (int)t.lo;
        }
        static __device__ __forceinline__ long long csharp2cuda_decimal_to_i64(csharp2cuda_decimal a, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_decimal t = csharp2cuda_decimal_truncate(a);
            if (t.hi != 0u) { csharp2cuda_throw(error, ovf_code); return 0LL; }
            unsigned long long mag = ((unsigned long long)t.mid << 32) | (unsigned long long)t.lo;
            bool neg = csharp2cuda_dec_neg(t);
            if (!neg && mag > 0x7fffffffffffffffull) { csharp2cuda_throw(error, ovf_code); return 0LL; }
            if (neg && mag > 0x8000000000000000ull) { csharp2cuda_throw(error, ovf_code); return 0LL; }
            return neg ? csharp2cuda_i64_from_bits(0ull - mag) : (long long)mag;
        }
        struct csharp2cuda_dec_u256
        {
            unsigned int w[8];
        };
        static __device__ __forceinline__ int csharp2cuda_dec_u192_bitlen(csharp2cuda_dec_u192 a)
        {
            for (int i = 5; i >= 0; i--)
            {
                if (a.w[i] != 0u)
                {
                    unsigned int v = a.w[i];
                    int b = 0;
                    while (v != 0u) { v >>= 1; b++; }
                    return i * 32 + b;
                }
            }
            return 0;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u192 csharp2cuda_dec_u192_shl(csharp2cuda_dec_u192 a, int shift)
        {
            if (shift <= 0) return a;
            csharp2cuda_dec_u192 r = {};
            int ws = shift >> 5;
            int bs = shift & 31;
            for (int i = 0; i < 6; i++)
            {
                if (i + ws >= 6) break;
                r.w[i + ws] |= a.w[i] << bs;
                if (bs != 0 && i + ws + 1 < 6) r.w[i + ws + 1] |= a.w[i] >> (32 - bs);
            }
            return r;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u192_shr1(csharp2cuda_dec_u192* a)
        {
            for (int i = 0; i < 5; i++) a->w[i] = (a->w[i] >> 1) | (a->w[i + 1] << 31);
            a->w[5] >>= 1;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_to_binary_fp(csharp2cuda_decimal a, int prec, unsigned long long* sig_out, int* exp_out)
        {
            csharp2cuda_dec_u192 m = csharp2cuda_dec_u192_from96(a.lo, a.mid, a.hi);
            csharp2cuda_dec_u192 d = csharp2cuda_dec_u192_from96(1u, 0u, 0u);
            csharp2cuda_dec_u192_scale10(&d, csharp2cuda_dec_scale(a));
            int e = csharp2cuda_dec_u192_bitlen(m) - csharp2cuda_dec_u192_bitlen(d);
            if (e >= 0)
            {
                if (csharp2cuda_dec_u192_cmp(m, csharp2cuda_dec_u192_shl(d, e)) < 0) e--;
            }
            else
            {
                if (csharp2cuda_dec_u192_cmp(csharp2cuda_dec_u192_shl(m, -e), d) < 0) e--;
            }
            int shift = (prec - 1) - e;
            csharp2cuda_dec_u192 num = shift >= 0 ? csharp2cuda_dec_u192_shl(m, shift) : m;
            csharp2cuda_dec_u192 den = shift >= 0 ? d : csharp2cuda_dec_u192_shl(d, -shift);
            csharp2cuda_dec_u192 cur_den = csharp2cuda_dec_u192_shl(den, prec - 1);
            unsigned long long q = 0ull;
            for (int bit = prec - 1; bit >= 0; bit--)
            {
                if (csharp2cuda_dec_u192_cmp(num, cur_den) >= 0)
                {
                    num = csharp2cuda_dec_u192_sub(num, cur_den);
                    q |= 1ull << bit;
                }
                csharp2cuda_dec_u192_shr1(&cur_den);
            }
            csharp2cuda_dec_u192 rem2 = csharp2cuda_dec_u192_shl(num, 1);
            int cmp = csharp2cuda_dec_u192_cmp(rem2, den);
            if (cmp > 0 || (cmp == 0 && (q & 1ull) != 0ull))
            {
                q++;
                if (q == (1ull << prec)) { q >>= 1; e++; }
            }
            *sig_out = q;
            *exp_out = e;
        }
        static __device__ __forceinline__ double csharp2cuda_decimal_to_f64(csharp2cuda_decimal a)
        {
            if (csharp2cuda_dec_is_zero(a)) return csharp2cuda_dec_neg(a) ? __longlong_as_double((long long)0x8000000000000000ull) : 0.0;
            unsigned long long q = 0ull;
            int e = 0;
            csharp2cuda_dec_to_binary_fp(a, 53, &q, &e);
            unsigned long long bits = (csharp2cuda_dec_neg(a) ? 0x8000000000000000ull : 0ull)
                | ((unsigned long long)(e + 1023) << 52)
                | (q & 0x000fffffffffffffull);
            return __longlong_as_double((long long)bits);
        }
        static __device__ __forceinline__ float csharp2cuda_decimal_to_f32(csharp2cuda_decimal a)
        {
            if (csharp2cuda_dec_is_zero(a)) return csharp2cuda_dec_neg(a) ? __int_as_float((int)0x80000000u) : 0.0f;
            unsigned long long q = 0ull;
            int e = 0;
            csharp2cuda_dec_to_binary_fp(a, 24, &q, &e);
            unsigned int bits = (csharp2cuda_dec_neg(a) ? 0x80000000u : 0u)
                | ((unsigned int)(e + 127) << 23)
                | ((unsigned int)q & 0x007fffffu);
            return __int_as_float((int)bits);
        }
        static __device__ __forceinline__ csharp2cuda_dec_u256 csharp2cuda_dec_u256_from_u64(unsigned long long v)
        {
            csharp2cuda_dec_u256 r = { { (unsigned int)v, (unsigned int)(v >> 32), 0u, 0u, 0u, 0u, 0u, 0u } };
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u256 csharp2cuda_dec_u256_shl(csharp2cuda_dec_u256 a, int shift)
        {
            if (shift <= 0) return a;
            csharp2cuda_dec_u256 r = {};
            int ws = shift >> 5;
            int bs = shift & 31;
            for (int i = 0; i < 8; i++)
            {
                if (i + ws >= 8) break;
                r.w[i + ws] |= a.w[i] << bs;
                if (bs != 0 && i + ws + 1 < 8) r.w[i + ws + 1] |= a.w[i] >> (32 - bs);
            }
            return r;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u256_shr1(csharp2cuda_dec_u256* a)
        {
            for (int i = 0; i < 7; i++) a->w[i] = (a->w[i] >> 1) | (a->w[i + 1] << 31);
            a->w[7] >>= 1;
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u256_mul10(csharp2cuda_dec_u256* a)
        {
            unsigned long long carry = 0ull;
            for (int i = 0; i < 8; i++)
            {
                unsigned long long cur = (unsigned long long)a->w[i] * 10ull + carry;
                a->w[i] = (unsigned int)cur;
                carry = cur >> 32;
            }
        }
        static __device__ __forceinline__ void csharp2cuda_dec_u256_scale10(csharp2cuda_dec_u256* a, int count)
        {
            for (int i = 0; i < count; i++) csharp2cuda_dec_u256_mul10(a);
        }
        static __device__ __forceinline__ csharp2cuda_dec_u256 csharp2cuda_dec_u256_mul_u64(csharp2cuda_dec_u256 a, unsigned long long factor)
        {
            csharp2cuda_dec_u256 r = {};
            unsigned long long f0 = factor & 0xffffffffull;
            unsigned long long f1 = factor >> 32;
            unsigned long long carry = 0ull;
            for (int i = 0; i < 8; i++)
            {
                unsigned long long cur = (unsigned long long)a.w[i] * f0 + carry;
                r.w[i] = (unsigned int)cur;
                carry = cur >> 32;
            }
            if (f1 != 0ull)
            {
                carry = 0ull;
                for (int i = 0; i < 7; i++)
                {
                    unsigned long long cur = (unsigned long long)r.w[i + 1] + (unsigned long long)a.w[i] * f1 + carry;
                    r.w[i + 1] = (unsigned int)cur;
                    carry = cur >> 32;
                }
            }
            return r;
        }
        static __device__ __forceinline__ int csharp2cuda_dec_u256_cmp(csharp2cuda_dec_u256 a, csharp2cuda_dec_u256 b)
        {
            for (int i = 7; i >= 0; i--)
            {
                if (a.w[i] != b.w[i]) return a.w[i] < b.w[i] ? -1 : 1;
            }
            return 0;
        }
        static __device__ __forceinline__ csharp2cuda_dec_u256 csharp2cuda_dec_u256_sub(csharp2cuda_dec_u256 a, csharp2cuda_dec_u256 b)
        {
            csharp2cuda_dec_u256 r = {};
            unsigned long long borrow = 0ull;
            for (int i = 0; i < 8; i++)
            {
                unsigned long long ai = (unsigned long long)a.w[i];
                unsigned long long bi = (unsigned long long)b.w[i] + borrow;
                if (ai >= bi) { r.w[i] = (unsigned int)(ai - bi); borrow = 0ull; }
                else { r.w[i] = (unsigned int)((1ull << 32) + ai - bi); borrow = 1ull; }
            }
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_f64_digits(double value, int sig_digits, csharp2cuda_error* error, int ovf_code)
        {
            unsigned long long bits = (unsigned long long)__double_as_longlong(value);
            bool neg = (bits & 0x8000000000000000ull) != 0ull;
            int raw_exp = (int)((bits >> 52) & 0x7ffull);
            unsigned long long frac = bits & 0x000fffffffffffffull;
            if (raw_exp == 2047)
            {
                csharp2cuda_throw(error, ovf_code);
                return {};
            }
            if (raw_exp == 0) return {};
            int unbiased = raw_exp - 1023;
            if (unbiased >= 96)
            {
                csharp2cuda_throw(error, ovf_code);
                return {};
            }
            if (unbiased < -95) return {};
            unsigned long long sig = 0x0010000000000000ull | frac;
            int e2 = unbiased - 52;
            unsigned long long lo_u = sig_digits == 7 ? 1000000ull : 100000000000000ull;
            unsigned long long hi_u = sig_digits == 7 ? 10000000ull : 1000000000000000ull;
            int dec_exp = unbiased >= 0 ? (unbiased * 30103) / 100000 : -(((-unbiased) * 30103 + 99999) / 100000);
            int scale = (sig_digits - 1) - dec_exp;
            csharp2cuda_dec_u256 num = csharp2cuda_dec_u256_from_u64(sig);
            csharp2cuda_dec_u256 den = csharp2cuda_dec_u256_from_u64(1ull);
            if (e2 >= 0) num = csharp2cuda_dec_u256_shl(num, e2);
            else den = csharp2cuda_dec_u256_shl(den, -e2);
            if (scale > 28)
            {
                scale = 28;
                csharp2cuda_dec_u256_scale10(&num, 28);
            }
            else if (scale > 0)
            {
                csharp2cuda_dec_u256_scale10(&num, scale);
            }
            else if (scale < 0)
            {
                csharp2cuda_dec_u256_scale10(&den, -scale);
            }
            while (scale < 28 && csharp2cuda_dec_u256_cmp(num, csharp2cuda_dec_u256_mul_u64(den, lo_u)) < 0)
            {
                csharp2cuda_dec_u256_mul10(&num);
                scale++;
            }
            while (csharp2cuda_dec_u256_cmp(num, csharp2cuda_dec_u256_mul_u64(den, hi_u)) >= 0)
            {
                csharp2cuda_dec_u256_mul10(&den);
                scale--;
            }
            int max_bit = sig_digits == 7 ? 24 : 50;
            csharp2cuda_dec_u256 cur_den = csharp2cuda_dec_u256_shl(den, max_bit - 1);
            unsigned long long mant = 0ull;
            for (int bit = max_bit - 1; bit >= 0; bit--)
            {
                if (csharp2cuda_dec_u256_cmp(num, cur_den) >= 0)
                {
                    num = csharp2cuda_dec_u256_sub(num, cur_den);
                    mant |= 1ull << bit;
                }
                csharp2cuda_dec_u256_shr1(&cur_den);
            }
            csharp2cuda_dec_u256 rem2 = csharp2cuda_dec_u256_shl(num, 1);
            int cmp = csharp2cuda_dec_u256_cmp(rem2, den);
            if (cmp > 0 || (cmp == 0 && (mant & 1ull) != 0ull))
            {
                mant++;
                if (mant == hi_u) { mant = lo_u; scale--; }
            }
            if (mant == 0ull) return {};
            while (scale > 0 && (mant % 10ull) == 0ull) { mant /= 10ull; scale--; }
            if (scale < 0)
            {
                csharp2cuda_dec_u192 m = csharp2cuda_dec_u192_from96((unsigned int)mant, (unsigned int)(mant >> 32), 0u);
                csharp2cuda_dec_u192_scale10(&m, -scale);
                if (!csharp2cuda_dec_u192_fits96(m))
                {
                    csharp2cuda_throw(error, ovf_code);
                    return {};
                }
                return csharp2cuda_dec_pack(m.w[0], m.w[1], m.w[2], 0, neg);
            }
            return csharp2cuda_dec_pack((unsigned int)mant, (unsigned int)(mant >> 32), 0u, scale, neg);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_f64(double value, csharp2cuda_error* error, int ovf_code)
        {
            return csharp2cuda_decimal_from_f64_digits(value, 15, error, ovf_code);
        }
        static __device__ __forceinline__ csharp2cuda_decimal csharp2cuda_decimal_from_f32(float value, csharp2cuda_error* error, int ovf_code)
        {
            return csharp2cuda_decimal_from_f64_digits((double)value, 7, error, ovf_code);
        }
        """;

    public const string HalfHelper = """
        // Standalone IEEE 754 binary16 (System.Half) helper with zero external header dependencies.
        struct csharp2cuda_half
        {
            unsigned short bits;
        };
        static __device__ __forceinline__ float csharp2cuda_half_to_f32(csharp2cuda_half h)
        {
            unsigned int bits = (unsigned int)h.bits;
            unsigned int sign = (bits & 0x8000u) << 16;
            unsigned int exp = (bits >> 10) & 0x1fu;
            unsigned int frac = bits & 0x03ffu;
            if (exp == 0u)
            {
                if (frac == 0u) return __int_as_float((int)sign);
                int e = 113;
                while ((frac & 0x0400u) == 0u) { frac <<= 1; e--; }
                frac &= 0x03ffu;
                return __int_as_float((int)(sign | ((unsigned int)e << 23) | (frac << 13)));
            }
            if (exp == 31u)
            {
                if (frac == 0u) return __int_as_float((int)(sign | 0x7f800000u));
                return __int_as_float((int)(sign | 0x7fc00000u | (frac << 13)));
            }
            return __int_as_float((int)(sign | ((exp + 112u) << 23) | (frac << 13)));
        }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_f32_to_half(float value)
        {
            unsigned int bits = (unsigned int)__float_as_int(value);
            unsigned short sign = (unsigned short)((bits >> 16) & 0x8000u);
            int exp = (int)((bits >> 23) & 0xffu);
            unsigned int frac = bits & 0x007fffffu;
            if (exp == 255)
            {
                if (frac == 0u) return { (unsigned short)(sign | 0x7c00u) };
                return { (unsigned short)(sign | 0x7e00u | (unsigned short)(frac >> 13)) };
            }
            int unbiased = exp - 127;
            if (unbiased > 15) return { (unsigned short)(sign | 0x7c00u) };
            if (unbiased < -25) return { sign };
            if (unbiased < -14)
            {
                unsigned int sig = 0x00800000u | frac;
                int shift = (-14 - unbiased) + 13;
                unsigned int q = sig >> shift;
                unsigned int rem = sig & ((1u << shift) - 1u);
                unsigned int half_bit = 1u << (shift - 1);
                if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q++;
                return { (unsigned short)(sign | (unsigned short)q) };
            }
            unsigned int h_exp = (unsigned int)(unbiased + 15);
            unsigned int q = frac >> 13;
            unsigned int rem = frac & 0x1fffu;
            if (rem > 0x1000u || (rem == 0x1000u && (q & 1u) != 0u))
            {
                q++;
                if (q == 0x0400u) { q = 0u; h_exp++; }
            }
            return { (unsigned short)(sign | (unsigned short)((h_exp << 10) | q)) };
        }
        static __device__ __forceinline__ double csharp2cuda_half_to_f64(csharp2cuda_half h)
        {
            return (double)csharp2cuda_half_to_f32(h);
        }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_f64_to_half(double value)
        {
            unsigned long long bits = (unsigned long long)__double_as_longlong(value);
            unsigned short sign = (unsigned short)((bits >> 48) & 0x8000ull);
            int exp = (int)((bits >> 52) & 0x7ffull);
            unsigned long long frac = bits & 0x000fffffffffffffull;
            if (exp == 2047)
            {
                if (frac == 0ull) return { (unsigned short)(sign | 0x7c00u) };
                return { (unsigned short)(sign | 0x7e00u | (unsigned short)(frac >> 42)) };
            }
            int unbiased = exp - 1023;
            if (unbiased > 15) return { (unsigned short)(sign | 0x7c00u) };
            if (unbiased < -25) return { sign };
            if (unbiased < -14)
            {
                unsigned long long sig = 0x0010000000000000ull | frac;
                int shift = (-14 - unbiased) + 42;
                unsigned int q = (unsigned int)(sig >> shift);
                unsigned long long rem = sig & ((1ull << shift) - 1ull);
                unsigned long long half_bit = 1ull << (shift - 1);
                if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u)) q++;
                return { (unsigned short)(sign | (unsigned short)q) };
            }
            unsigned int h_exp = (unsigned int)(unbiased + 15);
            unsigned int q = (unsigned int)(frac >> 42);
            unsigned long long rem = frac & 0x000003ffffffffffull;
            unsigned long long half_bit = 0x0000020000000000ull;
            if (rem > half_bit || (rem == half_bit && (q & 1u) != 0u))
            {
                q++;
                if (q == 0x0400u) { q = 0u; h_exp++; }
            }
            return { (unsigned short)(sign | (unsigned short)((h_exp << 10) | q)) };
        }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_add(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_f32_to_half(__fadd_rn(csharp2cuda_half_to_f32(a), csharp2cuda_half_to_f32(b))); }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_sub(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_f32_to_half(__fsub_rn(csharp2cuda_half_to_f32(a), csharp2cuda_half_to_f32(b))); }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_mul(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_f32_to_half(__fmul_rn(csharp2cuda_half_to_f32(a), csharp2cuda_half_to_f32(b))); }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_div(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_f32_to_half(__fdiv_rn(csharp2cuda_half_to_f32(a), csharp2cuda_half_to_f32(b))); }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_neg(csharp2cuda_half a) { return { (unsigned short)(a.bits ^ 0x8000u) }; }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_abs(csharp2cuda_half a) { return { (unsigned short)(a.bits & 0x7fffu) }; }
        static __device__ __forceinline__ csharp2cuda_half csharp2cuda_half_sqrt(csharp2cuda_half a) { return csharp2cuda_f32_to_half(__fsqrt_rn(csharp2cuda_half_to_f32(a))); }
        static __device__ __forceinline__ bool csharp2cuda_half_is_nan(csharp2cuda_half a) { return (a.bits & 0x7fffu) > 0x7c00u; }
        static __device__ __forceinline__ bool csharp2cuda_half_eq(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) == csharp2cuda_half_to_f32(b); }
        static __device__ __forceinline__ bool csharp2cuda_half_ne(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) != csharp2cuda_half_to_f32(b); }
        static __device__ __forceinline__ bool csharp2cuda_half_lt(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) < csharp2cuda_half_to_f32(b); }
        static __device__ __forceinline__ bool csharp2cuda_half_le(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) <= csharp2cuda_half_to_f32(b); }
        static __device__ __forceinline__ bool csharp2cuda_half_gt(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) > csharp2cuda_half_to_f32(b); }
        static __device__ __forceinline__ bool csharp2cuda_half_ge(csharp2cuda_half a, csharp2cuda_half b) { return csharp2cuda_half_to_f32(a) >= csharp2cuda_half_to_f32(b); }
        """;

    public const string Int128ExtendedHelper = """
        // Extends MarkedExactSumHelpers.Int128Helper (reuses existing csharp2cuda_i128 + base add/sub/lt/gt/from_i64/to_i64).
        struct csharp2cuda_u128 { unsigned long long hi; unsigned long long lo; };
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_from_u64(unsigned long long v) { return { 0ull, v }; }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_i128_to_u128(csharp2cuda_i128 v) { return { (unsigned long long)v.hi, v.lo }; }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_u128_to_i128(csharp2cuda_u128 v) { return { csharp2cuda_i64_from_bits(v.hi), v.lo }; }
        static __device__ __forceinline__ bool csharp2cuda_u128_eq(csharp2cuda_u128 a, csharp2cuda_u128 b) { return a.hi == b.hi && a.lo == b.lo; }
        static __device__ __forceinline__ bool csharp2cuda_u128_lt(csharp2cuda_u128 a, csharp2cuda_u128 b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
        static __device__ __forceinline__ bool csharp2cuda_u128_le(csharp2cuda_u128 a, csharp2cuda_u128 b) { return !csharp2cuda_u128_lt(b, a); }
        static __device__ __forceinline__ bool csharp2cuda_u128_gt(csharp2cuda_u128 a, csharp2cuda_u128 b) { return csharp2cuda_u128_lt(b, a); }
        static __device__ __forceinline__ bool csharp2cuda_u128_ge(csharp2cuda_u128 a, csharp2cuda_u128 b) { return !csharp2cuda_u128_lt(a, b); }
        static __device__ __forceinline__ int csharp2cuda_u128_compare(csharp2cuda_u128 a, csharp2cuda_u128 b) { return csharp2cuda_u128_lt(a, b) ? -1 : (csharp2cuda_u128_gt(a, b) ? 1 : 0); }
        static __device__ __forceinline__ bool csharp2cuda_i128_eq(csharp2cuda_i128 a, csharp2cuda_i128 b) { return a.hi == b.hi && a.lo == b.lo; }
        static __device__ __forceinline__ bool csharp2cuda_i128_le(csharp2cuda_i128 a, csharp2cuda_i128 b) { return !csharp2cuda_i128_gt(a, b); }
        static __device__ __forceinline__ bool csharp2cuda_i128_ge(csharp2cuda_i128 a, csharp2cuda_i128 b) { return !csharp2cuda_i128_lt(a, b); }
        static __device__ __forceinline__ int csharp2cuda_i128_compare(csharp2cuda_i128 a, csharp2cuda_i128 b) { return csharp2cuda_i128_lt(a, b) ? -1 : (csharp2cuda_i128_gt(a, b) ? 1 : 0); }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_add(csharp2cuda_u128 a, csharp2cuda_u128 b)
        {
            unsigned long long lo = a.lo + b.lo;
            unsigned long long carry = lo < a.lo ? 1ull : 0ull;
            return { a.hi + b.hi + carry, lo };
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_sub(csharp2cuda_u128 a, csharp2cuda_u128 b)
        {
            unsigned long long lo = a.lo - b.lo;
            unsigned long long borrow = a.lo < b.lo ? 1ull : 0ull;
            return { a.hi - b.hi - borrow, lo };
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_neg(csharp2cuda_i128 a)
        {
            unsigned long long lo = 0ull - a.lo;
            unsigned long long borrow = a.lo != 0ull ? 1ull : 0ull;
            return { csharp2cuda_i64_from_bits(0ull - (unsigned long long)a.hi - borrow), lo };
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u64_mul128(unsigned long long a, unsigned long long b)
        {
            unsigned long long a0 = a & 0xffffffffull;
            unsigned long long a1 = a >> 32;
            unsigned long long b0 = b & 0xffffffffull;
            unsigned long long b1 = b >> 32;
            unsigned long long p00 = a0 * b0;
            unsigned long long p01 = a0 * b1;
            unsigned long long p10 = a1 * b0;
            unsigned long long p11 = a1 * b1;
            unsigned long long mid = (p00 >> 32) + (p01 & 0xffffffffull) + (p10 & 0xffffffffull);
            unsigned long long hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32);
            unsigned long long lo = (p00 & 0xffffffffull) | (mid << 32);
            return { hi, lo };
        }
        static __device__ __forceinline__ void csharp2cuda_u128_mul_full(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_u128* hi_out, csharp2cuda_u128* lo_out)
        {
            csharp2cuda_u128 p00 = csharp2cuda_u64_mul128(a.lo, b.lo);
            csharp2cuda_u128 p01 = csharp2cuda_u64_mul128(a.lo, b.hi);
            csharp2cuda_u128 p10 = csharp2cuda_u64_mul128(a.hi, b.lo);
            csharp2cuda_u128 p11 = csharp2cuda_u64_mul128(a.hi, b.hi);
            unsigned long long c1 = 0ull;
            unsigned long long s1 = p00.hi + p01.lo;
            if (s1 < p00.hi) c1++;
            unsigned long long s2 = s1 + p10.lo;
            if (s2 < s1) c1++;
            *lo_out = { s2, p00.lo };
            unsigned long long c2 = 0ull;
            unsigned long long h1 = p11.lo + p01.hi;
            if (h1 < p11.lo) c2++;
            unsigned long long h2 = h1 + p10.hi;
            if (h2 < h1) c2++;
            unsigned long long h3 = h2 + c1;
            if (h3 < h2) c2++;
            *hi_out = { p11.hi + c2, h3 };
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_mul(csharp2cuda_u128 a, csharp2cuda_u128 b)
        {
            csharp2cuda_u128 p00 = csharp2cuda_u64_mul128(a.lo, b.lo);
            return { p00.hi + a.lo * b.hi + a.hi * b.lo, p00.lo };
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_mul(csharp2cuda_i128 a, csharp2cuda_i128 b)
        {
            return csharp2cuda_u128_to_i128(csharp2cuda_u128_mul(csharp2cuda_i128_to_u128(a), csharp2cuda_i128_to_u128(b)));
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_shl(csharp2cuda_u128 a, int shift)
        {
            unsigned int s = (unsigned int)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u) return { a.lo << (s - 64u), 0ull };
            return { (a.hi << s) | (a.lo >> (64u - s)), a.lo << s };
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_shr(csharp2cuda_u128 a, int shift)
        {
            unsigned int s = (unsigned int)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u) return { 0ull, a.hi >> (s - 64u) };
            return { a.hi >> s, (a.lo >> s) | (a.hi << (64u - s)) };
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_shl(csharp2cuda_i128 a, int shift)
        {
            return csharp2cuda_u128_to_i128(csharp2cuda_u128_shl(csharp2cuda_i128_to_u128(a), shift));
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_ushr(csharp2cuda_i128 a, int shift)
        {
            return csharp2cuda_u128_to_i128(csharp2cuda_u128_shr(csharp2cuda_i128_to_u128(a), shift));
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_shr(csharp2cuda_i128 a, int shift)
        {
            unsigned int s = (unsigned int)shift & 127u;
            if (s == 0u) return a;
            if (s >= 64u)
            {
                long long fill = a.hi < 0LL ? -1LL : 0LL;
                long long lo_signed = csharp2cuda_i64_shr(a.hi, (int)(s - 64u));
                return { fill, (unsigned long long)lo_signed };
            }
            unsigned long long uhi = (unsigned long long)a.hi;
            long long hi_shifted = csharp2cuda_i64_shr(a.hi, (int)s);
            return { hi_shifted, (a.lo >> s) | (uhi << (64u - s)) };
        }
        static __device__ __forceinline__ void csharp2cuda_u128_div_rem(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_u128* q_out, csharp2cuda_u128* r_out, csharp2cuda_error* error, int div0_code)
        {
            if (b.hi == 0ull && b.lo == 0ull)
            {
                csharp2cuda_throw(error, div0_code);
                *q_out = {};
                *r_out = {};
                return;
            }
            csharp2cuda_u128 q = {};
            csharp2cuda_u128 r = {};
            for (int bit = 127; bit >= 0; bit--)
            {
                r = csharp2cuda_u128_shl(r, 1);
                unsigned long long ab = bit >= 64 ? ((a.hi >> (bit - 64)) & 1ull) : ((a.lo >> bit) & 1ull);
                r.lo |= ab;
                if (csharp2cuda_u128_ge(r, b))
                {
                    r = csharp2cuda_u128_sub(r, b);
                    if (bit >= 64) q.hi |= 1ull << (bit - 64);
                    else q.lo |= 1ull << bit;
                }
            }
            *q_out = q;
            *r_out = r;
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_div(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_error* error, int div0_code)
        {
            csharp2cuda_u128 q = {}; csharp2cuda_u128 r = {};
            csharp2cuda_u128_div_rem(a, b, &q, &r, error, div0_code);
            return q;
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_rem(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_error* error, int div0_code)
        {
            csharp2cuda_u128 q = {}; csharp2cuda_u128 r = {};
            csharp2cuda_u128_div_rem(a, b, &q, &r, error, div0_code);
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_div(csharp2cuda_i128 a, csharp2cuda_i128 b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b.hi == 0LL && b.lo == 0ull) { csharp2cuda_throw(error, div0_code); return {}; }
            if (a.hi == (-9223372036854775807LL - 1LL) && a.lo == 0ull && b.hi == -1LL && b.lo == 0xffffffffffffffffull)
            {
                csharp2cuda_throw(error, ovf_code);
                return {};
            }
            bool na = a.hi < 0LL;
            bool nb = b.hi < 0LL;
            csharp2cuda_u128 ua = csharp2cuda_i128_to_u128(na ? csharp2cuda_i128_neg(a) : a);
            csharp2cuda_u128 ub = csharp2cuda_i128_to_u128(nb ? csharp2cuda_i128_neg(b) : b);
            csharp2cuda_u128 q = {}; csharp2cuda_u128 r = {};
            csharp2cuda_u128_div_rem(ua, ub, &q, &r, error, div0_code);
            csharp2cuda_i128 sq = csharp2cuda_u128_to_i128(q);
            return (na != nb) ? csharp2cuda_i128_neg(sq) : sq;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_rem(csharp2cuda_i128 a, csharp2cuda_i128 b, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b.hi == 0LL && b.lo == 0ull) { csharp2cuda_throw(error, div0_code); return {}; }
            if (a.hi == (-9223372036854775807LL - 1LL) && a.lo == 0ull && b.hi == -1LL && b.lo == 0xffffffffffffffffull)
            {
                csharp2cuda_throw(error, ovf_code);
                return {};
            }
            bool na = a.hi < 0LL;
            bool nb = b.hi < 0LL;
            csharp2cuda_u128 ua = csharp2cuda_i128_to_u128(na ? csharp2cuda_i128_neg(a) : a);
            csharp2cuda_u128 ub = csharp2cuda_i128_to_u128(nb ? csharp2cuda_i128_neg(b) : b);
            csharp2cuda_u128 q = {}; csharp2cuda_u128 r = {};
            csharp2cuda_u128_div_rem(ua, ub, &q, &r, error, div0_code);
            csharp2cuda_i128 sr = csharp2cuda_u128_to_i128(r);
            return na ? csharp2cuda_i128_neg(sr) : sr;
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_add_checked(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_u128 r = csharp2cuda_u128_add(a, b);
            if (csharp2cuda_u128_lt(r, a)) { csharp2cuda_throw(error, ovf_code); return {}; }
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_sub_checked(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_error* error, int ovf_code)
        {
            if (csharp2cuda_u128_lt(a, b)) { csharp2cuda_throw(error, ovf_code); return {}; }
            return csharp2cuda_u128_sub(a, b);
        }
        static __device__ __forceinline__ csharp2cuda_u128 csharp2cuda_u128_mul_checked(csharp2cuda_u128 a, csharp2cuda_u128 b, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_u128 hi = {}; csharp2cuda_u128 lo = {};
            csharp2cuda_u128_mul_full(a, b, &hi, &lo);
            if (hi.hi != 0ull || hi.lo != 0ull) { csharp2cuda_throw(error, ovf_code); return {}; }
            return lo;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_add_checked(csharp2cuda_i128 a, csharp2cuda_i128 b, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_i128 r = csharp2cuda_i128_add(a, b);
            if ((a.hi < 0LL) == (b.hi < 0LL) && (r.hi < 0LL) != (a.hi < 0LL)) { csharp2cuda_throw(error, ovf_code); return {}; }
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_sub_checked(csharp2cuda_i128 a, csharp2cuda_i128 b, csharp2cuda_error* error, int ovf_code)
        {
            csharp2cuda_i128 r = csharp2cuda_i128_sub(a, b);
            if ((a.hi < 0LL) != (b.hi < 0LL) && (r.hi < 0LL) != (a.hi < 0LL)) { csharp2cuda_throw(error, ovf_code); return {}; }
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_neg_checked(csharp2cuda_i128 a, csharp2cuda_error* error, int ovf_code)
        {
            if (a.hi == (-9223372036854775807LL - 1LL) && a.lo == 0ull) { csharp2cuda_throw(error, ovf_code); return {}; }
            return csharp2cuda_i128_neg(a);
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_mul_checked(csharp2cuda_i128 a, csharp2cuda_i128 b, csharp2cuda_error* error, int ovf_code)
        {
            if ((a.hi == 0LL && a.lo == 0ull) || (b.hi == 0LL && b.lo == 0ull)) return {};
            bool neg = (a.hi < 0LL) != (b.hi < 0LL);
            csharp2cuda_u128 ua = csharp2cuda_i128_to_u128(a.hi < 0LL ? csharp2cuda_i128_neg(a) : a);
            csharp2cuda_u128 ub = csharp2cuda_i128_to_u128(b.hi < 0LL ? csharp2cuda_i128_neg(b) : b);
            csharp2cuda_u128 hi = {}; csharp2cuda_u128 lo = {};
            csharp2cuda_u128_mul_full(ua, ub, &hi, &lo);
            if (hi.hi != 0ull || hi.lo != 0ull) { csharp2cuda_throw(error, ovf_code); return {}; }
            if (!neg)
            {
                if (lo.hi >= 0x8000000000000000ull) { csharp2cuda_throw(error, ovf_code); return {}; }
                return { (long long)lo.hi, lo.lo };
            }
            if (lo.hi > 0x8000000000000000ull || (lo.hi == 0x8000000000000000ull && lo.lo != 0ull))
            {
                csharp2cuda_throw(error, ovf_code);
                return {};
            }
            return csharp2cuda_i128_neg(csharp2cuda_u128_to_i128(lo));
        }
        """;

    public const string ComplexHelper = """
        // Licensed to the .NET Foundation under one or more agreements.
        // The .NET Foundation licenses this file to you under the MIT license.
        // Adapted from dotnet/runtime System.Numerics.Complex (Smith's division and overflow-safe Hypot).
        struct csharp2cuda_complex
        {
            double real;
            double imag;
        };
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_create(double real, double imag) { return { real, imag }; }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_add(csharp2cuda_complex a, csharp2cuda_complex b) { return { __dadd_rn(a.real, b.real), __dadd_rn(a.imag, b.imag) }; }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_sub(csharp2cuda_complex a, csharp2cuda_complex b) { return { __dsub_rn(a.real, b.real), __dsub_rn(a.imag, b.imag) }; }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_neg(csharp2cuda_complex a) { return { -a.real, -a.imag }; }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_conjugate(csharp2cuda_complex a) { return { a.real, -a.imag }; }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_mul(csharp2cuda_complex a, csharp2cuda_complex b)
        {
            double r = __dsub_rn(__dmul_rn(a.real, b.real), __dmul_rn(a.imag, b.imag));
            double i = __dadd_rn(__dmul_rn(a.imag, b.real), __dmul_rn(a.real, b.imag));
            return { r, i };
        }
        static __device__ __forceinline__ csharp2cuda_complex csharp2cuda_complex_div(csharp2cuda_complex left, csharp2cuda_complex right)
        {
            double a = left.real;
            double b = left.imag;
            double c = right.real;
            double d = right.imag;
            if (fabs(d) < fabs(c))
            {
                double doc = __ddiv_rn(d, c);
                double denom = __dadd_rn(c, __dmul_rn(d, doc));
                return { __ddiv_rn(__dadd_rn(a, __dmul_rn(b, doc)), denom), __ddiv_rn(__dsub_rn(b, __dmul_rn(a, doc)), denom) };
            }
            double cod = __ddiv_rn(c, d);
            double denom = __dadd_rn(d, __dmul_rn(c, cod));
            return { __ddiv_rn(__dadd_rn(b, __dmul_rn(a, cod)), denom), __ddiv_rn(__dadd_rn(-a, __dmul_rn(b, cod)), denom) };
        }
        static __device__ __forceinline__ double csharp2cuda_complex_magnitude(csharp2cuda_complex v)
        {
            double a = fabs(v.real);
            double b = fabs(v.imag);
            if (isinf(a) || isinf(b)) return __longlong_as_double(0x7ff0000000000000ULL);
            if (isnan(a) || isnan(b)) return __dadd_rn(a, b);
            double small_v = a < b ? a : b;
            double large_v = a < b ? b : a;
            if (small_v == 0.0) return large_v;
            double ratio = __ddiv_rn(small_v, large_v);
            return __dmul_rn(large_v, __dsqrt_rn(__dadd_rn(1.0, __dmul_rn(ratio, ratio))));
        }
        static __device__ __forceinline__ bool csharp2cuda_complex_eq(csharp2cuda_complex a, csharp2cuda_complex b) { return a.real == b.real && a.imag == b.imag; }
        static __device__ __forceinline__ bool csharp2cuda_complex_ne(csharp2cuda_complex a, csharp2cuda_complex b) { return a.real != b.real || a.imag != b.imag; }
        static __device__ __forceinline__ bool csharp2cuda_complex_equals(csharp2cuda_complex a, csharp2cuda_complex b) { return csharp2cuda_f64_equals(a.real, b.real) && csharp2cuda_f64_equals(a.imag, b.imag); }
        """;

    public const string BigIntegerHelper = """
        // Arena-backed arbitrary-precision signed integer matching System.Numerics.BigInteger semantics.
        struct csharp2cuda_bigint
        {
            unsigned int* limbs;
            int length;
            int sign;
        };
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_normalize(unsigned int* limbs, int length, int sign)
        {
            while (length > 0 && limbs[length - 1] == 0u) length--;
            if (length == 0) return { nullptr, 0, 0 };
            return { limbs, length, sign < 0 ? -1 : 1 };
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_from_u64(unsigned long long v, int sign, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (v == 0ull) return { nullptr, 0, 0 };
            int len = (v >> 32) != 0ull ? 2 : 1;
            unsigned int* limbs = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, len, error, oom_code);
            if (limbs == nullptr) return { nullptr, 0, 0 };
            limbs[0] = (unsigned int)v;
            if (len == 2) limbs[1] = (unsigned int)(v >> 32);
            return { limbs, len, sign < 0 ? -1 : 1 };
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_from_i64(long long v, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (v == 0LL) return { nullptr, 0, 0 };
            if (v < 0LL) return csharp2cuda_bigint_from_u64(0ull - (unsigned long long)v, -1, memory, memory_length, memory_used, error, oom_code);
            return csharp2cuda_bigint_from_u64((unsigned long long)v, 1, memory, memory_length, memory_used, error, oom_code);
        }
        static __device__ __forceinline__ int csharp2cuda_bigint_sign(csharp2cuda_bigint a) { return a.sign; }
        static __device__ __forceinline__ bool csharp2cuda_bigint_is_zero(csharp2cuda_bigint a) { return a.sign == 0; }
        static __device__ __forceinline__ bool csharp2cuda_bigint_is_one(csharp2cuda_bigint a) { return a.sign == 1 && a.length == 1 && a.limbs[0] == 1u; }
        static __device__ __forceinline__ bool csharp2cuda_bigint_is_even(csharp2cuda_bigint a) { return a.sign == 0 || (a.limbs[0] & 1u) == 0u; }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_abs(csharp2cuda_bigint a) { return { a.limbs, a.length, a.sign < 0 ? 1 : a.sign }; }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_neg(csharp2cuda_bigint a) { return { a.limbs, a.length, -a.sign }; }
        static __device__ __forceinline__ int csharp2cuda_bigint_cmp_mag(csharp2cuda_bigint a, csharp2cuda_bigint b)
        {
            if (a.length != b.length) return a.length < b.length ? -1 : 1;
            for (int i = a.length - 1; i >= 0; i--)
            {
                if (a.limbs[i] != b.limbs[i]) return a.limbs[i] < b.limbs[i] ? -1 : 1;
            }
            return 0;
        }
        static __device__ __forceinline__ int csharp2cuda_bigint_compare(csharp2cuda_bigint a, csharp2cuda_bigint b)
        {
            if (a.sign != b.sign) return a.sign < b.sign ? -1 : 1;
            if (a.sign == 0) return 0;
            int cmp = csharp2cuda_bigint_cmp_mag(a, b);
            return a.sign < 0 ? -cmp : cmp;
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_add_mag(csharp2cuda_bigint a, csharp2cuda_bigint b, int sign, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int n = (a.length > b.length ? a.length : b.length) + 1;
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, n, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            unsigned long long carry = 0ull;
            for (int i = 0; i < n; i++)
            {
                unsigned long long av = i < a.length ? (unsigned long long)a.limbs[i] : 0ull;
                unsigned long long bv = i < b.length ? (unsigned long long)b.limbs[i] : 0ull;
                unsigned long long cur = av + bv + carry;
                out[i] = (unsigned int)cur;
                carry = cur >> 32;
            }
            return csharp2cuda_bigint_normalize(out, n, sign);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_sub_mag(csharp2cuda_bigint big, csharp2cuda_bigint small_v, int sign, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, big.length, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            unsigned long long borrow = 0ull;
            for (int i = 0; i < big.length; i++)
            {
                unsigned long long av = (unsigned long long)big.limbs[i];
                unsigned long long bv = (i < small_v.length ? (unsigned long long)small_v.limbs[i] : 0ull) + borrow;
                if (av >= bv) { out[i] = (unsigned int)(av - bv); borrow = 0ull; }
                else { out[i] = (unsigned int)((1ull << 32) + av - bv); borrow = 1ull; }
            }
            return csharp2cuda_bigint_normalize(out, big.length, sign);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_add(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (a.sign == 0) return b;
            if (b.sign == 0) return a;
            if (a.sign == b.sign) return csharp2cuda_bigint_add_mag(a, b, a.sign, memory, memory_length, memory_used, error, oom_code);
            int cmp = csharp2cuda_bigint_cmp_mag(a, b);
            if (cmp == 0) return { nullptr, 0, 0 };
            if (cmp > 0) return csharp2cuda_bigint_sub_mag(a, b, a.sign, memory, memory_length, memory_used, error, oom_code);
            return csharp2cuda_bigint_sub_mag(b, a, b.sign, memory, memory_length, memory_used, error, oom_code);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_sub(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            return csharp2cuda_bigint_add(a, csharp2cuda_bigint_neg(b), memory, memory_length, memory_used, error, oom_code);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_mul(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (a.sign == 0 || b.sign == 0) return { nullptr, 0, 0 };
            int n = a.length + b.length;
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, n, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            for (int i = 0; i < a.length; i++)
            {
                unsigned long long carry = 0ull;
                for (int j = 0; j < b.length; j++)
                {
                    unsigned long long cur = (unsigned long long)out[i + j] + (unsigned long long)a.limbs[i] * (unsigned long long)b.limbs[j] + carry;
                    out[i + j] = (unsigned int)cur;
                    carry = cur >> 32;
                }
                int k = i + b.length;
                while (carry != 0ull && k < n)
                {
                    unsigned long long cur = (unsigned long long)out[k] + carry;
                    out[k] = (unsigned int)cur;
                    carry = cur >> 32;
                    k++;
                }
            }
            return csharp2cuda_bigint_normalize(out, n, a.sign * b.sign);
        }
        static __device__ __forceinline__ void csharp2cuda_bigint_div_rem(csharp2cuda_bigint a, csharp2cuda_bigint b, csharp2cuda_bigint* q_out, csharp2cuda_bigint* r_out, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int div0_code, int oom_code)
        {
            if (b.sign == 0)
            {
                csharp2cuda_throw(error, div0_code);
                *q_out = {}; *r_out = {};
                return;
            }
            if (a.sign == 0) { *q_out = {}; *r_out = {}; return; }
            if (csharp2cuda_bigint_cmp_mag(a, b) < 0) { *q_out = {}; *r_out = a; return; }
            unsigned int* q_limbs = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, a.length, error, oom_code);
            unsigned int* r_limbs = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, b.length + 1, error, oom_code);
            if (q_limbs == nullptr || r_limbs == nullptr) { *q_out = {}; *r_out = {}; return; }
            int r_len = 0;
            for (int bit = a.length * 32 - 1; bit >= 0; bit--)
            {
                unsigned int carry = (a.limbs[bit >> 5] >> (bit & 31)) & 1u;
                for (int i = 0; i < r_len; i++)
                {
                    unsigned int next_carry = r_limbs[i] >> 31;
                    r_limbs[i] = (r_limbs[i] << 1) | carry;
                    carry = next_carry;
                }
                if (carry != 0u) r_limbs[r_len++] = carry;
                csharp2cuda_bigint r_view = { r_limbs, r_len, r_len > 0 ? 1 : 0 };
                if (csharp2cuda_bigint_cmp_mag(r_view, b) >= 0)
                {
                    unsigned long long borrow = 0ull;
                    for (int i = 0; i < r_len; i++)
                    {
                        unsigned long long rv = (unsigned long long)r_limbs[i];
                        unsigned long long bv = (i < b.length ? (unsigned long long)b.limbs[i] : 0ull) + borrow;
                        if (rv >= bv) { r_limbs[i] = (unsigned int)(rv - bv); borrow = 0ull; }
                        else { r_limbs[i] = (unsigned int)((1ull << 32) + rv - bv); borrow = 1ull; }
                    }
                    while (r_len > 0 && r_limbs[r_len - 1] == 0u) r_len--;
                    q_limbs[bit >> 5] |= 1u << (bit & 31);
                }
            }
            *q_out = csharp2cuda_bigint_normalize(q_limbs, a.length, a.sign * b.sign);
            *r_out = csharp2cuda_bigint_normalize(r_limbs, r_len, a.sign);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_div(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int div0_code, int oom_code)
        {
            csharp2cuda_bigint q = {}; csharp2cuda_bigint r = {};
            csharp2cuda_bigint_div_rem(a, b, &q, &r, memory, memory_length, memory_used, error, div0_code, oom_code);
            return q;
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_rem(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int div0_code, int oom_code)
        {
            csharp2cuda_bigint q = {}; csharp2cuda_bigint r = {};
            csharp2cuda_bigint_div_rem(a, b, &q, &r, memory, memory_length, memory_used, error, div0_code, oom_code);
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_shl_pos(csharp2cuda_bigint a, unsigned int shift, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            unsigned int word_shift = shift >> 5;
            unsigned int bit_shift = shift & 31u;
            unsigned long long out_len_u = (unsigned long long)a.length + (unsigned long long)word_shift + (bit_shift != 0u ? 1ull : 0ull);
            if (out_len_u > 2147483647ull)
            {
                csharp2cuda_throw(error, oom_code);
                return { nullptr, 0, 0 };
            }
            int out_len = (int)out_len_u;
            int ws = (int)word_shift;
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, out_len, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            if (bit_shift == 0u)
            {
                for (int i = 0; i < a.length; i++) out[i + ws] = a.limbs[i];
            }
            else
            {
                unsigned int carry = 0u;
                for (int i = 0; i < a.length; i++)
                {
                    out[i + ws] = (a.limbs[i] << bit_shift) | carry;
                    carry = a.limbs[i] >> (32u - bit_shift);
                }
                out[a.length + ws] = carry;
            }
            return csharp2cuda_bigint_normalize(out, out_len, a.sign);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_shr_pos(csharp2cuda_bigint a, unsigned int shift, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            unsigned int word_shift = shift >> 5;
            unsigned int bit_shift = shift & 31u;
            if (word_shift >= (unsigned int)a.length)
            {
                if (a.sign < 0) return csharp2cuda_bigint_from_i64(-1LL, memory, memory_length, memory_used, error, oom_code);
                return { nullptr, 0, 0 };
            }
            int ws = (int)word_shift;
            bool shifted_out_nonzero = false;
            for (int i = 0; i < ws; i++)
            {
                if (a.limbs[i] != 0u) shifted_out_nonzero = true;
            }
            if (bit_shift != 0u && (a.limbs[ws] & ((1u << bit_shift) - 1u)) != 0u)
                shifted_out_nonzero = true;
            int out_len = a.length - ws + 1;
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, out_len, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            int main_len = a.length - ws;
            if (bit_shift == 0u)
            {
                for (int i = 0; i < main_len; i++) out[i] = a.limbs[i + ws];
            }
            else
            {
                for (int i = 0; i < main_len; i++)
                {
                    unsigned int lo_part = a.limbs[i + ws] >> bit_shift;
                    unsigned int hi_part = (i + ws + 1 < a.length) ? (a.limbs[i + ws + 1] << (32u - bit_shift)) : 0u;
                    out[i] = lo_part | hi_part;
                }
            }
            if (a.sign < 0 && shifted_out_nonzero)
            {
                unsigned long long carry = 1ull;
                for (int i = 0; i < out_len && carry != 0ull; i++)
                {
                    unsigned long long cur = (unsigned long long)out[i] + carry;
                    out[i] = (unsigned int)cur;
                    carry = cur >> 32;
                }
            }
            return csharp2cuda_bigint_normalize(out, out_len, a.sign);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_shl(csharp2cuda_bigint a, int shift, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (a.sign == 0 || shift == 0) return a;
            if (shift < 0)
            {
                unsigned int mag = 0u - (unsigned int)shift;
                return csharp2cuda_bigint_shr_pos(a, mag, memory, memory_length, memory_used, error, oom_code);
            }
            return csharp2cuda_bigint_shl_pos(a, (unsigned int)shift, memory, memory_length, memory_used, error, oom_code);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_shr(csharp2cuda_bigint a, int shift, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (a.sign == 0 || shift == 0) return a;
            if (shift < 0)
            {
                unsigned int mag = 0u - (unsigned int)shift;
                return csharp2cuda_bigint_shl_pos(a, mag, memory, memory_length, memory_used, error, oom_code);
            }
            return csharp2cuda_bigint_shr_pos(a, (unsigned int)shift, memory, memory_length, memory_used, error, oom_code);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_bitwise(csharp2cuda_bigint a, csharp2cuda_bigint b, int op_kind, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            int n = a.length > b.length ? a.length : b.length;
            unsigned int ext_a = a.sign < 0 ? 0xffffffffu : 0u;
            unsigned int ext_b = b.sign < 0 ? 0xffffffffu : 0u;
            unsigned int ext_r = op_kind == 0 ? (ext_a & ext_b) : (op_kind == 1 ? (ext_a | ext_b) : (ext_a ^ ext_b));
            bool res_neg = ext_r != 0u;
            int out_len = n + (res_neg ? 1 : 0);
            if (out_len == 0) return { nullptr, 0, 0 };
            unsigned int* out = csharp2cuda_new<unsigned int>(memory, memory_length, memory_used, out_len, error, oom_code);
            if (out == nullptr) return { nullptr, 0, 0 };
            unsigned long long ca = a.sign < 0 ? 1ull : 0ull;
            unsigned long long cb = b.sign < 0 ? 1ull : 0ull;
            unsigned long long cr = res_neg ? 1ull : 0ull;
            for (int i = 0; i < n; i++)
            {
                unsigned int la = i < a.length ? a.limbs[i] : 0u;
                unsigned int lb = i < b.length ? b.limbs[i] : 0u;
                if (a.sign < 0) { unsigned long long t = (unsigned long long)(~la) + ca; la = (unsigned int)t; ca = t >> 32; }
                if (b.sign < 0) { unsigned long long t = (unsigned long long)(~lb) + cb; lb = (unsigned int)t; cb = t >> 32; }
                unsigned int lr = op_kind == 0 ? (la & lb) : (op_kind == 1 ? (la | lb) : (la ^ lb));
                if (res_neg) { unsigned long long t = (unsigned long long)(~lr) + cr; lr = (unsigned int)t; cr = t >> 32; }
                out[i] = lr;
            }
            if (res_neg) out[n] = (unsigned int)cr;
            return csharp2cuda_bigint_normalize(out, out_len, res_neg ? -1 : 1);
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_and(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code) { return csharp2cuda_bigint_bitwise(a, b, 0, memory, memory_length, memory_used, error, oom_code); }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_or(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code) { return csharp2cuda_bigint_bitwise(a, b, 1, memory, memory_length, memory_used, error, oom_code); }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_xor(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code) { return csharp2cuda_bigint_bitwise(a, b, 2, memory, memory_length, memory_used, error, oom_code); }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_not(csharp2cuda_bigint a, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            csharp2cuda_bigint one = csharp2cuda_bigint_from_i64(1LL, memory, memory_length, memory_used, error, oom_code);
            return csharp2cuda_bigint_neg(csharp2cuda_bigint_add(a, one, memory, memory_length, memory_used, error, oom_code));
        }
        static __device__ __forceinline__ csharp2cuda_bigint csharp2cuda_bigint_gcd(csharp2cuda_bigint a, csharp2cuda_bigint b, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int div0_code, int oom_code)
        {
            csharp2cuda_bigint x = csharp2cuda_bigint_abs(a);
            csharp2cuda_bigint y = csharp2cuda_bigint_abs(b);
            while (y.sign != 0)
            {
                csharp2cuda_bigint r = csharp2cuda_bigint_rem(x, y, memory, memory_length, memory_used, error, div0_code, oom_code);
                if (error != nullptr && error->code != 0) return { nullptr, 0, 0 };
                x = y;
                y = r;
            }
            return x;
        }
        """;

    public const string VectorHelper = """
        // Exact scalarized SIMD vector structs (Vector.IsHardwareAccelerated == false).
        template <typename T> struct csharp2cuda_vec64 { using element_type = T; static constexpr int count = 8 / (int)sizeof(T); T v[8 / sizeof(T)]; };
        template <typename T> struct csharp2cuda_vec128 { using element_type = T; static constexpr int count = 16 / (int)sizeof(T); T v[16 / sizeof(T)]; };
        template <typename T> struct csharp2cuda_vec256 { using element_type = T; static constexpr int count = 32 / (int)sizeof(T); T v[32 / sizeof(T)]; };
        template <typename T> using csharp2cuda_vec = csharp2cuda_vec128<T>;
        template <typename T> struct csharp2cuda_vec_ops
        {
            static __device__ __forceinline__ T add(T a, T b) { return (T)(a + b); }
            static __device__ __forceinline__ T sub(T a, T b) { return (T)(a - b); }
            static __device__ __forceinline__ T mul(T a, T b) { return (T)(a * b); }
            static __device__ __forceinline__ T div(T a, T b) { return (T)(a / b); }
            static __device__ __forceinline__ T vmin(T a, T b) { return a < b ? a : b; }
            static __device__ __forceinline__ T vmax(T a, T b) { return a > b ? a : b; }
            static __device__ __forceinline__ T vabs(T a) { return a < (T)0 ? (T)(-a) : a; }
            static __device__ __forceinline__ T vsqrt(T a) { return (T)__dsqrt_rn((double)a); }
        };
        template <> struct csharp2cuda_vec_ops<double>
        {
            static __device__ __forceinline__ double add(double a, double b) { return __dadd_rn(a, b); }
            static __device__ __forceinline__ double sub(double a, double b) { return __dsub_rn(a, b); }
            static __device__ __forceinline__ double mul(double a, double b) { return __dmul_rn(a, b); }
            static __device__ __forceinline__ double div(double a, double b) { return __ddiv_rn(a, b); }
            static __device__ __forceinline__ double vmin(double a, double b) { return csharp2cuda_f64_min(a, b); }
            static __device__ __forceinline__ double vmax(double a, double b) { return csharp2cuda_f64_max(a, b); }
            static __device__ __forceinline__ double vabs(double a) { return fabs(a); }
            static __device__ __forceinline__ double vsqrt(double a) { return __dsqrt_rn(a); }
        };
        template <> struct csharp2cuda_vec_ops<float>
        {
            static __device__ __forceinline__ float add(float a, float b) { return __fadd_rn(a, b); }
            static __device__ __forceinline__ float sub(float a, float b) { return __fsub_rn(a, b); }
            static __device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }
            static __device__ __forceinline__ float div(float a, float b) { return __fdiv_rn(a, b); }
            static __device__ __forceinline__ float vmin(float a, float b) { return csharp2cuda_f32_min(a, b); }
            static __device__ __forceinline__ float vmax(float a, float b) { return csharp2cuda_f32_max(a, b); }
            static __device__ __forceinline__ float vabs(float a) { return fabsf(a); }
            static __device__ __forceinline__ float vsqrt(float a) { return __fsqrt_rn(a); }
        };
        template <> struct csharp2cuda_vec_ops<int>
        {
            static __device__ __forceinline__ int add(int a, int b) { return csharp2cuda_i32_add(a, b); }
            static __device__ __forceinline__ int sub(int a, int b) { return csharp2cuda_i32_sub(a, b); }
            static __device__ __forceinline__ int mul(int a, int b) { return csharp2cuda_i32_mul(a, b); }
            static __device__ __forceinline__ int div(int a, int b) { return a / b; }
            static __device__ __forceinline__ int vmin(int a, int b) { return a < b ? a : b; }
            static __device__ __forceinline__ int vmax(int a, int b) { return a > b ? a : b; }
            static __device__ __forceinline__ int vabs(int a) { return a < 0 ? csharp2cuda_i32_neg(a) : a; }
            static __device__ __forceinline__ int vsqrt(int a) { return (int)__dsqrt_rn((double)a); }
        };
        template <> struct csharp2cuda_vec_ops<long long>
        {
            static __device__ __forceinline__ long long add(long long a, long long b) { return csharp2cuda_i64_add(a, b); }
            static __device__ __forceinline__ long long sub(long long a, long long b) { return csharp2cuda_i64_sub(a, b); }
            static __device__ __forceinline__ long long mul(long long a, long long b) { return csharp2cuda_i64_mul(a, b); }
            static __device__ __forceinline__ long long div(long long a, long long b) { return a / b; }
            static __device__ __forceinline__ long long vmin(long long a, long long b) { return a < b ? a : b; }
            static __device__ __forceinline__ long long vmax(long long a, long long b) { return a > b ? a : b; }
            static __device__ __forceinline__ long long vabs(long long a) { return a < 0LL ? csharp2cuda_i64_neg(a) : a; }
            static __device__ __forceinline__ long long vsqrt(long long a) { return (long long)__dsqrt_rn((double)a); }
        };
        template <typename Vec, typename T> static __device__ __forceinline__ Vec csharp2cuda_vec_create(T scalar) { Vec r = {}; for (int i = 0; i < Vec::count; i++) r.v[i] = scalar; return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_add(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::add(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_sub(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::sub(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_mul(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::mul(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_div(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::div(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_min(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::vmin(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_max(Vec a, Vec b) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::vmax(a.v[i], b.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_abs(Vec a) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::vabs(a.v[i]); return r; }
        template <typename Vec> static __device__ __forceinline__ Vec csharp2cuda_vec_sqrt(Vec a) { Vec r = {}; using T = typename Vec::element_type; for (int i = 0; i < Vec::count; i++) r.v[i] = csharp2cuda_vec_ops<T>::vsqrt(a.v[i]); return r; }
        template <typename Vec, typename T> static __device__ __forceinline__ T csharp2cuda_vec_sum(Vec a) { T acc = (T)0; for (int i = 0; i < Vec::count; i++) acc = csharp2cuda_vec_ops<T>::add(acc, a.v[i]); return acc; }
        template <typename Vec, typename T> static __device__ __forceinline__ T csharp2cuda_vec_dot(Vec a, Vec b) { return csharp2cuda_vec_sum<Vec, T>(csharp2cuda_vec_mul(a, b)); }
        template <typename Vec, typename T> static __device__ __forceinline__ T csharp2cuda_vec_get_element(Vec a, int index, csharp2cuda_error* error, int arg_err_code)
        {
            if (index < 0 || index >= Vec::count) { csharp2cuda_throw(error, arg_err_code); return (T)0; }
            return a.v[index];
        }
        template <typename Vec, typename T> static __device__ __forceinline__ Vec csharp2cuda_vec_with_element(Vec a, int index, T value, csharp2cuda_error* error, int arg_err_code)
        {
            if (index < 0 || index >= Vec::count) { csharp2cuda_throw(error, arg_err_code); return a; }
            a.v[index] = value;
            return a;
        }
        """;

    public static NumericTypeKind ClassifyType(ITypeSymbol? type)
    {
        if (type is null)
            return NumericTypeKind.None;
        if (type.SpecialType == SpecialType.System_Decimal)
            return NumericTypeKind.Decimal;
        if (type.SpecialType != SpecialType.None || type is not INamedTypeSymbol { ContainingType: null } named)
            return NumericTypeKind.None;

        var ns = named.ContainingNamespace;
        if (ns is null || ns.IsGlobalNamespace)
            return NumericTypeKind.None;

        return named.Arity switch
        {
            0 => ClassifyNonGenericNumericType(named.Name, ns),
            1 => ClassifyGenericVectorType(named.Name, ns),
            _ => NumericTypeKind.None
        };
    }

    public static bool IsVectorStaticHelperType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, ContainingType: null, Arity: 0 } named &&
        ((string.Equals(named.Name, "Vector", StringComparison.Ordinal) &&
          MarkedContext.IsNamespaceSystemNumerics(named.ContainingNamespace)) ||
         (named.Name is "Vector64" or "Vector128" or "Vector256" &&
          MarkedContext.IsNamespaceSystemRuntimeIntrinsics(named.ContainingNamespace)));

    private static NumericTypeKind ClassifyNonGenericNumericType(string name, INamespaceSymbol ns)
    {
        if (MarkedContext.IsNamespaceSystem(ns))
        {
            return name switch
            {
                "Decimal" => NumericTypeKind.Decimal,
                "Half" => NumericTypeKind.Half,
                "Int128" => NumericTypeKind.Int128,
                "UInt128" => NumericTypeKind.UInt128,
                _ => NumericTypeKind.None
            };
        }
        if (MarkedContext.IsNamespaceSystemNumerics(ns))
        {
            return name switch
            {
                "Complex" => NumericTypeKind.Complex,
                "BigInteger" => NumericTypeKind.BigInteger,
                _ => NumericTypeKind.None
            };
        }
        return NumericTypeKind.None;
    }

    private static NumericTypeKind ClassifyGenericVectorType(string name, INamespaceSymbol ns)
    {
        if (MarkedContext.IsNamespaceSystemRuntimeIntrinsics(ns))
        {
            return name switch
            {
                "Vector64" => NumericTypeKind.Vector64,
                "Vector128" => NumericTypeKind.Vector128,
                "Vector256" => NumericTypeKind.Vector256,
                _ => NumericTypeKind.None
            };
        }
        if (MarkedContext.IsNamespaceSystemNumerics(ns) && string.Equals(name, "Vector", StringComparison.Ordinal))
            return NumericTypeKind.Vector;
        return NumericTypeKind.None;
    }

    public static bool IsSupportedNumericType(ITypeSymbol? type) =>
        ClassifyType(type) != NumericTypeKind.None;

    public static bool RequiresMemoryArena(ITypeSymbol? type) =>
        ClassifyType(type) == NumericTypeKind.BigInteger;

    public static bool TryFormatCudaType(
        ITypeSymbol? type,
        Func<ITypeSymbol, string> formatElementType,
        out string cudaType)
    {
        var kind = ClassifyType(type);
        switch (kind)
        {
            case NumericTypeKind.Decimal: cudaType = "csharp2cuda_decimal"; return true;
            case NumericTypeKind.Half: cudaType = "csharp2cuda_half"; return true;
            case NumericTypeKind.Int128: cudaType = "csharp2cuda_i128"; return true;
            case NumericTypeKind.UInt128: cudaType = "csharp2cuda_u128"; return true;
            case NumericTypeKind.Complex: cudaType = "csharp2cuda_complex"; return true;
            case NumericTypeKind.BigInteger: cudaType = "csharp2cuda_bigint"; return true;
            case NumericTypeKind.Vector64 or NumericTypeKind.Vector128 or NumericTypeKind.Vector256 or NumericTypeKind.Vector:
                return TryFormatVectorCudaType(kind, type as INamedTypeSymbol, formatElementType, out cudaType);
            default:
                cudaType = string.Empty;
                return false;
        }
    }

    public static bool TryGetVectorElementCount(NumericTypeKind kind, ITypeSymbol? elementType, out int count)
    {
        count = 0;
        var byteWidth = kind switch
        {
            NumericTypeKind.Vector64 => 8,
            NumericTypeKind.Vector128 or NumericTypeKind.Vector => 16,
            NumericTypeKind.Vector256 => 32,
            _ => 0
        };
        if (byteWidth == 0 || elementType is null)
            return false;

        var elementSize = GetElementByteSize(elementType.SpecialType);
        if (elementSize == 0 || (byteWidth % elementSize) != 0)
            return false;

        count = byteWidth / elementSize;
        return true;
    }

    public static string FormatDecimalInitializer(decimal value)
    {
        Span<int> bits = stackalloc int[4];
        _ = decimal.GetBits(value, bits);
        var lo = unchecked((uint)bits[0]).ToString(CultureInfo.InvariantCulture);
        var mid = unchecked((uint)bits[1]).ToString(CultureInfo.InvariantCulture);
        var hi = unchecked((uint)bits[2]).ToString(CultureInfo.InvariantCulture);
        var flags = unchecked((uint)bits[3]).ToString("x8", CultureInfo.InvariantCulture);
        return $"{{ {lo}u, {mid}u, {hi}u, 0x{flags}u }}";
    }

    public static string FormatDecimalLiteral(decimal value, bool forStaticInitializer = false)
    {
        var init = FormatDecimalInitializer(value);
        return forStaticInitializer ? init : $"csharp2cuda_decimal{init}";
    }

    public static string FormatHalfLiteral(Half value, bool forStaticInitializer = false)
    {
        var bits = BitConverter.HalfToUInt16Bits(value).ToString("x4", CultureInfo.InvariantCulture);
        var init = $"{{ 0x{bits}u }}";
        return forStaticInitializer ? init : $"csharp2cuda_half{init}";
    }

    public static string FormatInt128Literal(Int128 value, bool forStaticInitializer = false)
    {
        var lo = unchecked((ulong)value);
        var hi = unchecked((long)(value >> 64));
        var hiText = hi == long.MinValue
            ? "(-9223372036854775807LL - 1LL)"
            : hi.ToString(CultureInfo.InvariantCulture) + "LL";
        var loText = lo.ToString(CultureInfo.InvariantCulture) + "ull";
        var init = $"{{ {hiText}, {loText} }}";
        return forStaticInitializer ? init : $"csharp2cuda_i128{init}";
    }

    public static string FormatUInt128Literal(UInt128 value, bool forStaticInitializer = false)
    {
        var lo = unchecked((ulong)value);
        var hi = unchecked((ulong)(value >> 64));
        var init = $"{{ {hi.ToString(CultureInfo.InvariantCulture)}ull, {lo.ToString(CultureInfo.InvariantCulture)}ull }}";
        return forStaticInitializer ? init : $"csharp2cuda_u128{init}";
    }

    public static bool TryFormatLiteral(object? value, ITypeSymbol? targetType, bool forStaticInitializer, out string literal)
    {
        if (value is decimal d)
        {
            literal = FormatDecimalLiteral(d, forStaticInitializer);
            return true;
        }
        if (value is Half h)
        {
            literal = FormatHalfLiteral(h, forStaticInitializer);
            return true;
        }
        if (value is Int128 i128)
        {
            literal = FormatInt128Literal(i128, forStaticInitializer);
            return true;
        }
        if (value is UInt128 u128)
        {
            literal = FormatUInt128Literal(u128, forStaticInitializer);
            return true;
        }
        if (targetType?.SpecialType == SpecialType.System_Decimal && value is not null)
        {
            literal = FormatDecimalLiteral(Convert.ToDecimal(value, CultureInfo.InvariantCulture), forStaticInitializer);
            return true;
        }
        literal = string.Empty;
        return false;
    }

    public static bool TryTranslateVectorStaticProperty(IPropertySymbol property, out string expression)
    {
        expression = string.Empty;
        if (!property.IsStatic || property.ContainingType is null)
            return false;

        if (string.Equals(property.Name, "IsHardwareAccelerated", StringComparison.Ordinal) &&
            IsVectorStaticHelperType(property.ContainingType))
        {
            expression = "false";
            return true;
        }

        var kind = ClassifyType(property.ContainingType);
        if (kind is not (NumericTypeKind.Vector64 or NumericTypeKind.Vector128 or NumericTypeKind.Vector256 or NumericTypeKind.Vector))
            return false;

        if (string.Equals(property.Name, "Count", StringComparison.Ordinal) &&
            property.ContainingType.TypeArguments.Length == 1 &&
            TryGetVectorElementCount(kind, property.ContainingType.TypeArguments[0], out var count))
        {
            expression = count.ToString(CultureInfo.InvariantCulture);
            return true;
        }

        if (string.Equals(property.Name, "Zero", StringComparison.Ordinal))
        {
            expression = "{}";
            return true;
        }

        return false;
    }

    public static bool TryTranslateBinaryOperator(
        NumericTypeKind kind,
        string operatorToken,
        string left,
        string right,
        bool isChecked,
        string errorArg,
        string ovfCode,
        string divZeroCode,
        string memoryArgs,
        string oomCode,
        out string expression) =>
        kind switch
        {
            NumericTypeKind.Decimal => TryTranslateDecimalBinary(operatorToken, left, right, errorArg, ovfCode, divZeroCode, out expression),
            NumericTypeKind.Half => TryTranslateHalfBinary(operatorToken, left, right, out expression),
            NumericTypeKind.Int128 => TryTranslateInt128Binary(operatorToken, left, right, isChecked, errorArg, ovfCode, divZeroCode, out expression),
            NumericTypeKind.UInt128 => TryTranslateUInt128Binary(operatorToken, left, right, isChecked, errorArg, ovfCode, divZeroCode, out expression),
            NumericTypeKind.Complex => TryTranslateComplexBinary(operatorToken, left, right, out expression),
            NumericTypeKind.BigInteger => TryTranslateBigIntBinary(operatorToken, left, right, memoryArgs, errorArg, divZeroCode, oomCode, out expression),
            NumericTypeKind.Vector64 or NumericTypeKind.Vector128 or NumericTypeKind.Vector256 or NumericTypeKind.Vector =>
                TryTranslateVectorBinary(operatorToken, left, right, out expression),
            _ => Fail(out expression)
        };

    public static bool TryTranslateUnaryOperator(
        NumericTypeKind kind,
        string operatorToken,
        string operand,
        bool isChecked,
        string errorArg,
        string ovfCode,
        string memoryArgs,
        string oomCode,
        out string expression) =>
        (kind, operatorToken) switch
        {
            (NumericTypeKind.Decimal, "-") => Ok($"csharp2cuda_decimal_neg({operand})", out expression),
            (NumericTypeKind.Decimal, "+") => Ok(operand, out expression),
            (NumericTypeKind.Half, "-") => Ok($"csharp2cuda_half_neg({operand})", out expression),
            (NumericTypeKind.Half, "+") => Ok(operand, out expression),
            (NumericTypeKind.Int128, "-") => Ok(isChecked ? $"csharp2cuda_i128_neg_checked({operand}, {errorArg}, {ovfCode})" : $"csharp2cuda_i128_neg({operand})", out expression),
            (NumericTypeKind.Complex, "-") => Ok($"csharp2cuda_complex_neg({operand})", out expression),
            (NumericTypeKind.BigInteger, "-") => Ok($"csharp2cuda_bigint_neg({operand})", out expression),
            (NumericTypeKind.BigInteger, "~") => Ok($"csharp2cuda_bigint_not({operand}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            _ => Fail(out expression)
        };

    public static bool TryTranslateDecimalMethod(
        string methodName,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argErrCode,
        out string expression) =>
        (methodName, arguments.Count) switch
        {
            ("Floor", 1) => Ok($"csharp2cuda_decimal_floor({arguments[0]})", out expression),
            ("Ceiling", 1) => Ok($"csharp2cuda_decimal_ceiling({arguments[0]})", out expression),
            ("Truncate", 1) => Ok($"csharp2cuda_decimal_truncate({arguments[0]})", out expression),
            ("Negate", 1) => Ok($"csharp2cuda_decimal_neg({arguments[0]})", out expression),
            ("Round", 1) => Ok($"csharp2cuda_decimal_round({arguments[0]}, 0, 0, {errorArg}, {argErrCode})", out expression),
            ("Round", 2) => Ok($"csharp2cuda_decimal_round({arguments[0]}, {arguments[1]}, 0, {errorArg}, {argErrCode})", out expression),
            ("Round", 3) => Ok($"csharp2cuda_decimal_round({arguments[0]}, {arguments[1]}, {arguments[2]}, {errorArg}, {argErrCode})", out expression),
            ("Compare", 2) => Ok($"csharp2cuda_decimal_compare({arguments[0]}, {arguments[1]})", out expression),
            ("Equals", 2) => Ok($"csharp2cuda_decimal_equals({arguments[0]}, {arguments[1]})", out expression),
            _ => Fail(out expression)
        };

    public static bool TryTranslateComplexMethod(
        string methodName,
        IReadOnlyList<string> arguments,
        out string expression) =>
        (methodName, arguments.Count) switch
        {
            ("Conjugate", 1) => Ok($"csharp2cuda_complex_conjugate({arguments[0]})", out expression),
            ("Abs", 1) => Ok($"csharp2cuda_complex_magnitude({arguments[0]})", out expression),
            ("Equals", 2) => Ok($"csharp2cuda_complex_equals({arguments[0]}, {arguments[1]})", out expression),
            _ => Fail(out expression)
        };

    public static bool TryTranslateBigIntegerMethod(
        string methodName,
        IReadOnlyList<string> arguments,
        string memoryArgs,
        string errorArg,
        string divZeroCode,
        string oomCode,
        out string expression) =>
        (methodName, arguments.Count) switch
        {
            ("Abs", 1) => Ok($"csharp2cuda_bigint_abs({arguments[0]})", out expression),
            ("Negate", 1) => Ok($"csharp2cuda_bigint_neg({arguments[0]})", out expression),
            ("Compare", 2) => Ok($"csharp2cuda_bigint_compare({arguments[0]}, {arguments[1]})", out expression),
            ("GreatestCommonDivisor", 2) => Ok($"csharp2cuda_bigint_gcd({arguments[0]}, {arguments[1]}, {memoryArgs}, {errorArg}, {divZeroCode}, {oomCode})", out expression),
            _ => Fail(out expression)
        };

    public static bool TryTranslateVectorMethod(
        NumericTypeKind kind,
        string elementCudaType,
        string methodName,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argErrCode,
        out string expression)
    {
        var vecType = GetVectorTemplatePrefix(kind) + "<" + elementCudaType + ">";
        return (methodName, arguments.Count) switch
        {
            ("Create", 1) => Ok($"csharp2cuda_vec_create<{vecType}, {elementCudaType}>({arguments[0]})", out expression),
            ("Add", 2) => Ok($"csharp2cuda_vec_add({arguments[0]}, {arguments[1]})", out expression),
            ("Subtract", 2) => Ok($"csharp2cuda_vec_sub({arguments[0]}, {arguments[1]})", out expression),
            ("Multiply", 2) => Ok($"csharp2cuda_vec_mul({arguments[0]}, {arguments[1]})", out expression),
            ("Divide", 2) => Ok($"csharp2cuda_vec_div({arguments[0]}, {arguments[1]})", out expression),
            ("Min", 2) => Ok($"csharp2cuda_vec_min({arguments[0]}, {arguments[1]})", out expression),
            ("Max", 2) => Ok($"csharp2cuda_vec_max({arguments[0]}, {arguments[1]})", out expression),
            ("Abs", 1) => Ok($"csharp2cuda_vec_abs({arguments[0]})", out expression),
            ("Sqrt", 1) => Ok($"csharp2cuda_vec_sqrt({arguments[0]})", out expression),
            ("Sum", 1) => Ok($"csharp2cuda_vec_sum<{vecType}, {elementCudaType}>({arguments[0]})", out expression),
            ("Dot", 2) => Ok($"csharp2cuda_vec_dot<{vecType}, {elementCudaType}>({arguments[0]}, {arguments[1]})", out expression),
            ("GetElement", 2) => Ok($"csharp2cuda_vec_get_element<{vecType}, {elementCudaType}>({arguments[0]}, {arguments[1]}, {errorArg}, {argErrCode})", out expression),
            ("WithElement", 3) => Ok($"csharp2cuda_vec_with_element<{vecType}, {elementCudaType}>({arguments[0]}, {arguments[1]}, {arguments[2]}, {errorArg}, {argErrCode})", out expression),
            _ => Fail(out expression)
        };
    }

    private static bool TryFormatVectorCudaType(
        NumericTypeKind kind,
        INamedTypeSymbol? named,
        Func<ITypeSymbol, string> formatElementType,
        out string cudaType)
    {
        if (named is null || named.TypeArguments.Length != 1)
        {
            cudaType = string.Empty;
            return false;
        }
        var element = formatElementType(named.TypeArguments[0]);
        cudaType = $"{GetVectorTemplatePrefix(kind)}<{element}>";
        return true;
    }

    private static string GetVectorTemplatePrefix(NumericTypeKind kind) => kind switch
    {
        NumericTypeKind.Vector64 => "csharp2cuda_vec64",
        NumericTypeKind.Vector128 => "csharp2cuda_vec128",
        NumericTypeKind.Vector256 => "csharp2cuda_vec256",
        NumericTypeKind.Vector => "csharp2cuda_vec",
        _ => string.Empty
    };

    private static int GetElementByteSize(SpecialType specialType) => specialType switch
    {
        SpecialType.System_Byte or SpecialType.System_SByte => 1,
        SpecialType.System_Int16 or SpecialType.System_UInt16 => 2,
        SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Single => 4,
        SpecialType.System_Int64 or SpecialType.System_UInt64 or SpecialType.System_Double => 8,
        _ => 0
    };

    private static bool TryTranslateDecimalBinary(
        string op, string left, string right, string errorArg, string ovfCode, string divZeroCode, out string expression) =>
        op switch
        {
            "+" => Ok($"csharp2cuda_decimal_add({left}, {right}, {errorArg}, {ovfCode})", out expression),
            "-" => Ok($"csharp2cuda_decimal_sub({left}, {right}, {errorArg}, {ovfCode})", out expression),
            "*" => Ok($"csharp2cuda_decimal_mul({left}, {right}, {errorArg}, {ovfCode})", out expression),
            "/" => Ok($"csharp2cuda_decimal_div({left}, {right}, {errorArg}, {divZeroCode}, {ovfCode})", out expression),
            "%" => Ok($"csharp2cuda_decimal_rem({left}, {right}, {errorArg}, {divZeroCode})", out expression),
            "==" => Ok($"csharp2cuda_decimal_equals({left}, {right})", out expression),
            "!=" => Ok($"(!csharp2cuda_decimal_equals({left}, {right}))", out expression),
            "<" => Ok($"(csharp2cuda_decimal_compare({left}, {right}) < 0)", out expression),
            "<=" => Ok($"(csharp2cuda_decimal_compare({left}, {right}) <= 0)", out expression),
            ">" => Ok($"(csharp2cuda_decimal_compare({left}, {right}) > 0)", out expression),
            ">=" => Ok($"(csharp2cuda_decimal_compare({left}, {right}) >= 0)", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateHalfBinary(string op, string left, string right, out string expression) =>
        op switch
        {
            "+" => Ok($"csharp2cuda_half_add({left}, {right})", out expression),
            "-" => Ok($"csharp2cuda_half_sub({left}, {right})", out expression),
            "*" => Ok($"csharp2cuda_half_mul({left}, {right})", out expression),
            "/" => Ok($"csharp2cuda_half_div({left}, {right})", out expression),
            "==" => Ok($"csharp2cuda_half_eq({left}, {right})", out expression),
            "!=" => Ok($"csharp2cuda_half_ne({left}, {right})", out expression),
            "<" => Ok($"csharp2cuda_half_lt({left}, {right})", out expression),
            "<=" => Ok($"csharp2cuda_half_le({left}, {right})", out expression),
            ">" => Ok($"csharp2cuda_half_gt({left}, {right})", out expression),
            ">=" => Ok($"csharp2cuda_half_ge({left}, {right})", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateInt128Binary(
        string op, string left, string right, bool isChecked, string errorArg, string ovfCode, string divZeroCode, out string expression) =>
        op switch
        {
            "+" => Ok(isChecked ? $"csharp2cuda_i128_add_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_i128_add({left}, {right})", out expression),
            "-" => Ok(isChecked ? $"csharp2cuda_i128_sub_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_i128_sub({left}, {right})", out expression),
            "*" => Ok(isChecked ? $"csharp2cuda_i128_mul_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_i128_mul({left}, {right})", out expression),
            "/" => Ok($"csharp2cuda_i128_div({left}, {right}, {errorArg}, {divZeroCode}, {ovfCode})", out expression),
            "%" => Ok($"csharp2cuda_i128_rem({left}, {right}, {errorArg}, {divZeroCode}, {ovfCode})", out expression),
            "<<" => Ok($"csharp2cuda_i128_shl({left}, {right})", out expression),
            ">>" => Ok($"csharp2cuda_i128_shr({left}, {right})", out expression),
            ">>>" => Ok($"csharp2cuda_i128_ushr({left}, {right})", out expression),
            "==" => Ok($"csharp2cuda_i128_eq({left}, {right})", out expression),
            "!=" => Ok($"(!csharp2cuda_i128_eq({left}, {right}))", out expression),
            "<" => Ok($"csharp2cuda_i128_lt({left}, {right})", out expression),
            "<=" => Ok($"csharp2cuda_i128_le({left}, {right})", out expression),
            ">" => Ok($"csharp2cuda_i128_gt({left}, {right})", out expression),
            ">=" => Ok($"csharp2cuda_i128_ge({left}, {right})", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateUInt128Binary(
        string op, string left, string right, bool isChecked, string errorArg, string ovfCode, string divZeroCode, out string expression) =>
        op switch
        {
            "+" => Ok(isChecked ? $"csharp2cuda_u128_add_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_u128_add({left}, {right})", out expression),
            "-" => Ok(isChecked ? $"csharp2cuda_u128_sub_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_u128_sub({left}, {right})", out expression),
            "*" => Ok(isChecked ? $"csharp2cuda_u128_mul_checked({left}, {right}, {errorArg}, {ovfCode})" : $"csharp2cuda_u128_mul({left}, {right})", out expression),
            "/" => Ok($"csharp2cuda_u128_div({left}, {right}, {errorArg}, {divZeroCode})", out expression),
            "%" => Ok($"csharp2cuda_u128_rem({left}, {right}, {errorArg}, {divZeroCode})", out expression),
            "<<" => Ok($"csharp2cuda_u128_shl({left}, {right})", out expression),
            ">>" or ">>>" => Ok($"csharp2cuda_u128_shr({left}, {right})", out expression),
            "==" => Ok($"csharp2cuda_u128_eq({left}, {right})", out expression),
            "!=" => Ok($"(!csharp2cuda_u128_eq({left}, {right}))", out expression),
            "<" => Ok($"csharp2cuda_u128_lt({left}, {right})", out expression),
            "<=" => Ok($"csharp2cuda_u128_le({left}, {right})", out expression),
            ">" => Ok($"csharp2cuda_u128_gt({left}, {right})", out expression),
            ">=" => Ok($"csharp2cuda_u128_ge({left}, {right})", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateComplexBinary(string op, string left, string right, out string expression) =>
        op switch
        {
            "+" => Ok($"csharp2cuda_complex_add({left}, {right})", out expression),
            "-" => Ok($"csharp2cuda_complex_sub({left}, {right})", out expression),
            "*" => Ok($"csharp2cuda_complex_mul({left}, {right})", out expression),
            "/" => Ok($"csharp2cuda_complex_div({left}, {right})", out expression),
            "==" => Ok($"csharp2cuda_complex_eq({left}, {right})", out expression),
            "!=" => Ok($"csharp2cuda_complex_ne({left}, {right})", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateBigIntBinary(
        string op, string left, string right, string memoryArgs, string errorArg, string divZeroCode, string oomCode, out string expression) =>
        op switch
        {
            "+" => Ok($"csharp2cuda_bigint_add({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "-" => Ok($"csharp2cuda_bigint_sub({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "*" => Ok($"csharp2cuda_bigint_mul({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "/" => Ok($"csharp2cuda_bigint_div({left}, {right}, {memoryArgs}, {errorArg}, {divZeroCode}, {oomCode})", out expression),
            "%" => Ok($"csharp2cuda_bigint_rem({left}, {right}, {memoryArgs}, {errorArg}, {divZeroCode}, {oomCode})", out expression),
            "<<" => Ok($"csharp2cuda_bigint_shl({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            ">>" => Ok($"csharp2cuda_bigint_shr({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "&" => Ok($"csharp2cuda_bigint_and({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "|" => Ok($"csharp2cuda_bigint_or({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "^" => Ok($"csharp2cuda_bigint_xor({left}, {right}, {memoryArgs}, {errorArg}, {oomCode})", out expression),
            "==" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) == 0)", out expression),
            "!=" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) != 0)", out expression),
            "<" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) < 0)", out expression),
            "<=" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) <= 0)", out expression),
            ">" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) > 0)", out expression),
            ">=" => Ok($"(csharp2cuda_bigint_compare({left}, {right}) >= 0)", out expression),
            _ => Fail(out expression)
        };

    private static bool TryTranslateVectorBinary(string op, string left, string right, out string expression) =>
        op switch
        {
            "+" => Ok($"csharp2cuda_vec_add({left}, {right})", out expression),
            "-" => Ok($"csharp2cuda_vec_sub({left}, {right})", out expression),
            "*" => Ok($"csharp2cuda_vec_mul({left}, {right})", out expression),
            "/" => Ok($"csharp2cuda_vec_div({left}, {right})", out expression),
            _ => Fail(out expression)
        };

    private static bool Ok(string value, out string expression)
    {
        expression = value;
        return true;
    }

    private static bool Fail(out string expression)
    {
        expression = string.Empty;
        return false;
    }
}
