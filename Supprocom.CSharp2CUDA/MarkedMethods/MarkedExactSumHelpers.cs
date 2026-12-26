namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedExactSumHelpers
{
    public const int DefaultPieceSize = 1024;

    public const string ScratchAllocHelper = """
        static __device__ __forceinline__ char* csharp2cuda_scratch_ptr(char* memory, long long memory_length, unsigned long long cur, unsigned long long align, unsigned long long count, unsigned long long elem_size, unsigned long long* next_out)
        {
            if (memory == nullptr || memory_length < 16 || cur > (unsigned long long)memory_length) return nullptr;
            unsigned long long limit = (unsigned long long)memory_length;
            if (elem_size > 0 && count > limit / elem_size) return nullptr;
            unsigned long long bytes = count * elem_size;
            unsigned long long pad = (align - (cur & (align - 1ull))) & (align - 1ull);
            unsigned long long rem = limit - cur;
            if (pad > rem || bytes > rem - pad) return nullptr;
            unsigned long long aligned = cur + pad;
            *next_out = aligned + bytes;
            return memory + aligned;
        }
        """;

    public const string ExactDoubleSumHelper = """
        struct csharp2cuda_f64_rule
        {
            bool negative;
            int exponent;
            bool even_valid;
            long long even_delta;
            long long even_min_delta;
            long long even_max_delta;
            bool odd_valid;
            long long odd_delta;
            long long odd_min_delta;
            long long odd_max_delta;
        };
        static __device__ __forceinline__ bool csharp2cuda_f64_try_binade(double value, bool* negative, int* exponent)
        {
            unsigned long long bits = (unsigned long long)__double_as_longlong(value);
            *negative = (bits & 0x8000000000000000ull) != 0ull;
            unsigned long long abs_bits = bits & ~0x8000000000000000ull;
            if (abs_bits == 0ull || abs_bits >= 0x7FF0000000000000ull) { *exponent = 0; return false; }
            int raw_exp = (int)(abs_bits >> 52);
            *exponent = raw_exp == 0 ? -1022 : raw_exp - 1023;
            return true;
        }
        static __device__ __forceinline__ double csharp2cuda_f64_pow2(int exponent)
        {
            return __longlong_as_double((long long)(exponent + 1023) << 52);
        }
        static __device__ __forceinline__ long long csharp2cuda_f64_min_sig(int exponent)
        {
            return exponent == -1022 ? 1LL : (1LL << 52);
        }
        static __device__ __forceinline__ csharp2cuda_f64_rule csharp2cuda_f64_invalid_rule(csharp2cuda_f64_rule rule)
        {
            csharp2cuda_f64_rule r = {};
            r.negative = rule.negative;
            r.exponent = rule.exponent;
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_f64_rule csharp2cuda_f64_rule_create(double near)
        {
            bool neg = false;
            int exp = 0;
            csharp2cuda_f64_rule r = {};
            if (!csharp2cuda_f64_try_binade(near, &neg, &exp)) return r;
            r.negative = neg;
            r.exponent = exp;
            r.even_valid = true;
            r.odd_valid = true;
            return r;
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_track_has_start(long long min_sig, long long min_d, long long max_d, long long parity)
        {
            long long max_sig = (1LL << 53) - 1LL;
            if (max_d - min_d > max_sig - min_sig) return false;
            long long lo_bound = min_sig - min_d;
            long long k_lo = min_sig > lo_bound ? min_sig : lo_bound;
            if ((k_lo & 1LL) != parity) k_lo++;
            long long hi_bound = max_sig - max_d;
            long long k_hi = max_sig < hi_bound ? max_sig : hi_bound;
            if ((k_hi & 1LL) != parity) k_hi--;
            return k_lo <= k_hi;
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_update_track(bool valid, long long delta, long long min_d, long long max_d, long long parity, bool inc_mag, long long d_even, long long d_odd, long long up_need, long long down_need, long long min_sig, long long* next_delta, long long* next_min, long long* next_max)
        {
            *next_delta = delta;
            *next_min = min_d;
            *next_max = max_d;
            if (!valid) return false;
            if (inc_mag) { long long s_max = delta + up_need; if (s_max > *next_max) *next_max = s_max; }
            else { long long s_min = delta - down_need; if (s_min < *next_min) *next_min = s_min; }
            if (!csharp2cuda_f64_track_has_start(min_sig, *next_min, *next_max, parity)) return false;
            *next_delta = delta + (((parity + delta) & 1LL) == 0LL ? d_even : d_odd);
            return true;
        }
        static __device__ __forceinline__ csharp2cuda_f64_rule csharp2cuda_f64_rule_then(csharp2cuda_f64_rule rule, double value)
        {
            if (!(rule.even_valid || rule.odd_valid)) return rule;
            double abs_val = fabs(value);
            if (!isfinite(abs_val)) return csharp2cuda_f64_invalid_rule(rule);
            if (abs_val == 0.0) return rule;
            if (abs_val >= csharp2cuda_f64_pow2(rule.exponent)) return csharp2cuda_f64_invalid_rule(rule);
            bool inc_mag = rule.negative ? value < 0.0 : value > 0.0;
            double scaled = rule.exponent >= -971
                ? __dmul_rn(abs_val, csharp2cuda_f64_pow2(52 - rule.exponent))
                : __dmul_rn(__dmul_rn(abs_val, csharp2cuda_f64_pow2(52)), csharp2cuda_f64_pow2(-rule.exponent));
            double q_dbl = floor(scaled);
            double f = __dsub_rn(scaled, q_dbl);
            long long q = (long long)q_dbl;
            bool q_odd = (q & 1LL) != 0LL;
            long long d_even = (f > 0.5 || (f == 0.5 && q_odd)) ? q + 1LL : q;
            long long d_odd = (f > 0.5 || (f == 0.5 && !q_odd)) ? q + 1LL : q;
            if (!inc_mag) { d_even = -d_even; d_odd = -d_odd; }
            long long up_need = f >= 0.5 ? q + 1LL : q;
            long long down_need = f > 0.0 ? q + 1LL : q;
            long long min_sig = csharp2cuda_f64_min_sig(rule.exponent);
            csharp2cuda_f64_rule next = {};
            next.negative = rule.negative;
            next.exponent = rule.exponent;
            next.even_valid = csharp2cuda_f64_update_track(rule.even_valid, rule.even_delta, rule.even_min_delta, rule.even_max_delta, 0LL, inc_mag, d_even, d_odd, up_need, down_need, min_sig, &next.even_delta, &next.even_min_delta, &next.even_max_delta);
            next.odd_valid = csharp2cuda_f64_update_track(rule.odd_valid, rule.odd_delta, rule.odd_min_delta, rule.odd_max_delta, 1LL, inc_mag, d_even, d_odd, up_need, down_need, min_sig, &next.odd_delta, &next.odd_min_delta, &next.odd_max_delta);
            return next;
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_rule_apply(csharp2cuda_f64_rule rule, double* sum)
        {
            if (!(rule.even_valid || rule.odd_valid)) return false;
            bool neg = false;
            int exp = 0;
            if (!csharp2cuda_f64_try_binade(*sum, &neg, &exp) || neg != rule.negative || exp != rule.exponent) return false;
            unsigned long long abs_bits = (unsigned long long)__double_as_longlong(*sum) & ~0x8000000000000000ull;
            unsigned long long raw_exp = abs_bits >> 52;
            unsigned long long frac = abs_bits & 0x000FFFFFFFFFFFFFull;
            long long sig = raw_exp == 0ull ? (long long)frac : (long long)((1ull << 52) | frac);
            bool is_odd = (sig & 1LL) != 0LL;
            if (!(is_odd ? rule.odd_valid : rule.even_valid)) return false;
            long long delta = is_odd ? rule.odd_delta : rule.even_delta;
            long long min_d = is_odd ? rule.odd_min_delta : rule.even_min_delta;
            long long max_d = is_odd ? rule.odd_max_delta : rule.even_max_delta;
            long long min_sig = csharp2cuda_f64_min_sig(exp);
            long long max_sig = (1LL << 53) - 1LL;
            if (min_d < min_sig - sig || max_d > max_sig - sig) return false;
            long long next_sig = sig + delta;
            unsigned long long sign_bit = neg ? 0x8000000000000000ull : 0ull;
            unsigned long long out_bits = next_sig < (1LL << 52)
                ? (sign_bit | (unsigned long long)next_sig)
                : (sign_bit | ((unsigned long long)(exp + 1023) << 52) | ((unsigned long long)next_sig & 0x000FFFFFFFFFFFFFull));
            *sum = __longlong_as_double((long long)out_bits);
            return true;
        }
        """;

    public const string ExactFloatSumHelper = """
        struct csharp2cuda_f32_rule
        {
            bool negative;
            int exponent;
            bool even_valid;
            int even_delta;
            int even_min_delta;
            int even_max_delta;
            bool odd_valid;
            int odd_delta;
            int odd_min_delta;
            int odd_max_delta;
        };
        static __device__ __forceinline__ bool csharp2cuda_f32_try_binade(float value, bool* negative, int* exponent)
        {
            unsigned int bits = (unsigned int)__float_as_int(value);
            *negative = (bits & 0x80000000u) != 0u;
            unsigned int abs_bits = bits & ~0x80000000u;
            if (abs_bits == 0u || abs_bits >= 0x7F800000u) { *exponent = 0; return false; }
            int raw_exp = (int)(abs_bits >> 23);
            *exponent = raw_exp == 0 ? -126 : raw_exp - 127;
            return true;
        }
        static __device__ __forceinline__ float csharp2cuda_f32_pow2(int exponent)
        {
            return __int_as_float((exponent + 127) << 23);
        }
        static __device__ __forceinline__ int csharp2cuda_f32_min_sig(int exponent)
        {
            return exponent == -126 ? 1 : (1 << 23);
        }
        static __device__ __forceinline__ csharp2cuda_f32_rule csharp2cuda_f32_invalid_rule(csharp2cuda_f32_rule rule)
        {
            csharp2cuda_f32_rule r = {};
            r.negative = rule.negative;
            r.exponent = rule.exponent;
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_f32_rule csharp2cuda_f32_rule_create(float near)
        {
            bool neg = false;
            int exp = 0;
            csharp2cuda_f32_rule r = {};
            if (!csharp2cuda_f32_try_binade(near, &neg, &exp)) return r;
            r.negative = neg;
            r.exponent = exp;
            r.even_valid = true;
            r.odd_valid = true;
            return r;
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_track_has_start(int min_sig, int min_d, int max_d, int parity)
        {
            long long max_sig = (1LL << 24) - 1LL;
            if ((long long)max_d - (long long)min_d > max_sig - (long long)min_sig) return false;
            long long lo_bound = (long long)min_sig - (long long)min_d;
            long long k_lo = (long long)min_sig > lo_bound ? (long long)min_sig : lo_bound;
            if ((k_lo & 1LL) != parity) k_lo++;
            long long hi_bound = max_sig - (long long)max_d;
            long long k_hi = max_sig < hi_bound ? max_sig : hi_bound;
            if ((k_hi & 1LL) != parity) k_hi--;
            return k_lo <= k_hi;
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_update_track(bool valid, int delta, int min_d, int max_d, int parity, bool inc_mag, int d_even, int d_odd, int up_need, int down_need, int min_sig, int* next_delta, int* next_min, int* next_max)
        {
            *next_delta = delta;
            *next_min = min_d;
            *next_max = max_d;
            if (!valid) return false;
            if (inc_mag) { int s_max = delta + up_need; if (s_max > *next_max) *next_max = s_max; }
            else { int s_min = delta - down_need; if (s_min < *next_min) *next_min = s_min; }
            if (!csharp2cuda_f32_track_has_start(min_sig, *next_min, *next_max, parity)) return false;
            *next_delta = delta + (((parity + delta) & 1) == 0 ? d_even : d_odd);
            return true;
        }
        static __device__ __forceinline__ csharp2cuda_f32_rule csharp2cuda_f32_rule_then(csharp2cuda_f32_rule rule, float value)
        {
            if (!(rule.even_valid || rule.odd_valid)) return rule;
            float abs_val = fabsf(value);
            if (!isfinite(abs_val)) return csharp2cuda_f32_invalid_rule(rule);
            if (abs_val == 0.0f) return rule;
            if (abs_val >= csharp2cuda_f32_pow2(rule.exponent)) return csharp2cuda_f32_invalid_rule(rule);
            bool inc_mag = rule.negative ? value < 0.0f : value > 0.0f;
            float scaled = rule.exponent >= -104
                ? __fmul_rn(abs_val, csharp2cuda_f32_pow2(23 - rule.exponent))
                : __fmul_rn(__fmul_rn(abs_val, csharp2cuda_f32_pow2(23)), csharp2cuda_f32_pow2(-rule.exponent));
            float q_flt = floorf(scaled);
            float f = __fsub_rn(scaled, q_flt);
            int q = (int)q_flt;
            bool q_odd = (q & 1) != 0;
            int d_even = (f > 0.5f || (f == 0.5f && q_odd)) ? q + 1 : q;
            int d_odd = (f > 0.5f || (f == 0.5f && !q_odd)) ? q + 1 : q;
            if (!inc_mag) { d_even = -d_even; d_odd = -d_odd; }
            int up_need = f >= 0.5f ? q + 1 : q;
            int down_need = f > 0.0f ? q + 1 : q;
            int min_sig = csharp2cuda_f32_min_sig(rule.exponent);
            csharp2cuda_f32_rule next = {};
            next.negative = rule.negative;
            next.exponent = rule.exponent;
            next.even_valid = csharp2cuda_f32_update_track(rule.even_valid, rule.even_delta, rule.even_min_delta, rule.even_max_delta, 0, inc_mag, d_even, d_odd, up_need, down_need, min_sig, &next.even_delta, &next.even_min_delta, &next.even_max_delta);
            next.odd_valid = csharp2cuda_f32_update_track(rule.odd_valid, rule.odd_delta, rule.odd_min_delta, rule.odd_max_delta, 1, inc_mag, d_even, d_odd, up_need, down_need, min_sig, &next.odd_delta, &next.odd_min_delta, &next.odd_max_delta);
            return next;
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_rule_apply(csharp2cuda_f32_rule rule, float* sum)
        {
            if (!(rule.even_valid || rule.odd_valid)) return false;
            bool neg = false;
            int exp = 0;
            if (!csharp2cuda_f32_try_binade(*sum, &neg, &exp) || neg != rule.negative || exp != rule.exponent) return false;
            unsigned int abs_bits = (unsigned int)__float_as_int(*sum) & ~0x80000000u;
            unsigned int raw_exp = abs_bits >> 23;
            unsigned int frac = abs_bits & 0x007FFFFFu;
            int sig = raw_exp == 0u ? (int)frac : (int)((1u << 23) | frac);
            bool is_odd = (sig & 1) != 0;
            if (!(is_odd ? rule.odd_valid : rule.even_valid)) return false;
            int delta = is_odd ? rule.odd_delta : rule.even_delta;
            int min_d = is_odd ? rule.odd_min_delta : rule.even_min_delta;
            int max_d = is_odd ? rule.odd_max_delta : rule.even_max_delta;
            int min_sig = csharp2cuda_f32_min_sig(exp);
            int max_sig = (1 << 24) - 1;
            if (min_d < min_sig - sig || max_d > max_sig - sig) return false;
            int next_sig = sig + delta;
            unsigned int sign_bit = neg ? 0x80000000u : 0u;
            unsigned int out_bits = next_sig < (1 << 23)
                ? (sign_bit | (unsigned int)next_sig)
                : (sign_bit | ((unsigned int)(exp + 127) << 23) | ((unsigned int)next_sig & 0x007FFFFFu));
            *sum = __int_as_float((int)out_bits);
            return true;
        }
        """;

    public const string Int128Helper = """
        struct csharp2cuda_i128 { long long hi; unsigned long long lo; };
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_from_i64(long long v)
        {
            csharp2cuda_i128 r = { v < 0LL ? -1LL : 0LL, (unsigned long long)v };
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_add(csharp2cuda_i128 a, csharp2cuda_i128 b)
        {
            unsigned long long lo = a.lo + b.lo;
            unsigned long long carry = lo < a.lo ? 1ull : 0ull;
            unsigned long long hi = (unsigned long long)a.hi + (unsigned long long)b.hi + carry;
            csharp2cuda_i128 r = { csharp2cuda_i64_from_bits(hi), lo };
            return r;
        }
        static __device__ __forceinline__ csharp2cuda_i128 csharp2cuda_i128_sub(csharp2cuda_i128 a, csharp2cuda_i128 b)
        {
            unsigned long long lo = a.lo - b.lo;
            unsigned long long borrow = a.lo < b.lo ? 1ull : 0ull;
            unsigned long long hi = (unsigned long long)a.hi - (unsigned long long)b.hi - borrow;
            csharp2cuda_i128 r = { csharp2cuda_i64_from_bits(hi), lo };
            return r;
        }
        static __device__ __forceinline__ bool csharp2cuda_i128_lt(csharp2cuda_i128 a, csharp2cuda_i128 b)
        {
            return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
        }
        static __device__ __forceinline__ bool csharp2cuda_i128_gt(csharp2cuda_i128 a, csharp2cuda_i128 b)
        {
            return a.hi > b.hi || (a.hi == b.hi && a.lo > b.lo);
        }
        static __device__ __forceinline__ long long csharp2cuda_i128_to_i64(csharp2cuda_i128 a)
        {
            return csharp2cuda_i64_from_bits(a.lo);
        }
        static __device__ __forceinline__ bool csharp2cuda_i128_outside_i64(csharp2cuda_i128 a)
        {
            csharp2cuda_i128 min_v = { -1LL, 0x8000000000000000ull };
            csharp2cuda_i128 max_v = { 0LL, 0x7FFFFFFFFFFFFFFFull };
            return csharp2cuda_i128_lt(a, min_v) || csharp2cuda_i128_gt(a, max_v);
        }
        """;

    public const string CheckedInt32SumHelper = """
        struct csharp2cuda_i32_piece_summary { long long total; long long min_prefix; long long max_prefix; };
        """;

    public const string CheckedInt64SumHelper = """
        struct csharp2cuda_i64_piece_summary { csharp2cuda_i128 total; csharp2cuda_i128 min_prefix; csharp2cuda_i128 max_prefix; };
        """;

    public const string FloatMinMaxHelpers = """
        static __device__ __forceinline__ double csharp2cuda_f64_max(double a, double b)
        {
            if (isnan(a)) return a;
            if (isnan(b)) return b;
            if (a == b) return __double_as_longlong(a) >= 0ll ? a : b;
            return a > b ? a : b;
        }
        static __device__ __forceinline__ double csharp2cuda_f64_min(double a, double b)
        {
            if (isnan(a)) return a;
            if (isnan(b)) return b;
            if (a == b) return __double_as_longlong(a) < 0ll ? a : b;
            return a < b ? a : b;
        }
        static __device__ __forceinline__ float csharp2cuda_f32_max(float a, float b)
        {
            if (isnan(a)) return a;
            if (isnan(b)) return b;
            if (a == b) return __float_as_int(a) >= 0 ? a : b;
            return a > b ? a : b;
        }
        static __device__ __forceinline__ float csharp2cuda_f32_min(float a, float b)
        {
            if (isnan(a)) return a;
            if (isnan(b)) return b;
            if (a == b) return __float_as_int(a) < 0 ? a : b;
            return a < b ? a : b;
        }
        static __device__ __forceinline__ int csharp2cuda_i32_max(int a, int b) { return a > b ? a : b; }
        static __device__ __forceinline__ int csharp2cuda_i32_min(int a, int b) { return a < b ? a : b; }
        static __device__ __forceinline__ long long csharp2cuda_i64_max(long long a, long long b) { return a > b ? a : b; }
        static __device__ __forceinline__ long long csharp2cuda_i64_min(long long a, long long b) { return a < b ? a : b; }
        """;
}
