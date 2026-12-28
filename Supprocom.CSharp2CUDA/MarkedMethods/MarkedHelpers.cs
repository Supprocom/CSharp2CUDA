namespace Supprocom.CSharp2CUDA.MarkedMethods;

internal static class MarkedHelpers
{
    public const string WaitHelper = """
        static __device__ __forceinline__ void csharp2cuda_wait() { cooperative_groups::this_grid().sync(); }
        """;

    public const string MinErrorHelper = """
        static __device__ __forceinline__ unsigned long long csharp2cuda_step_key(long long step)
        {
            return (unsigned long long)step ^ 0x8000000000000000ull;
        }
        static __device__ __forceinline__ void csharp2cuda_record_min_step(csharp2cuda_error* error, long long step)
        {
            if (error == nullptr) return;
            atomicMin(&error->min_step_key, csharp2cuda_step_key(step));
            atomicExch(&error->has_min_step, 1);
        }
        static __device__ __forceinline__ void csharp2cuda_record_step_error(csharp2cuda_error* error, int code, long long step, long long value0 = 0, long long value1 = 0)
        {
            if (error == nullptr) return;
            if (atomicCAS(&error->code, 0, code) == 0)
            {
                error->step = step;
                error->value0 = value0;
                error->value1 = value1;
            }
        }
        """;

    public const string MemoryArenaHelpers = """
        template <typename T>
        static __device__ __forceinline__ T* csharp2cuda_new(char* memory, long long memory_length, unsigned long long* memory_used, long long count, csharp2cuda_error* error, int oom_code)
        {
            if (count < 0 || memory == nullptr || memory_length < 0 || memory_used == nullptr)
            {
                csharp2cuda_throw(error, oom_code);
                return nullptr;
            }
            unsigned long long limit = (unsigned long long)memory_length;
            unsigned long long align = (unsigned long long)alignof(T);
            unsigned long long ucount = (unsigned long long)count;
            if (sizeof(T) > 0 && ucount > limit / (unsigned long long)sizeof(T))
            {
                csharp2cuda_throw(error, oom_code);
                return nullptr;
            }
            unsigned long long bytes = ucount * (unsigned long long)sizeof(T);
            unsigned long long cur = atomicAdd(memory_used, 0ull);
            while (true)
            {
                if (cur > limit)
                {
                    csharp2cuda_throw(error, oom_code);
                    return nullptr;
                }
                unsigned long long rem = limit - cur;
                unsigned long long pad = (align - (cur & (align - 1ull))) & (align - 1ull);
                if (pad > rem || bytes > rem - pad)
                {
                    csharp2cuda_throw(error, oom_code);
                    return nullptr;
                }
                unsigned long long aligned = cur + pad;
                unsigned long long next = aligned + bytes;
                unsigned long long prev = atomicCAS(memory_used, cur, next);
                if (prev == cur)
                {
                    T* ptr = (T*)(memory + aligned);
                    for (long long c2c_z = 0; c2c_z < count; c2c_z++) ptr[c2c_z] = {};
                    return ptr;
                }
                cur = prev;
            }
        }
        """;

    public const string ListHelpers = """
        template <typename T> struct csharp2cuda_list { T* data; int count; int capacity; };
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_add(csharp2cuda_list<T>* list, T value, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int oom_code)
        {
            if (list->count >= list->capacity)
            {
                long long next_cap = list->capacity == 0 ? 4 : (long long)list->capacity * 2;
                if (next_cap > 2147483647LL) { csharp2cuda_throw(error, oom_code); return; }
                T* next = csharp2cuda_new<T>(memory, memory_length, memory_used, next_cap, error, oom_code);
                if (next == nullptr) return;
                for (int c2c_k = 0; c2c_k < list->count; c2c_k++) next[c2c_k] = list->data[c2c_k];
                list->data = next;
                list->capacity = (int)next_cap;
            }
            list->data[list->count++] = value;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_param_list_add(T* data, int capacity, int* count, T value, csharp2cuda_error* error, int oom_code)
        {
            if (data == nullptr || count == nullptr || *count < 0 || *count >= capacity) { csharp2cuda_throw(error, oom_code); return; }
            data[(*count)++] = value;
        }
        template <typename T>
        static __device__ __forceinline__ csharp2cuda_list<T> csharp2cuda_list_with_capacity(int capacity, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int neg_code, int oom_code)
        {
            csharp2cuda_list<T> list = {};
            if (capacity < 0) { csharp2cuda_throw(error, neg_code); return list; }
            if (capacity == 0) return list;
            T* data = csharp2cuda_new<T>(memory, memory_length, memory_used, capacity, error, oom_code);
            if (data == nullptr) return list;
            list.data = data;
            list.capacity = capacity;
            return list;
        }
        """;

    public const string ListSearchHelpers = """
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_ro_index_of(const T* data, int count, T value)
        {
            for (int c2c_k = 0; c2c_k < count; c2c_k++) if (data[c2c_k] == value) return c2c_k;
            return -1;
        }
        template <typename T>
        static __device__ __forceinline__ bool csharp2cuda_ro_contains(const T* data, int count, T value)
        {
            return csharp2cuda_ro_index_of(data, count, value) >= 0;
        }
        static __device__ __forceinline__ int csharp2cuda_f64_index_of(const double* data, int count, double value)
        {
            for (int c2c_k = 0; c2c_k < count; c2c_k++) if (isnan(data[c2c_k]) ? isnan(value) : data[c2c_k] == value) return c2c_k;
            return -1;
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_contains(const double* data, int count, double value)
        {
            return csharp2cuda_f64_index_of(data, count, value) >= 0;
        }
        static __device__ __forceinline__ int csharp2cuda_f32_index_of(const float* data, int count, float value)
        {
            for (int c2c_k = 0; c2c_k < count; c2c_k++) if (isnan(data[c2c_k]) ? isnan(value) : data[c2c_k] == value) return c2c_k;
            return -1;
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_contains(const float* data, int count, float value)
        {
            return csharp2cuda_f32_index_of(data, count, value) >= 0;
        }
        """;

    public const string IntHelpers = """
        static __device__ __forceinline__ int csharp2cuda_i32_from_bits(unsigned int bits) { return bits <= 0x7fffffffu ? (int)bits : -1 - (int)(~bits); }
        static __device__ __forceinline__ signed char csharp2cuda_i8_from_bits(unsigned int bits) { unsigned int v = bits & 0xffu; return v <= 0x7fu ? (signed char)v : (signed char)(-1 - (int)((~v) & 0xffu)); }
        static __device__ __forceinline__ short csharp2cuda_i16_from_bits(unsigned int bits) { unsigned int v = bits & 0xffffu; return v <= 0x7fffu ? (short)v : (short)(-1 - (int)((~v) & 0xffffu)); }
        static __device__ __forceinline__ long long csharp2cuda_i64_from_bits(unsigned long long bits) { return bits <= 0x7fffffffffffffffull ? (long long)bits : -1LL - (long long)(~bits); }
        static __device__ __forceinline__ int csharp2cuda_i32_add(int a, int b) { return csharp2cuda_i32_from_bits((unsigned int)a + (unsigned int)b); }
        static __device__ __forceinline__ int csharp2cuda_i32_sub(int a, int b) { return csharp2cuda_i32_from_bits((unsigned int)a - (unsigned int)b); }
        static __device__ __forceinline__ int csharp2cuda_i32_mul(int a, int b) { return csharp2cuda_i32_from_bits((unsigned int)a * (unsigned int)b); }
        static __device__ __forceinline__ int csharp2cuda_i32_neg(int a) { return csharp2cuda_i32_from_bits(0u - (unsigned int)a); }
        static __device__ __forceinline__ int csharp2cuda_i32_shl(int a, int c) { return csharp2cuda_i32_from_bits((unsigned int)a << ((unsigned int)c & 31u)); }
        static __device__ __forceinline__ int csharp2cuda_i32_shr(int a, int c) { unsigned int s = (unsigned int)c & 31u; if (s == 0u) return a; unsigned int b = (unsigned int)a >> s; if (a < 0) b |= ~0u << (32u - s); return csharp2cuda_i32_from_bits(b); }
        static __device__ __forceinline__ int csharp2cuda_i32_ushr(int a, int c) { return csharp2cuda_i32_from_bits((unsigned int)a >> ((unsigned int)c & 31u)); }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shl(unsigned int a, int c) { return a << ((unsigned int)c & 31u); }
        static __device__ __forceinline__ unsigned int csharp2cuda_u32_shr(unsigned int a, int c) { return a >> ((unsigned int)c & 31u); }
        static __device__ __forceinline__ long long csharp2cuda_i64_add(long long a, long long b) { return csharp2cuda_i64_from_bits((unsigned long long)a + (unsigned long long)b); }
        static __device__ __forceinline__ long long csharp2cuda_i64_sub(long long a, long long b) { return csharp2cuda_i64_from_bits((unsigned long long)a - (unsigned long long)b); }
        static __device__ __forceinline__ long long csharp2cuda_i64_mul(long long a, long long b) { return csharp2cuda_i64_from_bits((unsigned long long)a * (unsigned long long)b); }
        static __device__ __forceinline__ long long csharp2cuda_i64_neg(long long a) { return csharp2cuda_i64_from_bits(0ull - (unsigned long long)a); }
        static __device__ __forceinline__ long long csharp2cuda_i64_shl(long long a, int c) { return csharp2cuda_i64_from_bits((unsigned long long)a << ((unsigned int)c & 63u)); }
        static __device__ __forceinline__ long long csharp2cuda_i64_shr(long long a, int c) { unsigned int s = (unsigned int)c & 63u; if (s == 0u) return a; unsigned long long b = (unsigned long long)a >> s; if (a < 0LL) b |= ~0ull << (64u - s); return csharp2cuda_i64_from_bits(b); }
        static __device__ __forceinline__ long long csharp2cuda_i64_ushr(long long a, int c) { return csharp2cuda_i64_from_bits((unsigned long long)a >> ((unsigned int)c & 63u)); }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shl(unsigned long long a, int c) { return a << ((unsigned int)c & 63u); }
        static __device__ __forceinline__ unsigned long long csharp2cuda_u64_shr(unsigned long long a, int c) { return a >> ((unsigned int)c & 63u); }
        static __device__ __forceinline__ int csharp2cuda_i32_pre_inc(int& target) { return target = csharp2cuda_i32_add(target, 1); }
        static __device__ __forceinline__ int csharp2cuda_i32_post_inc(int& target) { int old = target; target = csharp2cuda_i32_add(target, 1); return old; }
        static __device__ __forceinline__ int csharp2cuda_i32_pre_dec(int& target) { return target = csharp2cuda_i32_sub(target, 1); }
        static __device__ __forceinline__ int csharp2cuda_i32_post_dec(int& target) { int old = target; target = csharp2cuda_i32_sub(target, 1); return old; }
        static __device__ __forceinline__ int csharp2cuda_i32_add_assign(int& target, int value) { return target = csharp2cuda_i32_add(target, value); }
        static __device__ __forceinline__ long long csharp2cuda_i64_pre_inc(long long& target) { return target = csharp2cuda_i64_add(target, 1LL); }
        static __device__ __forceinline__ long long csharp2cuda_i64_post_inc(long long& target) { long long old = target; target = csharp2cuda_i64_add(target, 1LL); return old; }
        static __device__ __forceinline__ long long csharp2cuda_i64_pre_dec(long long& target) { return target = csharp2cuda_i64_sub(target, 1LL); }
        static __device__ __forceinline__ long long csharp2cuda_i64_post_dec(long long& target) { long long old = target; target = csharp2cuda_i64_sub(target, 1LL); return old; }
        static __device__ __forceinline__ long long csharp2cuda_i64_add_assign(long long& target, long long value) { return target = csharp2cuda_i64_add(target, value); }
        """;

    public const string FloatToIntHelpers = """
        static __device__ __forceinline__ int csharp2cuda_f64_to_i32(double value) { if (isnan(value)) return 0; if (value >= 2147483648.0) return 2147483647; if (value <= -2147483648.0) return (-2147483647 - 1); return (int)value; }
        static __device__ __forceinline__ unsigned int csharp2cuda_f64_to_u32(double value) { if (isnan(value) || value <= 0.0) return 0u; if (value >= 4294967296.0) return 0xffffffffu; return (unsigned int)value; }
        static __device__ __forceinline__ long long csharp2cuda_f64_to_i64(double value) { if (isnan(value)) return 0LL; if (value >= 9223372036854775808.0) return 9223372036854775807LL; if (value <= -9223372036854775808.0) return (-9223372036854775807LL - 1LL); return (long long)value; }
        static __device__ __forceinline__ unsigned long long csharp2cuda_f64_to_u64(double value) { if (isnan(value) || value <= 0.0) return 0ull; if (value >= 18446744073709551616.0) return 0xffffffffffffffffull; return (unsigned long long)value; }
        static __device__ __forceinline__ signed char csharp2cuda_f64_to_i8(double value) { return csharp2cuda_i8_from_bits((unsigned int)csharp2cuda_f64_to_i32(value)); }
        static __device__ __forceinline__ unsigned char csharp2cuda_f64_to_u8(double value) { return (unsigned char)csharp2cuda_f64_to_i32(value); }
        static __device__ __forceinline__ short csharp2cuda_f64_to_i16(double value) { return csharp2cuda_i16_from_bits((unsigned int)csharp2cuda_f64_to_i32(value)); }
        static __device__ __forceinline__ unsigned short csharp2cuda_f64_to_u16(double value) { return (unsigned short)csharp2cuda_f64_to_i32(value); }
        static __device__ __forceinline__ int csharp2cuda_f32_to_i32(float value) { if (isnan(value)) return 0; if (value >= 2147483648.0f) return 2147483647; if (value <= -2147483648.0f) return (-2147483647 - 1); return (int)value; }
        static __device__ __forceinline__ unsigned int csharp2cuda_f32_to_u32(float value) { if (isnan(value) || value <= 0.0f) return 0u; if (value >= 4294967296.0f) return 0xffffffffu; return (unsigned int)value; }
        static __device__ __forceinline__ long long csharp2cuda_f32_to_i64(float value) { if (isnan(value)) return 0LL; if (value >= 9223372036854775808.0f) return 9223372036854775807LL; if (value <= -9223372036854775808.0f) return (-9223372036854775807LL - 1LL); return (long long)value; }
        static __device__ __forceinline__ unsigned long long csharp2cuda_f32_to_u64(float value) { if (isnan(value) || value <= 0.0f) return 0ull; if (value >= 18446744073709551616.0f) return 0xffffffffffffffffull; return (unsigned long long)value; }
        static __device__ __forceinline__ signed char csharp2cuda_f32_to_i8(float value) { return csharp2cuda_i8_from_bits((unsigned int)csharp2cuda_f32_to_i32(value)); }
        static __device__ __forceinline__ unsigned char csharp2cuda_f32_to_u8(float value) { return (unsigned char)csharp2cuda_f32_to_i32(value); }
        static __device__ __forceinline__ short csharp2cuda_f32_to_i16(float value) { return csharp2cuda_i16_from_bits((unsigned int)csharp2cuda_f32_to_i32(value)); }
        static __device__ __forceinline__ unsigned short csharp2cuda_f32_to_u16(float value) { return (unsigned short)csharp2cuda_f32_to_i32(value); }
        """;

    public const string FloatCompareHelpers = """
        static __device__ __forceinline__ bool csharp2cuda_f64_is_negative(double value) { return __double_as_longlong(value) < 0ll; }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_negative(float value) { return __float_as_int(value) < 0; }
        static __device__ __forceinline__ bool csharp2cuda_f64_equals(double left, double right) { return isnan(left) ? isnan(right) : (left == right); }
        static __device__ __forceinline__ bool csharp2cuda_f32_equals(float left, float right) { return isnan(left) ? isnan(right) : (left == right); }
        static __device__ __forceinline__ int csharp2cuda_f64_compare_to(double left, double right) { if (isnan(left)) return isnan(right) ? 0 : -1; if (isnan(right)) return 1; return left < right ? -1 : (left > right ? 1 : 0); }
        static __device__ __forceinline__ int csharp2cuda_f32_compare_to(float left, float right) { if (isnan(left)) return isnan(right) ? 0 : -1; if (isnan(right)) return 1; return left < right ? -1 : (left > right ? 1 : 0); }
        """;

    public const string NullableEqualsHelper = """
        template <typename T> static __device__ __forceinline__ bool csharp2cuda_nullable_equals(csharp2cuda_nullable<T> left, csharp2cuda_nullable<T> right) { return left.has_value == right.has_value && (!left.has_value || left.value == right.value); }
        """;
}
