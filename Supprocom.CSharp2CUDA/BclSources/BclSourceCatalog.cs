using System.Diagnostics.CodeAnalysis;
using System.Text;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.BclSources;

internal static class BclSourceCatalog
{
    internal enum BclResolutionKind
    {
        None,
        ExactCudaHelper,
        TranspiledBclHelper,
        RefusedNonBitExact
    }

    internal enum BclHelperGroup
    {
        None,
        DefaultComparer,
        ArraySort,
        ArraySearch,
        ArrayMutation,
        ArrayResize,
        FloatPredicates,
        FloatBitOps,
        FloatScaleB,
        FloatILogB,
        FloatMagnitude,
        BitOperations,
        MathInteger
    }

    internal sealed record BclMethodEntry(
        string ContainingType,
        string MethodName,
        BclResolutionKind ResolutionKind,
        BclHelperGroup HelperGroup,
        string CudaHelperName,
        bool RequiresMitNotice = false,
        bool RequiresMemoryArena = false,
        bool UsesError = false,
        string RefusalReason = "",
        string RefusalSuggestion = "");

    private static readonly string[] NonBitExactMathMethods =
    [
        "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atan2", "Atanh",
        "Cbrt", "Cos", "Cosh", "Exp", "Log", "Log10", "Log2",
        "Pow", "Sin", "Sinh", "Tan", "Tanh"
    ];

    private static readonly BclHelperGroup[] CanonicalGroupOrder =
    [
        BclHelperGroup.DefaultComparer,
        BclHelperGroup.ArraySort,
        BclHelperGroup.ArraySearch,
        BclHelperGroup.ArrayMutation,
        BclHelperGroup.ArrayResize,
        BclHelperGroup.FloatPredicates,
        BclHelperGroup.FloatBitOps,
        BclHelperGroup.FloatScaleB,
        BclHelperGroup.FloatILogB,
        BclHelperGroup.FloatMagnitude,
        BclHelperGroup.BitOperations,
        BclHelperGroup.MathInteger
    ];

    private static readonly HashSet<string> HardwareAccelerationIsSupportedTypes = new(StringComparer.Ordinal)
    {
        "System.Runtime.Intrinsics.X86.X86Base",
        "System.Runtime.Intrinsics.X86.X86Base.X64",
        "System.Runtime.Intrinsics.X86.Sse",
        "System.Runtime.Intrinsics.X86.Sse.X64",
        "System.Runtime.Intrinsics.X86.Sse2",
        "System.Runtime.Intrinsics.X86.Sse2.X64",
        "System.Runtime.Intrinsics.X86.Sse3",
        "System.Runtime.Intrinsics.X86.Ssse3",
        "System.Runtime.Intrinsics.X86.Sse41",
        "System.Runtime.Intrinsics.X86.Sse41.X64",
        "System.Runtime.Intrinsics.X86.Sse42",
        "System.Runtime.Intrinsics.X86.Sse42.X64",
        "System.Runtime.Intrinsics.X86.Avx",
        "System.Runtime.Intrinsics.X86.Avx.X64",
        "System.Runtime.Intrinsics.X86.Avx2",
        "System.Runtime.Intrinsics.X86.Avx2.X64",
        "System.Runtime.Intrinsics.X86.Avx512F",
        "System.Runtime.Intrinsics.X86.Avx512F.X64",
        "System.Runtime.Intrinsics.X86.Avx512BW",
        "System.Runtime.Intrinsics.X86.Avx512CD",
        "System.Runtime.Intrinsics.X86.Avx512DQ",
        "System.Runtime.Intrinsics.X86.Avx512Vbmi",
        "System.Runtime.Intrinsics.X86.Fma",
        "System.Runtime.Intrinsics.X86.Fma.X64",
        "System.Runtime.Intrinsics.X86.Bmi1",
        "System.Runtime.Intrinsics.X86.Bmi1.X64",
        "System.Runtime.Intrinsics.X86.Bmi2",
        "System.Runtime.Intrinsics.X86.Bmi2.X64",
        "System.Runtime.Intrinsics.X86.Lzcnt",
        "System.Runtime.Intrinsics.X86.Lzcnt.X64",
        "System.Runtime.Intrinsics.X86.Popcnt",
        "System.Runtime.Intrinsics.X86.Popcnt.X64",
        "System.Runtime.Intrinsics.X86.Pclmulqdq",
        "System.Runtime.Intrinsics.X86.Aes",
        "System.Runtime.Intrinsics.X86.X86Serialize",
        "System.Runtime.Intrinsics.Arm.ArmBase",
        "System.Runtime.Intrinsics.Arm.ArmBase.Arm64",
        "System.Runtime.Intrinsics.Arm.AdvSimd",
        "System.Runtime.Intrinsics.Arm.AdvSimd.Arm64",
        "System.Runtime.Intrinsics.Arm.Aes",
        "System.Runtime.Intrinsics.Arm.Crc32",
        "System.Runtime.Intrinsics.Arm.Crc32.Arm64",
        "System.Runtime.Intrinsics.Arm.Dp",
        "System.Runtime.Intrinsics.Arm.Rdm",
        "System.Runtime.Intrinsics.Arm.Rdm.Arm64",
        "System.Runtime.Intrinsics.Arm.Sha1",
        "System.Runtime.Intrinsics.Arm.Sha256",
        "System.Runtime.Intrinsics.Arm.Sve",
        "System.Runtime.Intrinsics.Wasm.PackedSimd"
    };

    private static readonly HashSet<string> HardwareAcceleratedVectorTypes = new(StringComparer.Ordinal)
    {
        "System.Numerics.Vector",
        "System.Runtime.Intrinsics.Vector64",
        "System.Runtime.Intrinsics.Vector128",
        "System.Runtime.Intrinsics.Vector256",
        "System.Runtime.Intrinsics.Vector512"
    };

    private static readonly Dictionary<string, BclMethodEntry> Entries = BuildCatalog();

    public const string DefaultComparerHelper = """
        template <typename T>
        struct csharp2cuda_default_comparer
        {
            static __device__ __forceinline__ int compare(T a, T b)
            {
                return a < b ? -1 : (a > b ? 1 : 0);
            }
            static __device__ __forceinline__ bool equals(T a, T b)
            {
                return a == b;
            }
        };
        template <>
        struct csharp2cuda_default_comparer<double>
        {
            static __device__ __forceinline__ int compare(double a, double b)
            {
                if (isnan(a)) return isnan(b) ? 0 : -1;
                if (isnan(b)) return 1;
                return a < b ? -1 : (a > b ? 1 : 0);
            }
            static __device__ __forceinline__ bool equals(double a, double b)
            {
                return isnan(a) ? isnan(b) : (a == b);
            }
        };
        template <>
        struct csharp2cuda_default_comparer<float>
        {
            static __device__ __forceinline__ int compare(float a, float b)
            {
                if (isnan(a)) return isnan(b) ? 0 : -1;
                if (isnan(b)) return 1;
                return a < b ? -1 : (a > b ? 1 : 0);
            }
            static __device__ __forceinline__ bool equals(float a, float b)
            {
                return isnan(a) ? isnan(b) : (a == b);
            }
        };
        """;

    public const string ArraySortHelper = """
        static __device__ __forceinline__ int csharp2cuda_array_log2_u32(unsigned int value)
        {
            return 31 - __clz((int)(value | 1u));
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_swap(T* keys, int i, int j)
        {
            T tmp = keys[i];
            keys[i] = keys[j];
            keys[j] = tmp;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_swap_if_greater(T* keys, int i, int j)
        {
            if (csharp2cuda_default_comparer<T>::compare(keys[i], keys[j]) > 0)
            {
                csharp2cuda_array_swap(keys, i, j);
            }
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_insertion_sort(T* keys, int length)
        {
            for (int i = 0; i < length - 1; i++)
            {
                T t = keys[i + 1];
                int j = i;
                while (j >= 0 && csharp2cuda_default_comparer<T>::compare(t, keys[j]) < 0)
                {
                    keys[j + 1] = keys[j];
                    j--;
                }
                keys[j + 1] = t;
            }
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_down_heap(T* keys, int i, int n)
        {
            T d = keys[i - 1];
            while (i <= (n >> 1))
            {
                int child = 2 * i;
                if (child < n && csharp2cuda_default_comparer<T>::compare(keys[child - 1], keys[child]) < 0)
                {
                    child++;
                }
                if (!(csharp2cuda_default_comparer<T>::compare(d, keys[child - 1]) < 0))
                {
                    break;
                }
                keys[i - 1] = keys[child - 1];
                i = child;
            }
            keys[i - 1] = d;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_heap_sort(T* keys, int length)
        {
            for (int i = length >> 1; i >= 1; i--)
            {
                csharp2cuda_array_down_heap(keys, i, length);
            }
            for (int i = length; i > 1; i--)
            {
                csharp2cuda_array_swap(keys, 0, i - 1);
                csharp2cuda_array_down_heap(keys, 1, i - 1);
            }
        }
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_array_pick_pivot_and_partition(T* keys, int length)
        {
            int hi = length - 1;
            int middle = hi >> 1;
            csharp2cuda_array_swap_if_greater(keys, 0, middle);
            csharp2cuda_array_swap_if_greater(keys, 0, hi);
            csharp2cuda_array_swap_if_greater(keys, middle, hi);
            T pivot = keys[middle];
            csharp2cuda_array_swap(keys, middle, hi - 1);
            int left = 0;
            int right = hi - 1;
            while (left < right)
            {
                while (csharp2cuda_default_comparer<T>::compare(keys[++left], pivot) < 0) { }
                while (csharp2cuda_default_comparer<T>::compare(pivot, keys[--right]) < 0) { }
                if (left >= right) break;
                csharp2cuda_array_swap(keys, left, right);
            }
            if (left != hi - 1)
            {
                csharp2cuda_array_swap(keys, left, hi - 1);
            }
            return left;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_introsort(T* keys, int length)
        {
            if (length <= 1) return;
            int depth_limit = 2 * (csharp2cuda_array_log2_u32((unsigned int)length) + 1);
            int stack_lo[72];
            int stack_len[72];
            int stack_depth[72];
            int sp = 0;
            stack_lo[sp] = 0;
            stack_len[sp] = length;
            stack_depth[sp] = depth_limit;
            sp++;
            while (sp > 0)
            {
                sp--;
                int lo = stack_lo[sp];
                int partition_size = stack_len[sp];
                int depth = stack_depth[sp];
                while (partition_size > 1)
                {
                    T* slice = keys + lo;
                    if (partition_size <= 16)
                    {
                        if (partition_size == 2)
                        {
                            csharp2cuda_array_swap_if_greater(slice, 0, 1);
                        }
                        else if (partition_size == 3)
                        {
                            csharp2cuda_array_swap_if_greater(slice, 0, 1);
                            csharp2cuda_array_swap_if_greater(slice, 0, 2);
                            csharp2cuda_array_swap_if_greater(slice, 1, 2);
                        }
                        else
                        {
                            csharp2cuda_array_insertion_sort(slice, partition_size);
                        }
                        break;
                    }
                    if (depth == 0)
                    {
                        csharp2cuda_array_heap_sort(slice, partition_size);
                        break;
                    }
                    depth--;
                    int p = csharp2cuda_array_pick_pivot_and_partition(slice, partition_size);
                    int right_len = partition_size - (p + 1);
                    if (right_len > 1)
                    {
                        stack_lo[sp] = lo + p + 1;
                        stack_len[sp] = right_len;
                        stack_depth[sp] = depth;
                        sp++;
                    }
                    partition_size = p;
                }
            }
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_sort(T* keys, int total_length, int index, int length, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (keys == nullptr) { csharp2cuda_throw(error, null_code); return; }
            if (index < 0 || length < 0 || index > total_length || length > total_length - index)
            {
                csharp2cuda_throw(error, range_code);
                return;
            }
            csharp2cuda_array_introsort(keys + index, length);
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_sort(T* keys, int total_length, csharp2cuda_error* error, int null_code)
        {
            if (keys == nullptr) { csharp2cuda_throw(error, null_code); return; }
            csharp2cuda_array_introsort(keys, total_length);
        }
        """;

    public const string ArraySearchHelper = """
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_array_binary_search(const T* array, int total_length, int index, int length, T value, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return -1; }
            if (index < 0 || length < 0 || index > total_length || length > total_length - index)
            {
                csharp2cuda_throw(error, range_code);
                return -1;
            }
            int lo = index;
            int hi = index + length - 1;
            while (lo <= hi)
            {
                int i = lo + ((hi - lo) >> 1);
                int c = csharp2cuda_default_comparer<T>::compare(array[i], value);
                if (c == 0) return i;
                if (c < 0) lo = i + 1;
                else hi = i - 1;
            }
            return ~lo;
        }
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_array_binary_search(const T* array, int total_length, T value, csharp2cuda_error* error, int null_code)
        {
            return csharp2cuda_array_binary_search(array, total_length, 0, total_length, value, error, null_code, null_code);
        }
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_array_index_of(const T* array, int total_length, T value, int start_index, int count, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return -1; }
            if (start_index < 0 || count < 0 || start_index > total_length || count > total_length - start_index)
            {
                csharp2cuda_throw(error, range_code);
                return -1;
            }
            int end = start_index + count;
            for (int i = start_index; i < end; i++)
            {
                if (csharp2cuda_default_comparer<T>::equals(array[i], value)) return i;
            }
            return -1;
        }
        template <typename T>
        static __device__ __forceinline__ int csharp2cuda_array_last_index_of(const T* array, int total_length, T value, int start_index, int count, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return -1; }
            if (total_length == 0)
            {
                if (start_index != -1 && start_index != 0) { csharp2cuda_throw(error, range_code); return -1; }
                if (count != 0) { csharp2cuda_throw(error, range_code); return -1; }
                return -1;
            }
            if (start_index < 0 || start_index >= total_length || count < 0 || count - 1 > start_index)
            {
                csharp2cuda_throw(error, range_code);
                return -1;
            }
            int end = start_index - count + 1;
            for (int i = start_index; i >= end; i--)
            {
                if (csharp2cuda_default_comparer<T>::equals(array[i], value)) return i;
            }
            return -1;
        }
        template <typename T, typename Pred>
        static __device__ __forceinline__ int csharp2cuda_array_find_index(const T* array, int total_length, int start_index, int count, Pred match, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return -1; }
            if (start_index < 0 || count < 0 || start_index > total_length || count > total_length - start_index)
            {
                csharp2cuda_throw(error, range_code);
                return -1;
            }
            int end = start_index + count;
            for (int i = start_index; i < end; i++)
            {
                if (match(array[i])) return i;
            }
            return -1;
        }
        template <typename T, typename Pred>
        static __device__ __forceinline__ bool csharp2cuda_array_exists(const T* array, int total_length, Pred match, csharp2cuda_error* error, int null_code)
        {
            return csharp2cuda_array_find_index(array, total_length, 0, total_length, match, error, null_code, null_code) >= 0;
        }
        """;

    public const string ArrayMutationHelper = """
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_reverse(T* array, int total_length, int index, int length, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return; }
            if (index < 0 || length < 0 || index > total_length || length > total_length - index)
            {
                csharp2cuda_throw(error, range_code);
                return;
            }
            int i = index;
            int j = index + length - 1;
            while (i < j)
            {
                T tmp = array[i];
                array[i] = array[j];
                array[j] = tmp;
                i++;
                j--;
            }
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_copy(const T* source, int source_length, int source_index, T* dest, int dest_length, int dest_index, int length, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (source == nullptr || dest == nullptr) { csharp2cuda_throw(error, null_code); return; }
            if (source_index < 0 || dest_index < 0 || length < 0 || source_index > source_length || dest_index > dest_length || length > source_length - source_index || length > dest_length - dest_index)
            {
                csharp2cuda_throw(error, range_code);
                return;
            }
            if (source == dest && source_index < dest_index)
            {
                for (int i = length - 1; i >= 0; i--) dest[dest_index + i] = source[source_index + i];
            }
            else
            {
                for (int i = 0; i < length; i++) dest[dest_index + i] = source[source_index + i];
            }
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_fill(T* array, int total_length, T value, int start_index, int count, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return; }
            if (start_index < 0 || count < 0 || start_index > total_length || count > total_length - start_index)
            {
                csharp2cuda_throw(error, range_code);
                return;
            }
            int end = start_index + count;
            for (int i = start_index; i < end; i++) array[i] = value;
        }
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_clear(T* array, int total_length, int index, int length, csharp2cuda_error* error, int null_code, int range_code)
        {
            if (array == nullptr) { csharp2cuda_throw(error, null_code); return; }
            if (index < 0 || length < 0 || index > total_length || length > total_length - index)
            {
                csharp2cuda_throw(error, range_code);
                return;
            }
            int end = index + length;
            for (int i = index; i < end; i++) array[i] = {};
        }
        """;

    public const string ArrayResizeHelper = """
        static __device__ alignas(16) unsigned char csharp2cuda_empty_array_sentinel[16];
        template <typename T>
        static __device__ __forceinline__ void csharp2cuda_array_resize(T** array, int* length, int new_size, char* memory, long long memory_length, unsigned long long* memory_used, csharp2cuda_error* error, int neg_code, int oom_code)
        {
            if (new_size < 0) { csharp2cuda_throw(error, neg_code); return; }
            T* old_array = *array;
            int old_length = old_array == nullptr ? 0 : *length;
            if (old_array != nullptr && old_length == new_size) return;
            if (new_size == 0)
            {
                *array = (T*)csharp2cuda_empty_array_sentinel;
                *length = 0;
                return;
            }
            T* next = csharp2cuda_new<T>(memory, memory_length, memory_used, new_size, error, oom_code);
            if (next == nullptr) return;
            int copy_count = old_length < new_size ? old_length : new_size;
            for (int i = 0; i < copy_count; i++) next[i] = old_array[i];
            *array = next;
            *length = new_size;
        }
        """;

    public const string FloatPredicatesHelper = """
        static __device__ __forceinline__ bool csharp2cuda_f64_is_nan(double x) { return isnan(x); }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_nan(float x) { return isnan(x); }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_infinity(double x) { return isinf(x); }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_infinity(float x) { return isinf(x); }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_positive_infinity(double x) { return (unsigned long long)__double_as_longlong(x) == 0x7FF0000000000000ull; }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_positive_infinity(float x) { return (unsigned int)__float_as_int(x) == 0x7F800000u; }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_negative_infinity(double x) { return (unsigned long long)__double_as_longlong(x) == 0xFFF0000000000000ull; }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_negative_infinity(float x) { return (unsigned int)__float_as_int(x) == 0xFF800000u; }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_finite(double x) { return ((unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull) < 0x7FF0000000000000ull; }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_finite(float x) { return ((unsigned int)__float_as_int(x) & 0x7FFFFFFFu) < 0x7F800000u; }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_normal(double x)
        {
            unsigned long long bits = (unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull;
            return (bits - 0x0010000000000000ull) < (0x7FF0000000000000ull - 0x0010000000000000ull);
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_normal(float x)
        {
            unsigned int bits = (unsigned int)__float_as_int(x) & 0x7FFFFFFFu;
            return (bits - 0x00800000u) < (0x7F800000u - 0x00800000u);
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_subnormal(double x)
        {
            unsigned long long bits = (unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull;
            return bits != 0ull && bits < 0x0010000000000000ull;
        }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_subnormal(float x)
        {
            unsigned int bits = (unsigned int)__float_as_int(x) & 0x7FFFFFFFu;
            return bits != 0u && bits < 0x00800000u;
        }
        static __device__ __forceinline__ bool csharp2cuda_f64_is_negative_bit(double x) { return __double_as_longlong(x) < 0ll; }
        static __device__ __forceinline__ bool csharp2cuda_f32_is_negative_bit(float x) { return __float_as_int(x) < 0; }
        """;

    public const string FloatBitOpsHelper = """
        static __device__ __forceinline__ double csharp2cuda_f64_copysign(double x, double y)
        {
            unsigned long long xb = (unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull;
            unsigned long long yb = (unsigned long long)__double_as_longlong(y) & 0x8000000000000000ull;
            return __longlong_as_double((long long)(xb | yb));
        }
        static __device__ __forceinline__ float csharp2cuda_f32_copysign(float x, float y)
        {
            unsigned int xb = (unsigned int)__float_as_int(x) & 0x7FFFFFFFu;
            unsigned int yb = (unsigned int)__float_as_int(y) & 0x80000000u;
            return __int_as_float((int)(xb | yb));
        }
        static __device__ __forceinline__ double csharp2cuda_f64_bit_increment(double x)
        {
            unsigned long long ubits = (unsigned long long)__double_as_longlong(x);
            if ((ubits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull)
            {
                return ubits == 0xFFF0000000000000ull ? __longlong_as_double((long long)0xFFEFFFFFFFFFFFFFull) : x;
            }
            if (ubits == 0x8000000000000000ull) return __longlong_as_double(1ll);
            ubits = (ubits & 0x8000000000000000ull) != 0ull ? (ubits - 1ull) : (ubits + 1ull);
            return __longlong_as_double((long long)ubits);
        }
        static __device__ __forceinline__ float csharp2cuda_f32_bit_increment(float x)
        {
            unsigned int ubits = (unsigned int)__float_as_int(x);
            if ((ubits & 0x7F800000u) == 0x7F800000u)
            {
                return ubits == 0xFF800000u ? __int_as_float((int)0xFF7FFFFFu) : x;
            }
            if (ubits == 0x80000000u) return __int_as_float(1);
            ubits = (ubits & 0x80000000u) != 0u ? (ubits - 1u) : (ubits + 1u);
            return __int_as_float((int)ubits);
        }
        static __device__ __forceinline__ double csharp2cuda_f64_bit_decrement(double x)
        {
            unsigned long long ubits = (unsigned long long)__double_as_longlong(x);
            if ((ubits & 0x7FF0000000000000ull) == 0x7FF0000000000000ull)
            {
                return ubits == 0x7FF0000000000000ull ? __longlong_as_double((long long)0x7FEFFFFFFFFFFFFFull) : x;
            }
            if (ubits == 0ull) return __longlong_as_double((long long)0x8000000000000001ull);
            ubits = (ubits & 0x8000000000000000ull) != 0ull ? (ubits + 1ull) : (ubits - 1ull);
            return __longlong_as_double((long long)ubits);
        }
        static __device__ __forceinline__ float csharp2cuda_f32_bit_decrement(float x)
        {
            unsigned int ubits = (unsigned int)__float_as_int(x);
            if ((ubits & 0x7F800000u) == 0x7F800000u)
            {
                return ubits == 0x7F800000u ? __int_as_float((int)0x7F7FFFFFu) : x;
            }
            if (ubits == 0u) return __int_as_float((int)0x80000001u);
            ubits = (ubits & 0x80000000u) != 0u ? (ubits + 1u) : (ubits - 1u);
            return __int_as_float((int)ubits);
        }
        """;

    public const string FloatScaleBHelper = """
        static __device__ __forceinline__ double csharp2cuda_f64_scale_b(double x, int n)
        {
            const double c1 = 8.98846567431158e+307;
            const double c2 = 2.2250738585072014e-308;
            const double c3 = 9007199254740992.0;
            double y = x;
            if (n > 1023)
            {
                y = __dmul_rn(y, c1);
                n -= 1023;
                if (n > 1023)
                {
                    y = __dmul_rn(y, c1);
                    n -= 1023;
                    if (n > 1023) n = 1023;
                }
            }
            else if (n < -1022)
            {
                y = __dmul_rn(y, __dmul_rn(c2, c3));
                n += 1022 - 53;
                if (n < -1022)
                {
                    y = __dmul_rn(y, __dmul_rn(c2, c3));
                    n += 1022 - 53;
                    if (n < -1022) n = -1022;
                }
            }
            double u = __longlong_as_double((long long)(0x3FF + n) << 52);
            return __dmul_rn(y, u);
        }
        static __device__ __forceinline__ float csharp2cuda_f32_scale_b(float x, int n)
        {
            const float c1 = 1.7014118e+38f;
            const float c2 = 1.1754944e-38f;
            const float c3 = 16777216.0f;
            float y = x;
            if (n > 127)
            {
                y = __fmul_rn(y, c1);
                n -= 127;
                if (n > 127)
                {
                    y = __fmul_rn(y, c1);
                    n -= 127;
                    if (n > 127) n = 127;
                }
            }
            else if (n < -126)
            {
                y = __fmul_rn(y, __fmul_rn(c2, c3));
                n += 126 - 24;
                if (n < -126)
                {
                    y = __fmul_rn(y, __fmul_rn(c2, c3));
                    n += 126 - 24;
                    if (n < -126) n = -126;
                }
            }
            float u = __int_as_float((0x7F + n) << 23);
            return __fmul_rn(y, u);
        }
        """;

    public const string FloatILogBHelper = """
        static __device__ __forceinline__ int csharp2cuda_f64_ilogb(double x)
        {
            unsigned long long abs_bits = (unsigned long long)__double_as_longlong(x) & 0x7FFFFFFFFFFFFFFFull;
            if ((abs_bits - 0x0010000000000000ull) >= (0x7FF0000000000000ull - 0x0010000000000000ull))
            {
                if (abs_bits == 0ull) return (-2147483647 - 1);
                if (abs_bits >= 0x7FF0000000000000ull) return 2147483647;
                return -1022 - (__clzll((long long)(abs_bits & 0x000FFFFFFFFFFFFFull)) - 11);
            }
            return (int)((abs_bits >> 52) & 0x7FFull) - 1023;
        }
        static __device__ __forceinline__ int csharp2cuda_f32_ilogb(float x)
        {
            unsigned int abs_bits = (unsigned int)__float_as_int(x) & 0x7FFFFFFFu;
            if ((abs_bits - 0x00800000u) >= (0x7F800000u - 0x00800000u))
            {
                if (abs_bits == 0u) return (-2147483647 - 1);
                if (abs_bits >= 0x7F800000u) return 2147483647;
                return -126 - (__clz((int)(abs_bits & 0x007FFFFFu)) - 8);
            }
            return (int)((abs_bits >> 23) & 0xFFu) - 127;
        }
        """;

    public const string FloatMagnitudeHelper = """
        static __device__ __forceinline__ double csharp2cuda_f64_max_magnitude(double x, double y)
        {
            double ax = fabs(x);
            double ay = fabs(y);
            if (ax > ay || isnan(ax)) return x;
            if (ax == ay) return __double_as_longlong(x) < 0ll ? y : x;
            return y;
        }
        static __device__ __forceinline__ float csharp2cuda_f32_max_magnitude(float x, float y)
        {
            float ax = fabsf(x);
            float ay = fabsf(y);
            if (ax > ay || isnan(ax)) return x;
            if (ax == ay) return __float_as_int(x) < 0 ? y : x;
            return y;
        }
        static __device__ __forceinline__ double csharp2cuda_f64_min_magnitude(double x, double y)
        {
            double ax = fabs(x);
            double ay = fabs(y);
            if (ax < ay || isnan(ax)) return x;
            if (ax == ay) return __double_as_longlong(x) < 0ll ? x : y;
            return y;
        }
        static __device__ __forceinline__ float csharp2cuda_f32_min_magnitude(float x, float y)
        {
            float ax = fabsf(x);
            float ay = fabsf(y);
            if (ax < ay || isnan(ax)) return x;
            if (ax == ay) return __float_as_int(x) < 0 ? x : y;
            return y;
        }
        """;

    public const string BitOperationsHelper = """
        static __device__ __forceinline__ int csharp2cuda_bitop_popcount(unsigned int value) { return __popc(value); }
        static __device__ __forceinline__ int csharp2cuda_bitop_popcount(unsigned long long value) { return __popcll(value); }
        static __device__ __forceinline__ int csharp2cuda_bitop_lzcnt(unsigned int value) { return __clz((int)value); }
        static __device__ __forceinline__ int csharp2cuda_bitop_lzcnt(unsigned long long value) { return __clzll((long long)value); }
        static __device__ __forceinline__ int csharp2cuda_bitop_tzcnt(unsigned int value) { return value == 0u ? 32 : (__ffs((int)value) - 1); }
        static __device__ __forceinline__ int csharp2cuda_bitop_tzcnt(unsigned long long value) { return value == 0ull ? 64 : (__ffsll((long long)value) - 1); }
        static __device__ __forceinline__ unsigned int csharp2cuda_bitop_rotl(unsigned int value, int offset)
        {
            unsigned int s = (unsigned int)offset & 31u;
            return s == 0u ? value : ((value << s) | (value >> (32u - s)));
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_bitop_rotl(unsigned long long value, int offset)
        {
            unsigned int s = (unsigned int)offset & 63u;
            return s == 0u ? value : ((value << s) | (value >> (64u - s)));
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_bitop_rotr(unsigned int value, int offset)
        {
            unsigned int s = (unsigned int)offset & 31u;
            return s == 0u ? value : ((value >> s) | (value << (32u - s)));
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_bitop_rotr(unsigned long long value, int offset)
        {
            unsigned int s = (unsigned int)offset & 63u;
            return s == 0u ? value : ((value >> s) | (value << (64u - s)));
        }
        static __device__ __forceinline__ int csharp2cuda_bitop_log2(unsigned int value) { return 31 - __clz((int)(value | 1u)); }
        static __device__ __forceinline__ int csharp2cuda_bitop_log2(unsigned long long value) { return 63 - __clzll((long long)(value | 1ull)); }
        static __device__ __forceinline__ bool csharp2cuda_bitop_is_pow2(unsigned int value) { return (value & (value - 1u)) == 0u && value != 0u; }
        static __device__ __forceinline__ bool csharp2cuda_bitop_is_pow2(unsigned long long value) { return (value & (value - 1ull)) == 0ull && value != 0ull; }
        static __device__ __forceinline__ bool csharp2cuda_bitop_is_pow2(int value) { return value > 0 && (((unsigned int)value & ((unsigned int)value - 1u)) == 0u); }
        static __device__ __forceinline__ bool csharp2cuda_bitop_is_pow2(long long value) { return value > 0ll && (((unsigned long long)value & ((unsigned long long)value - 1ull)) == 0ull); }
        static __device__ __forceinline__ unsigned int csharp2cuda_bitop_round_up_pow2(unsigned int value)
        {
            --value;
            value |= value >> 1;
            value |= value >> 2;
            value |= value >> 4;
            value |= value >> 8;
            value |= value >> 16;
            return value + 1u;
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_bitop_round_up_pow2(unsigned long long value)
        {
            --value;
            value |= value >> 1;
            value |= value >> 2;
            value |= value >> 4;
            value |= value >> 8;
            value |= value >> 16;
            value |= value >> 32;
            return value + 1ull;
        }
        """;

    public const string MathIntegerHelper = """
        template <typename T>
        static __device__ __forceinline__ T csharp2cuda_math_clamp(T value, T min_val, T max_val, csharp2cuda_error* error, int arg_code)
        {
            if (min_val > max_val) { csharp2cuda_throw(error, arg_code); return value; }
            if (value < min_val) return min_val;
            if (value > max_val) return max_val;
            return value;
        }
        static __device__ __forceinline__ int csharp2cuda_math_divrem_i32(int a, int b, int* remainder, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0) { csharp2cuda_throw(error, div0_code); *remainder = 0; return 0; }
            if (a == (-2147483647 - 1) && b == -1) { csharp2cuda_throw(error, ovf_code); *remainder = 0; return 0; }
            int q = a / b;
            *remainder = a - (q * b);
            return q;
        }
        static __device__ __forceinline__ unsigned int csharp2cuda_math_divrem_u32(unsigned int a, unsigned int b, unsigned int* remainder, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0u) { csharp2cuda_throw(error, div0_code); *remainder = 0u; return 0u; }
            unsigned int q = a / b;
            *remainder = a - (q * b);
            return q;
        }
        static __device__ __forceinline__ long long csharp2cuda_math_divrem_i64(long long a, long long b, long long* remainder, csharp2cuda_error* error, int div0_code, int ovf_code)
        {
            if (b == 0ll) { csharp2cuda_throw(error, div0_code); *remainder = 0ll; return 0ll; }
            if (a == (-9223372036854775807ll - 1ll) && b == -1ll) { csharp2cuda_throw(error, ovf_code); *remainder = 0ll; return 0ll; }
            long long q = a / b;
            *remainder = a - (q * b);
            return q;
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_math_divrem_u64(unsigned long long a, unsigned long long b, unsigned long long* remainder, csharp2cuda_error* error, int div0_code)
        {
            if (b == 0ull) { csharp2cuda_throw(error, div0_code); *remainder = 0ull; return 0ull; }
            unsigned long long q = a / b;
            *remainder = a - (q * b);
            return q;
        }
        static __device__ __forceinline__ long long csharp2cuda_math_bigmul_i32(int a, int b)
        {
            return (long long)a * (long long)b;
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_math_bigmul_u64(unsigned long long a, unsigned long long b, unsigned long long* low)
        {
            *low = a * b;
            return __umul64hi(a, b);
        }
        static __device__ __forceinline__ long long csharp2cuda_math_bigmul_i64(long long a, long long b, long long* low)
        {
            *low = (long long)((unsigned long long)a * (unsigned long long)b);
            return __mul64hi(a, b);
        }
        """;

    public static bool TryResolve(
        string containingType,
        string methodName,
        [NotNullWhen(true)] out BclMethodEntry? entry)
    {
        ArgumentNullException.ThrowIfNull(containingType);
        ArgumentNullException.ThrowIfNull(methodName);
        return Entries.TryGetValue(MakeKey(containingType, methodName), out entry);
    }

    public static bool TryResolve(
        IMethodSymbol method,
        [NotNullWhen(true)] out BclMethodEntry? entry)
    {
        ArgumentNullException.ThrowIfNull(method);
        var typeName = FormatContainingType(method.ContainingType);
        if (typeName.Length == 0)
        {
            entry = null;
            return false;
        }

        return TryResolve(typeName, method.Name, out entry);
    }

    public static bool IsRefusedNonBitExactMath(string containingType, string methodName)
    {
        return TryResolve(containingType, methodName, out var entry) &&
               entry.ResolutionKind == BclResolutionKind.RefusedNonBitExact;
    }

    public static bool IsRefusedNonBitExactMath(IMethodSymbol method)
    {
        return TryResolve(method, out var entry) &&
               entry.ResolutionKind == BclResolutionKind.RefusedNonBitExact;
    }

    public static bool TryFoldHardwareAccelerationQuery(
        string containingType,
        string memberName,
        out bool constantValue)
    {
        ArgumentNullException.ThrowIfNull(containingType);
        ArgumentNullException.ThrowIfNull(memberName);

        if (string.Equals(memberName, "IsHardwareAccelerated", StringComparison.Ordinal) &&
            HardwareAcceleratedVectorTypes.Contains(containingType))
        {
            constantValue = false;
            return true;
        }

        if (string.Equals(memberName, "IsSupported", StringComparison.Ordinal) &&
            HardwareAccelerationIsSupportedTypes.Contains(containingType))
        {
            constantValue = false;
            return true;
        }

        constantValue = false;
        return false;
    }

    public static bool TryFoldHardwareAccelerationQuery(
        ISymbol memberSymbol,
        out bool constantValue)
    {
        ArgumentNullException.ThrowIfNull(memberSymbol);
        var typeName = FormatContainingType(memberSymbol.ContainingType);
        if (typeName.Length == 0)
        {
            constantValue = false;
            return false;
        }

        return TryFoldHardwareAccelerationQuery(typeName, memberSymbol.Name, out constantValue);
    }

    public static string GetCudaHelperSource(BclHelperGroup group) => group switch
    {
        BclHelperGroup.DefaultComparer => DefaultComparerHelper,
        BclHelperGroup.ArraySort => ArraySortHelper,
        BclHelperGroup.ArraySearch => ArraySearchHelper,
        BclHelperGroup.ArrayMutation => ArrayMutationHelper,
        BclHelperGroup.ArrayResize => ArrayResizeHelper,
        BclHelperGroup.FloatPredicates => FloatPredicatesHelper,
        BclHelperGroup.FloatBitOps => FloatBitOpsHelper,
        BclHelperGroup.FloatScaleB => FloatScaleBHelper,
        BclHelperGroup.FloatILogB => FloatILogBHelper,
        BclHelperGroup.FloatMagnitude => FloatMagnitudeHelper,
        BclHelperGroup.BitOperations => BitOperationsHelper,
        BclHelperGroup.MathInteger => MathIntegerHelper,
        _ => string.Empty
    };

    public static string GetAllRequiredHelperSources(
        IEnumerable<BclHelperGroup> groups,
        string newLine = "\n")
    {
        ArgumentNullException.ThrowIfNull(groups);
        ArgumentNullException.ThrowIfNull(newLine);

        var requested = CollectEffectiveGroups(groups);
        if (requested.Count == 0)
            return string.Empty;

        var builder = new StringBuilder();
        AppendNoticeIfNeeded(builder, requested, newLine);
        foreach (var group in CanonicalGroupOrder)
        {
            if (!requested.Contains(group))
                continue;
            var source = GetCudaHelperSource(group);
            if (source.Length == 0)
                continue;
            if (builder.Length > 0)
                builder.Append(newLine).Append(newLine);
            builder.Append(DotNetMitLicenseNotice.NormalizeNewLines(source, newLine));
        }

        return builder.ToString();
    }

    private static HashSet<BclHelperGroup> CollectEffectiveGroups(IEnumerable<BclHelperGroup> groups)
    {
        var requested = new HashSet<BclHelperGroup>();
        foreach (var group in groups)
        {
            if (group != BclHelperGroup.None)
                requested.Add(group);
        }

        if (requested.Contains(BclHelperGroup.ArraySort) || requested.Contains(BclHelperGroup.ArraySearch))
            requested.Add(BclHelperGroup.DefaultComparer);
        return requested;
    }

    private static void AppendNoticeIfNeeded(
        StringBuilder builder,
        HashSet<BclHelperGroup> requested,
        string newLine)
    {
        var requiresMit = false;
        foreach (var group in CanonicalGroupOrder)
        {
            if (group != BclHelperGroup.DefaultComparer && requested.Contains(group))
            {
                requiresMit = true;
                break;
            }
        }

        if (!requiresMit)
            return;

        builder.Append(DotNetMitLicenseNotice.FormatCompleteNotice(
            includesScaleB: requested.Contains(BclHelperGroup.FloatScaleB),
            includesILogB: requested.Contains(BclHelperGroup.FloatILogB),
            newLine: newLine));
    }

    private static string FormatContainingType(INamedTypeSymbol? type)
    {
        if (type is null)
            return string.Empty;
        return type.SpecialType switch
        {
            SpecialType.System_Double => "System.Double",
            SpecialType.System_Single => "System.Single",
            SpecialType.System_Array => "System.Array",
            _ => type.OriginalDefinition.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
                .Replace("global::", string.Empty, StringComparison.Ordinal)
        };
    }

    private static string MakeKey(string containingType, string methodName) =>
        $"{containingType}::{methodName}";

    private static Dictionary<string, BclMethodEntry> BuildCatalog()
    {
        var map = new Dictionary<string, BclMethodEntry>(StringComparer.Ordinal);
        RegisterArrayEntries(map);
        RegisterFloatingPointEntries(map, "System.Double", "f64", "fma");
        RegisterFloatingPointEntries(map, "System.Single", "f32", "fmaf");
        RegisterBitOperationsEntries(map);
        RegisterMathEntries(map, "System.Math", "f64", "__dsqrt_rn", "floor", "ceil", "fma");
        RegisterMathEntries(map, "System.MathF", "f32", "__fsqrt_rn", "floorf", "ceilf", "fmaf");
        RegisterRefusedMathEntries(map, "System.Math");
        RegisterRefusedMathEntries(map, "System.MathF");
        return map;
    }

    private static void Add(Dictionary<string, BclMethodEntry> map, BclMethodEntry entry) =>
        map[MakeKey(entry.ContainingType, entry.MethodName)] = entry;

    private static void RegisterArrayEntries(Dictionary<string, BclMethodEntry> map)
    {
        const string t = "System.Array";
        Add(map, new(t, "Sort", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySort, "csharp2cuda_array_sort", true, false, true));
        Add(map, new(t, "BinarySearch", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySearch, "csharp2cuda_array_binary_search", true, false, true));
        Add(map, new(t, "Reverse", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArrayMutation, "csharp2cuda_array_reverse", true, false, true));
        Add(map, new(t, "IndexOf", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySearch, "csharp2cuda_array_index_of", true, false, true));
        Add(map, new(t, "LastIndexOf", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySearch, "csharp2cuda_array_last_index_of", true, false, true));
        Add(map, new(t, "Copy", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArrayMutation, "csharp2cuda_array_copy", true, false, true));
        Add(map, new(t, "Fill", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArrayMutation, "csharp2cuda_array_fill", true, false, true));
        Add(map, new(t, "Clear", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArrayMutation, "csharp2cuda_array_clear", true, false, true));
        Add(map, new(t, "Resize", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArrayResize, "csharp2cuda_array_resize", true, true, true));
        Add(map, new(t, "Exists", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySearch, "csharp2cuda_array_exists", true, false, true));
        Add(map, new(t, "FindIndex", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.ArraySearch, "csharp2cuda_array_find_index", true, false, true));
    }

    private static void RegisterFloatingPointEntries(
        Dictionary<string, BclMethodEntry> map,
        string typeName,
        string prefix,
        string fmaHelper)
    {
        Add(map, new(typeName, "IsNaN", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_nan"));
        Add(map, new(typeName, "IsInfinity", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_infinity"));
        Add(map, new(typeName, "IsPositiveInfinity", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_positive_infinity"));
        Add(map, new(typeName, "IsNegativeInfinity", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_negative_infinity"));
        Add(map, new(typeName, "IsFinite", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_finite"));
        Add(map, new(typeName, "IsNormal", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_normal", true));
        Add(map, new(typeName, "IsSubnormal", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_subnormal", true));
        Add(map, new(typeName, "IsNegative", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatPredicates, $"csharp2cuda_{prefix}_is_negative_bit", true));
        Add(map, new(typeName, "CopySign", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_copysign"));
        Add(map, new(typeName, "ScaleB", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatScaleB, $"csharp2cuda_{prefix}_scale_b", true));
        Add(map, new(typeName, "BitIncrement", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_bit_increment", true));
        Add(map, new(typeName, "BitDecrement", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_bit_decrement", true));
        Add(map, new(typeName, "ILogB", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatILogB, $"csharp2cuda_{prefix}_ilogb", true));
        Add(map, new(typeName, "FusedMultiplyAdd", BclResolutionKind.ExactCudaHelper, BclHelperGroup.None, fmaHelper));
        Add(map, new(typeName, "MaxMagnitude", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatMagnitude, $"csharp2cuda_{prefix}_max_magnitude", true));
        Add(map, new(typeName, "MinMagnitude", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatMagnitude, $"csharp2cuda_{prefix}_min_magnitude", true));
    }

    private static void RegisterBitOperationsEntries(Dictionary<string, BclMethodEntry> map)
    {
        const string t = "System.Numerics.BitOperations";
        Add(map, new(t, "PopCount", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_popcount"));
        Add(map, new(t, "LeadingZeroCount", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_lzcnt"));
        Add(map, new(t, "TrailingZeroCount", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_tzcnt"));
        Add(map, new(t, "RotateLeft", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_rotl"));
        Add(map, new(t, "RotateRight", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_rotr"));
        Add(map, new(t, "Log2", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_log2"));
        Add(map, new(t, "IsPow2", BclResolutionKind.ExactCudaHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_is_pow2"));
        Add(map, new(t, "RoundUpToPowerOf2", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.BitOperations, "csharp2cuda_bitop_round_up_pow2", true));
    }

    private static void RegisterMathEntries(
        Dictionary<string, BclMethodEntry> map,
        string typeName,
        string prefix,
        string sqrtHelper,
        string floorHelper,
        string ceilingHelper,
        string fmaHelper)
    {
        Add(map, new(typeName, "Sqrt", BclResolutionKind.ExactCudaHelper, BclHelperGroup.None, sqrtHelper));
        Add(map, new(typeName, "Floor", BclResolutionKind.ExactCudaHelper, BclHelperGroup.None, floorHelper));
        Add(map, new(typeName, "Ceiling", BclResolutionKind.ExactCudaHelper, BclHelperGroup.None, ceilingHelper));
        Add(map, new(typeName, "FusedMultiplyAdd", BclResolutionKind.ExactCudaHelper, BclHelperGroup.None, fmaHelper));
        Add(map, new(typeName, "CopySign", BclResolutionKind.ExactCudaHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_copysign"));
        Add(map, new(typeName, "BitIncrement", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_bit_increment", true));
        Add(map, new(typeName, "BitDecrement", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatBitOps, $"csharp2cuda_{prefix}_bit_decrement", true));
        Add(map, new(typeName, "ScaleB", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatScaleB, $"csharp2cuda_{prefix}_scale_b", true));
        Add(map, new(typeName, "ILogB", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatILogB, $"csharp2cuda_{prefix}_ilogb", true));
        Add(map, new(typeName, "MaxMagnitude", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatMagnitude, $"csharp2cuda_{prefix}_max_magnitude", true));
        Add(map, new(typeName, "MinMagnitude", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.FloatMagnitude, $"csharp2cuda_{prefix}_min_magnitude", true));
        Add(map, new(typeName, "Clamp", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.MathInteger, "csharp2cuda_math_clamp", true, false, true));
        if (string.Equals(typeName, "System.Math", StringComparison.Ordinal))
        {
            Add(map, new(typeName, "DivRem", BclResolutionKind.TranspiledBclHelper, BclHelperGroup.MathInteger, "csharp2cuda_math_divrem", true, false, true));
            Add(map, new(typeName, "BigMul", BclResolutionKind.ExactCudaHelper, BclHelperGroup.MathInteger, "csharp2cuda_math_bigmul"));
        }
    }

    private static void RegisterRefusedMathEntries(
        Dictionary<string, BclMethodEntry> map,
        string typeName)
    {
        var shortType = string.Equals(typeName, "System.MathF", StringComparison.Ordinal) ? "MathF" : "Math";
        foreach (var name in NonBitExactMathMethods)
        {
            Add(map, new(
                typeName,
                name,
                BclResolutionKind.RefusedNonBitExact,
                BclHelperGroup.None,
                string.Empty,
                RequiresMitNotice: false,
                RequiresMemoryArena: false,
                UsesError: false,
                RefusalReason: $"{shortType}.{name} has no C# source and CUDA's function differs from .NET in the last digits.",
                RefusalSuggestion: "Use Supprocom.CSharp2CUDA.Functions or [CudaExternal] where CUDA's function is wanted."));
        }
    }
}
