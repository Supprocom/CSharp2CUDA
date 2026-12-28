using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.MarkedMethods;

/// <summary>
/// Exact .NET seeded <see cref="System.Random"/> (<c>Net5CompatSeedImpl</c>) CUDA helper
/// source and translation/validation helpers for marked methods.
/// Parameterless <c>new Random()</c> and <c>Random.Shared</c> are refused with <c>CS2CUDA061</c>.
/// </summary>
internal static class MarkedRandomHelper
{
    public const string CudaRandomTypeName = "csharp2cuda_random";

    public const string RandomHelper = """
        // Licensed to the .NET Foundation under one or more agreements.
        // The .NET Foundation licenses this file to you under the MIT license.
        // Adapted from dotnet/runtime System.Random (Net5CompatSeedImpl / CompatPrng) for exact seeded parity.
        struct csharp2cuda_random
        {
            int seed_array[56];
            int inext;
            int inextp;
        };
        static __device__ __forceinline__ csharp2cuda_random csharp2cuda_random_seed(int seed)
        {
            csharp2cuda_random rng = {};
            int subtraction = seed == (-2147483647 - 1) ? 2147483647 : (seed < 0 ? -seed : seed);
            int mj = csharp2cuda_i32_sub(161803398, subtraction);
            rng.seed_array[55] = mj;
            int mk = 1;
            int ii = 0;
            for (int i = 1; i < 55; i++)
            {
                ii += 21;
                if (ii >= 55) ii -= 55;
                rng.seed_array[ii] = mk;
                mk = csharp2cuda_i32_sub(mj, mk);
                if (mk < 0) mk = csharp2cuda_i32_add(mk, 2147483647);
                mj = rng.seed_array[ii];
            }
            for (int k = 1; k < 5; k++)
            {
                for (int i = 1; i < 56; i++)
                {
                    int n = i + 30;
                    if (n >= 55) n -= 55;
                    rng.seed_array[i] = csharp2cuda_i32_sub(rng.seed_array[i], rng.seed_array[1 + n]);
                    if (rng.seed_array[i] < 0) rng.seed_array[i] = csharp2cuda_i32_add(rng.seed_array[i], 2147483647);
                }
            }
            rng.inext = 0;
            rng.inextp = 21;
            return rng;
        }
        static __device__ __forceinline__ int csharp2cuda_random_internal_sample(csharp2cuda_random* rng)
        {
            int loc_inext = rng->inext;
            int loc_inextp = rng->inextp;
            if (++loc_inext >= 56) loc_inext = 1;
            if (++loc_inextp >= 56) loc_inextp = 1;
            int ret_val = csharp2cuda_i32_sub(rng->seed_array[loc_inext], rng->seed_array[loc_inextp]);
            if (ret_val == 2147483647) ret_val--;
            if (ret_val < 0) ret_val = csharp2cuda_i32_add(ret_val, 2147483647);
            rng->seed_array[loc_inext] = ret_val;
            rng->inext = loc_inext;
            rng->inextp = loc_inextp;
            return ret_val;
        }
        static __device__ __forceinline__ double csharp2cuda_random_sample(csharp2cuda_random* rng)
        {
            return __dmul_rn((double)csharp2cuda_random_internal_sample(rng), __longlong_as_double(0x3e00000000200000ULL));
        }
        static __device__ __forceinline__ double csharp2cuda_random_sample_large_range(csharp2cuda_random* rng)
        {
            int result = csharp2cuda_random_internal_sample(rng);
            bool negative = (csharp2cuda_random_internal_sample(rng) % 2) == 0;
            if (negative) result = -result;
            double d = (double)result;
            d = __dadd_rn(d, 2147483646.0);
            d = __ddiv_rn(d, 4294967293.0);
            return d;
        }
        static __device__ __forceinline__ int csharp2cuda_random_next(csharp2cuda_random* rng)
        {
            return csharp2cuda_random_internal_sample(rng);
        }
        static __device__ __forceinline__ int csharp2cuda_random_next_max(csharp2cuda_random* rng, int max_value, csharp2cuda_error* error, int arg_err_code)
        {
            if (max_value < 0)
            {
                csharp2cuda_throw(error, arg_err_code);
                return 0;
            }
            return (int)__dmul_rn(csharp2cuda_random_sample(rng), (double)max_value);
        }
        static __device__ __forceinline__ int csharp2cuda_random_next_range(csharp2cuda_random* rng, int min_value, int max_value, csharp2cuda_error* error, int arg_err_code)
        {
            if (min_value > max_value)
            {
                csharp2cuda_throw(error, arg_err_code);
                return 0;
            }
            long long range = (long long)max_value - (long long)min_value;
            if (range <= 2147483647LL)
                return (int)__dmul_rn(csharp2cuda_random_sample(rng), (double)range) + min_value;
            return (int)((long long)__dmul_rn(csharp2cuda_random_sample_large_range(rng), (double)range) + (long long)min_value);
        }
        static __device__ __forceinline__ double csharp2cuda_random_next_double(csharp2cuda_random* rng)
        {
            return csharp2cuda_random_sample(rng);
        }
        static __device__ __forceinline__ float csharp2cuda_random_next_single(csharp2cuda_random* rng)
        {
            while (true)
            {
                float f = __double2float_rn(csharp2cuda_random_sample(rng));
                if (f < 1.0f) return f;
            }
        }
        static __device__ __forceinline__ unsigned long long csharp2cuda_random_next_u64(csharp2cuda_random* rng)
        {
            unsigned long long lo = (unsigned long long)(unsigned int)(int)__dmul_rn(csharp2cuda_random_sample(rng), 4194304.0);
            unsigned long long mid = (unsigned long long)(unsigned int)(int)__dmul_rn(csharp2cuda_random_sample(rng), 4194304.0);
            unsigned long long hi = (unsigned long long)(unsigned int)(int)__dmul_rn(csharp2cuda_random_sample(rng), 1048576.0);
            return lo | (mid << 22) | (hi << 44);
        }
        static __device__ __forceinline__ int csharp2cuda_random_log2_ceiling(unsigned long long value)
        {
            if (value <= 1ull) return 0;
            unsigned long long v = value - 1ull;
            int bits = 0;
            while (v != 0ull)
            {
                v >>= 1;
                bits++;
            }
            return bits;
        }
        static __device__ __forceinline__ long long csharp2cuda_random_next_int64(csharp2cuda_random* rng)
        {
            while (true)
            {
                unsigned long long result = csharp2cuda_random_next_u64(rng) >> 1;
                if (result != 0x7fffffffffffffffull)
                    return (long long)result;
            }
        }
        static __device__ __forceinline__ long long csharp2cuda_random_next_int64_range(csharp2cuda_random* rng, long long min_value, long long max_value, csharp2cuda_error* error, int arg_err_code)
        {
            if (min_value > max_value)
            {
                csharp2cuda_throw(error, arg_err_code);
                return 0LL;
            }
            unsigned long long exclusive_range = (unsigned long long)max_value - (unsigned long long)min_value;
            if (exclusive_range > 1ull)
            {
                int bits = csharp2cuda_random_log2_ceiling(exclusive_range);
                int shift = 64 - bits;
                while (true)
                {
                    unsigned long long result = csharp2cuda_random_next_u64(rng) >> shift;
                    if (result < exclusive_range)
                        return csharp2cuda_i64_from_bits(result + (unsigned long long)min_value);
                }
            }
            return min_value;
        }
        static __device__ __forceinline__ long long csharp2cuda_random_next_int64_max(csharp2cuda_random* rng, long long max_value, csharp2cuda_error* error, int arg_err_code)
        {
            if (max_value < 0LL)
            {
                csharp2cuda_throw(error, arg_err_code);
                return 0LL;
            }
            return csharp2cuda_random_next_int64_range(rng, 0LL, max_value, error, arg_err_code);
        }
        static __device__ __forceinline__ void csharp2cuda_random_next_bytes(csharp2cuda_random* rng, unsigned char* buffer, int buffer_length, csharp2cuda_error* error, int null_err_code)
        {
            if (buffer == nullptr)
            {
                csharp2cuda_throw(error, null_err_code);
                return;
            }
            for (int i = 0; i < buffer_length; i++)
                buffer[i] = (unsigned char)(csharp2cuda_random_internal_sample(rng) & 0xff);
        }
        static __device__ __forceinline__ void csharp2cuda_random_next_bytes_span(csharp2cuda_random* rng, unsigned char* buffer, int buffer_length)
        {
            for (int i = 0; i < buffer_length; i++)
                buffer[i] = (unsigned char)(csharp2cuda_random_internal_sample(rng) & 0xff);
        }
        """;

    public static bool IsRandomType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None, ContainingType: null, Arity: 0, Name: "Random" } named &&
        MarkedContext.IsNamespaceSystem(named.ContainingNamespace);

    public static bool IsParameterlessRandomConstructor(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.Constructor, Parameters.Length: 0 } &&
        IsRandomType(method.ContainingType);

    public static bool IsSeededRandomConstructor(IMethodSymbol? method) =>
        method is { MethodKind: MethodKind.Constructor, Parameters.Length: 1 } &&
        IsRandomType(method.ContainingType) &&
        method.Parameters[0].Type.SpecialType == SpecialType.System_Int32;

    public static bool IsSharedRandomProperty(IPropertySymbol? property) =>
        property is { IsStatic: true, Name: "Shared" } &&
        IsRandomType(property.ContainingType);

    public static bool TryValidateRandomConstructor(
        IMethodSymbol constructor,
        IMethodSymbol caller,
        Location location,
        MarkedContext context)
    {
        if (IsSeededRandomConstructor(constructor))
            return true;

        if (IsParameterlessRandomConstructor(constructor))
        {
            context.RefuseMethod(
                constructor,
                caller,
                location,
                "new Random() uses a non-deterministic seed that differs on every run",
                "Pass a seed, for example new Random(42)");
            return false;
        }

        context.RefuseMethod(
            constructor,
            caller,
            location,
            "this Random constructor is not supported in CUDA",
            "Pass a seed, for example new Random(42)");
        return false;
    }

    public static void RefuseSharedRandom(
        IPropertySymbol property,
        IMethodSymbol caller,
        Location location,
        MarkedContext context)
    {
        context.Diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.NoTranslation,
            location,
            $"{property.ContainingType?.Name}.{property.Name}",
            $"Random.Shared uses a non-deterministic seed that differs on every run (called from '{caller.Name}')",
            "Pass a seed, for example new Random(42)"));
    }

    public static string TranslateSeedConstructor(string seedExpression) =>
        $"csharp2cuda_random_seed({seedExpression})";

    public static bool TryTranslateRandomMethod(
        IMethodSymbol method,
        string receiverPointerExpression,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argOutOfRangeCode,
        string argNullCode,
        out string expression)
    {
        expression = string.Empty;
        if (!IsRandomType(method.ContainingType))
            return false;

        return method.Name switch
        {
            "Next" => TryTranslateNext(receiverPointerExpression, arguments, errorArg, argOutOfRangeCode, out expression),
            "NextDouble" when arguments.Count == 0 => SetExpr($"csharp2cuda_random_next_double({receiverPointerExpression})", out expression),
            "NextSingle" when arguments.Count == 0 => SetExpr($"csharp2cuda_random_next_single({receiverPointerExpression})", out expression),
            "NextInt64" => TryTranslateNextInt64(receiverPointerExpression, arguments, errorArg, argOutOfRangeCode, out expression),
            "NextBytes" => TryTranslateNextBytes(method, receiverPointerExpression, arguments, errorArg, argNullCode, out expression),
            _ => false
        };
    }

    private static bool TryTranslateNext(
        string receiverPtr,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argOutOfRangeCode,
        out string expression)
    {
        switch (arguments.Count)
        {
            case 0:
                expression = $"csharp2cuda_random_next({receiverPtr})";
                return true;
            case 1:
                expression = $"csharp2cuda_random_next_max({receiverPtr}, {arguments[0]}, {errorArg}, {argOutOfRangeCode})";
                return true;
            case 2:
                expression = $"csharp2cuda_random_next_range({receiverPtr}, {arguments[0]}, {arguments[1]}, {errorArg}, {argOutOfRangeCode})";
                return true;
            default:
                expression = string.Empty;
                return false;
        }
    }

    private static bool TryTranslateNextInt64(
        string receiverPtr,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argOutOfRangeCode,
        out string expression)
    {
        switch (arguments.Count)
        {
            case 0:
                expression = $"csharp2cuda_random_next_int64({receiverPtr})";
                return true;
            case 1:
                expression = $"csharp2cuda_random_next_int64_max({receiverPtr}, {arguments[0]}, {errorArg}, {argOutOfRangeCode})";
                return true;
            case 2:
                expression = $"csharp2cuda_random_next_int64_range({receiverPtr}, {arguments[0]}, {arguments[1]}, {errorArg}, {argOutOfRangeCode})";
                return true;
            default:
                expression = string.Empty;
                return false;
        }
    }

    private static bool TryTranslateNextBytes(
        IMethodSymbol method,
        string receiverPtr,
        IReadOnlyList<string> arguments,
        string errorArg,
        string argNullCode,
        out string expression)
    {
        if (arguments.Count != 2 || method.Parameters.Length != 1)
        {
            expression = string.Empty;
            return false;
        }

        var isSpan = method.Parameters[0].Type is INamedTypeSymbol { Name: "Span" };
        expression = isSpan
            ? $"csharp2cuda_random_next_bytes_span({receiverPtr}, {arguments[0]}, {arguments[1]})"
            : $"csharp2cuda_random_next_bytes({receiverPtr}, {arguments[0]}, {arguments[1]}, {errorArg}, {argNullCode})";
        return true;
    }

    private static bool SetExpr(string value, out string expression)
    {
        expression = value;
        return true;
    }
}
