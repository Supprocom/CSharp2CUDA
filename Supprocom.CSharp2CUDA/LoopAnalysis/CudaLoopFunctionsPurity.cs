using Microsoft.CodeAnalysis;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Fail-closed purity classifier for value-only <c>Supprocom.CSharp2CUDA.Functions</c> calls.
/// Only known-pure math, bit, SIMD, conversion, complex, and vector-constructor calls with
/// pure value parameters and return types are accepted; all memory, synchronization, warp,
/// allocation, trap, I/O, launch, handle, and ref/pointer calls remain conservative.
/// </summary>
internal static class CudaLoopFunctionsPurity
{
    private static readonly HashSet<string> PureCallNames = new(StringComparer.Ordinal)
    {
        "abs", "labs", "llabs",
        "min", "max", "umin", "umax", "llmin", "llmax", "ullmin", "ullmax",
        "acos", "acosf", "acosh", "acoshf", "asin", "asinf", "asinh", "asinhf",
        "atan", "atanf", "atan2", "atan2f", "atanh", "atanhf",
        "cbrt", "cbrtf", "rcbrt", "rcbrtf", "ceil", "ceilf", "copysign", "copysignf",
        "cos", "cosf", "cosh", "coshf", "cospi", "cospif",
        "cyl_bessel_i0", "cyl_bessel_i0f", "cyl_bessel_i1", "cyl_bessel_i1f",
        "erf", "erff", "erfc", "erfcf", "erfcx", "erfcxf", "erfinv", "erfinvf",
        "exp", "expf", "exp10", "exp10f", "exp2", "exp2f", "expm1", "expm1f",
        "fdim", "fdimf", "fdividef", "floor", "floorf", "fma", "fmaf",
        "fmax", "fmaxf", "fmin", "fminf", "fmod", "fmodf", "hypot", "hypotf",
        "ilogb", "ilogbf", "isfinite", "isinf", "isnan",
        "j0", "j0f", "j1", "j1f", "jn", "jnf",
        "ldexp", "ldexpf", "lgamma", "lgammaf",
        "llrint", "llrintf", "llround", "llroundf",
        "log", "logf", "log10", "log10f", "log1p", "log1pf", "log2", "log2f", "logb", "logbf",
        "lrint", "lrintf", "lround", "lroundf",
        "nan", "nanf", "nearbyint", "nearbyintf", "nextafter", "nextafterf",
        "norm3d", "norm3df", "norm4d", "norm4df", "normcdf", "normcdff", "normcdfinv", "normcdfinvf",
        "pow", "powf", "remainder", "remainderf", "rint", "rintf",
        "rnorm3d", "rnorm3df", "rnorm4d", "rnorm4df", "round", "roundf", "rsqrt", "rsqrtf",
        "scalbln", "scalblnf", "scalbn", "scalbnf", "signbit",
        "sin", "sinf", "sinh", "sinhf", "sinpi", "sinpif",
        "sqrt", "sqrtf", "tan", "tanf", "tanh", "tanhf", "tgamma", "tgammaf", "trunc", "truncf",
        "y0", "y0f", "y1", "y1f", "yn", "ynf",
        "h2ceil", "h2cos", "h2exp", "h2exp10", "h2exp2", "h2floor", "h2log", "h2log10", "h2log2",
        "h2rcp", "h2rint", "h2rsqrt", "h2sin", "h2sqrt", "h2tanh", "h2tanh_approx", "h2trunc",
        "hcos", "hexp", "hexp10", "hfloor", "hlog", "hlog10", "hlog2", "hrint", "hsin", "hsqrt", "htrunc",
        "__brev", "__brevll", "__byte_perm", "__clz", "__clzll", "__ffs", "__ffsll", "__fns",
        "__funnelshift_l", "__funnelshift_r", "__popc", "__popcll",
        "__rhadd", "__sad", "__uhadd", "__urhadd", "__usad", "__hadd",
        "__mulhi", "__umulhi", "__mul24", "__umul24", "__mul64hi", "__umul64hi",
        "__saturatef", "__cosf", "__cos2pif", "__expf", "__exp10f", "__fdividef", "__frsqrt_rn",
        "__logf", "__log2f", "__log10f", "__powf", "__sinf", "__sin2pif", "__tanf", "__tanhf",
        "__hiloint2double", "__double2hiint", "__double2loint",
        "__double_as_longlong", "__longlong_as_double",
        "__float_as_int", "__float_as_uint", "__int_as_float", "__uint_as_float",
        "__short_as_half", "__ushort_as_half", "__half_as_short", "__half_as_ushort",
        "__short_as_bfloat16", "__ushort_as_bfloat16", "__bfloat16_as_short", "__bfloat16_as_ushort",
        "__nv_bswap16", "__nv_bswap32", "__nv_bswap64", "__float_to_tf32",
        "cuCrealf", "cuCimagf", "cuConjf",
        "make_cuFloatComplex", "make_cuComplex", "make_cuDoubleComplex",
        "cuCreal", "cuCimag", "cuConj",
        "cuCadd", "cuCsub", "cuCmul", "cuCdiv", "cuCfma", "cuCabs",
        "cuCaddf", "cuCsubf", "cuCmulf", "cuCdivf", "cuCfmaf", "cuCabsf",
        "cuComplexDoubleToFloat", "cuComplexFloatToDouble",
        "cuda::std::real", "cuda::std::imag", "cuda::std::abs", "cuda::std::arg",
        "cuda::std::norm", "cuda::std::conj", "cuda::std::proj", "cuda::std::polar",
        "cuda::std::exp", "cuda::std::log", "cuda::std::log10", "cuda::std::pow",
        "cuda::std::sqrt", "cuda::std::sin", "cuda::std::cos", "cuda::std::tan",
        "cuda::std::asin", "cuda::std::acos", "cuda::std::atan",
        "cuda::std::sinh", "cuda::std::cosh", "cuda::std::tanh",
        "cuda::std::asinh", "cuda::std::acosh", "cuda::std::atanh",
        "cuda::std::bit_cast",
        "make_half2", "make_bfloat162",
        "make_char1", "make_char2", "make_char3", "make_char4",
        "make_uchar1", "make_uchar2", "make_uchar3", "make_uchar4",
        "make_short1", "make_short2", "make_short3", "make_short4",
        "make_ushort1", "make_ushort2", "make_ushort3", "make_ushort4",
        "make_int1", "make_int2", "make_int3", "make_int4",
        "make_uint1", "make_uint2", "make_uint3", "make_uint4",
        "make_long1", "make_long2", "make_long3", "make_long4",
        "make_long4_16a", "make_long4_32a",
        "make_ulong1", "make_ulong2", "make_ulong3", "make_ulong4",
        "make_ulong4_16a", "make_ulong4_32a",
        "make_longlong1", "make_longlong2", "make_longlong3", "make_longlong4",
        "make_longlong4_16a", "make_longlong4_32a",
        "make_ulonglong1", "make_ulonglong2", "make_ulonglong3", "make_ulonglong4",
        "make_ulonglong4_16a", "make_ulonglong4_32a",
        "make_float1", "make_float2", "make_float3", "make_float4",
        "make_double1", "make_double2", "make_double3", "make_double4",
        "make_double4_16a", "make_double4_32a"
    };

    private static readonly HashSet<string> PureValueTypeNames = new(StringComparer.Ordinal)
    {
        "dim3",
        "__half", "__half2", "__half_raw", "__half2_raw",
        "__nv_bfloat16", "__nv_bfloat162", "__nv_bfloat16_raw", "__nv_bfloat162_raw",
        "__nv_tf32", "__float128",
        "cuFloatComplex", "cuDoubleComplex", "cuComplex",
        "char1", "char2", "char3", "char4",
        "uchar1", "uchar2", "uchar3", "uchar4",
        "short1", "short2", "short3", "short4",
        "ushort1", "ushort2", "ushort3", "ushort4",
        "int1", "int2", "int3", "int4",
        "uint1", "uint2", "uint3", "uint4",
        "long1", "long2", "long3", "long4", "long4_16a", "long4_32a",
        "ulong1", "ulong2", "ulong3", "ulong4", "ulong4_16a", "ulong4_32a",
        "longlong1", "longlong2", "longlong3", "longlong4", "longlong4_16a", "longlong4_32a",
        "ulonglong1", "ulonglong2", "ulonglong3", "ulonglong4", "ulonglong4_16a", "ulonglong4_32a",
        "float1", "float2", "float3", "float4",
        "double1", "double2", "double3", "double4", "double4_16a", "double4_32a"
    };

    private static readonly string[] PureCallPrefixes =
    [
        "__nv_fp128_", "__nv_cvt_",
        "__dadd_", "__ddiv_", "__dmul_", "__drcp_", "__dsub_", "__dsqrt_",
        "__fadd_", "__fadd2_", "__fdiv_", "__fsub_", "__fmul_", "__fmul2_",
        "__fma_", "__fmaf_", "__ffma2_", "__frcp_", "__frsqrt_", "__fsqrt_",
        "__double2", "__float2", "__floats2", "__int2", "__uint2",
        "__ll2", "__ull2", "__short2", "__ushort2",
        "__half2", "__halves2", "__bfloat162",
        "__high2", "__highs2", "__low2", "__lows2",
        "__habs", "__hadd", "__hsub", "__hmul", "__hdiv", "__h2div",
        "__hfma", "__hcmadd", "__hmin", "__hmax", "__hneg",
        "__heq", "__hne", "__hlt", "__hle", "__hgt", "__hge",
        "__hbeq", "__hbne", "__hblt", "__hble", "__hbgt", "__hbge",
        "__hisinf", "__hisnan",
        "__vabs", "__vadd", "__vavg", "__vcmp", "__vhad", "__viadd",
        "__vimax", "__vimin", "__vmax", "__vmin", "__vneg", "__vsad",
        "__vset", "__vsub"
    ];

    public static bool IsPureFunctionsMethod(IMethodSymbol method)
    {
        if (!method.IsStatic ||
            method.ReturnsByRef ||
            method.ReturnsByRefReadonly ||
            method.ReturnType.SpecialType == SpecialType.System_Void ||
            !CudaFunctionsMetadata.IsInFunctionsNamespace(method.ContainingType) ||
            !CudaFunctionsMetadata.TryGetMethodCallPlan(method, out var plan) ||
            plan.Kind is not (CudaCallKind.FunctionsCall or CudaCallKind.FunctionsFloatFtz) ||
            !IsPureFunctionsCallName(plan.Name) ||
            !IsPureFunctionsValueType(method.ReturnType))
        {
            return false;
        }

        foreach (var parameter in method.Parameters)
        {
            if (parameter.RefKind != RefKind.None ||
                parameter.IsParams ||
                !IsPureFunctionsValueType(parameter.Type))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsPureFunctionsCallName(string cudaName)
    {
        if (PureCallNames.Contains(cudaName))
            return true;
        if (cudaName is "__nv_fp128_frexp" or "__nv_fp128_modf")
            return false;
        foreach (var prefix in PureCallPrefixes)
        {
            if (cudaName.StartsWith(prefix, StringComparison.Ordinal))
                return true;
        }
        return false;
    }

    private static bool IsPureFunctionsValueType(ITypeSymbol? type)
    {
        if (type is null ||
            type.IsRefLikeType ||
            !type.IsValueType ||
            type.TypeKind is TypeKind.Pointer or TypeKind.FunctionPointer or TypeKind.Array)
        {
            return false;
        }

        if (type.SpecialType is
            SpecialType.System_Boolean or SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
            SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Int64 or
            SpecialType.System_UInt64 or SpecialType.System_Single or SpecialType.System_Double or
            SpecialType.System_IntPtr or SpecialType.System_UIntPtr)
        {
            return true;
        }

        if (CudaFunctionsMetadata.IsCLongOrCULong(type) || CudaFunctionsMetadata.IsHalf(type))
            return true;

        if (!CudaFunctionsMetadata.IsInFunctionsNamespace(type))
            return false;

        if (type.TypeKind == TypeKind.Enum)
            return true;

        return type is INamedTypeSymbol { TypeKind: TypeKind.Struct } named &&
            CudaFunctionsMetadata.TryGetCudaName(named, out var cudaName) &&
            IsPureFunctionsValueTypeName(cudaName);
    }

    private static bool IsPureFunctionsValueTypeName(string cudaName) =>
        PureValueTypeNames.Contains(cudaName) ||
        CudaFunctionsMetadata.IsComplexTypeName(cudaName) ||
        cudaName.StartsWith("__nv_fp8", StringComparison.Ordinal) ||
        cudaName.StartsWith("__nv_fp6", StringComparison.Ordinal) ||
        cudaName.StartsWith("__nv_fp4", StringComparison.Ordinal);
}
