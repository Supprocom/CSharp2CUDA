using System.Text;
using Supprocom.CSharp2CUDA.Semantics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFloatFtzTests
{
    private const string ExpectedExactMathGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    private static readonly string[] DocumentedFtzCudaNames =
    [
        // Rounding intrinsics (28) + reciprocal square root (1)
        "__fadd_rn", "__fsub_rn", "__fmul_rn", "__fdiv_rn", "__frcp_rn", "__fsqrt_rn", "__fmaf_rn",
        "__fadd_rz", "__fsub_rz", "__fmul_rz", "__fdiv_rz", "__frcp_rz", "__fsqrt_rz", "__fmaf_rz",
        "__fadd_ru", "__fsub_ru", "__fmul_ru", "__fdiv_ru", "__frcp_ru", "__fsqrt_ru", "__fmaf_ru",
        "__fadd_rd", "__fsub_rd", "__fmul_rd", "__fdiv_rd", "__frcp_rd", "__fsqrt_rd", "__fmaf_rd",
        "__frsqrt_rn",

        // Conversion intrinsics (20)
        "__float2int_rn", "__float2int_rz", "__float2int_ru", "__float2int_rd",
        "__float2uint_rn", "__float2uint_rz", "__float2uint_ru", "__float2uint_rd",
        "__float2ll_rn", "__float2ll_rz", "__float2ll_ru", "__float2ll_rd",
        "__float2ull_rn", "__float2ull_rz", "__float2ull_ru", "__float2ull_rd",
        "__double2float_rn", "__double2float_rz", "__double2float_ru", "__double2float_rd",

        // Exact single-precision operations (11)
        "fabsf", "fmaf", "fmaxf", "fminf", "max", "min", "sqrtf", "ceilf", "floorf", "__saturatef", "fdividef",

        // Two-wide float2 rounding intrinsics (12)
        "__fadd2_rn", "__fmul2_rn", "__ffma2_rn",
        "__fadd2_rz", "__fmul2_rz", "__ffma2_rz",
        "__fadd2_ru", "__fmul2_ru", "__ffma2_ru",
        "__fadd2_rd", "__fmul2_rd", "__ffma2_rd",

        // Complex single-precision operations (8)
        "cuCaddf", "cuCsubf", "cuCmulf", "cuCdivf", "cuCfmaf", "cuCabsf",
        "cuComplexDoubleToFloat", "cuComplexFloatToDouble",

        // Standard and fast single-precision math functions (48)
        "expf", "exp2f", "exp10f", "expm1f",
        "logf", "log2f", "log10f", "log1pf",
        "powf", "cbrtf", "hypotf",
        "sinf", "cosf", "tanf", "asinf", "acosf", "atanf", "atan2f",
        "sinhf", "coshf", "tanhf", "asinhf", "acoshf", "atanhf",
        "erff", "erfcf", "tgammaf", "lgammaf", "rsqrtf",
        "sinpif", "cospif", "sincosf", "sincospif",
        "__expf", "__exp10f", "__logf", "__log2f", "__log10f", "__powf",
        "__sinf", "__cosf", "__sincosf", "__sin2pif", "__cos2pif", "__sincos2pif",
        "__tanf", "__tanhf", "__fdividef",

        // Special functions and norms (21)
        "norm3df", "norm4df", "rhypotf", "rnorm3df", "rnorm4df", "normf", "rnormf",
        "rcbrtf", "normcdff", "normcdfinvf", "erfinvf", "erfcinvf", "erfcxf",
        "cyl_bessel_i0f", "cyl_bessel_i1f",
        "j0f", "j1f", "jnf", "y0f", "y1f", "ynf"
    ];

    private const string FunctionsStubs = """
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [CudaName("uint3")]
            public struct uint3
            {
                public uint x;
                public uint y;
                public uint z;
            }

            [CudaName("float2")]
            public struct float2
            {
                public float x;
                public float y;
            }

            [CudaName("double2")]
            public struct double2
            {
                public double x;
                public double y;
            }

            public static class CudaCalls
            {
                [CudaName("threadIdx")] public static uint3 threadIdx => default;
                [CudaName("make_float2")] public static float2 make_float2(float x, float y) => new() { x = x, y = y };
                [CudaName("make_double2")] public static double2 make_double2(double x, double y) => new() { x = x, y = y };
            }

            [CudaName("-ftz=true")]
            public static class CudaFloatFtz
            {
                [CudaName("__fadd_rn")] public static float __fadd_rn(float x, float y) => x + y;
                [CudaName("__fsub_rn")] public static float __fsub_rn(float x, float y) => x - y;
                [CudaName("__fmul_rn")] public static float __fmul_rn(float x, float y) => x * y;
                [CudaName("__fdiv_rn")] public static float __fdiv_rn(float x, float y) => x / y;
                [CudaName("__frcp_rn")] public static float __frcp_rn(float x) => 1f / x;
                [CudaName("__fsqrt_rn")] public static float __fsqrt_rn(float x) => x;
                [CudaName("__fmaf_rn")] public static float __fmaf_rn(float x, float y, float z) => (x * y) + z;

                [CudaName("__fadd_rz")] public static float __fadd_rz(float x, float y) => x + y;
                [CudaName("__fsub_rz")] public static float __fsub_rz(float x, float y) => x - y;
                [CudaName("__fmul_rz")] public static float __fmul_rz(float x, float y) => x * y;
                [CudaName("__fdiv_rz")] public static float __fdiv_rz(float x, float y) => x / y;
                [CudaName("__frcp_rz")] public static float __frcp_rz(float x) => 1f / x;
                [CudaName("__fsqrt_rz")] public static float __fsqrt_rz(float x) => x;
                [CudaName("__fmaf_rz")] public static float __fmaf_rz(float x, float y, float z) => (x * y) + z;

                [CudaName("__fadd_ru")] public static float __fadd_ru(float x, float y) => x + y;
                [CudaName("__fsub_ru")] public static float __fsub_ru(float x, float y) => x - y;
                [CudaName("__fmul_ru")] public static float __fmul_ru(float x, float y) => x * y;
                [CudaName("__fdiv_ru")] public static float __fdiv_ru(float x, float y) => x / y;
                [CudaName("__frcp_ru")] public static float __frcp_ru(float x) => 1f / x;
                [CudaName("__fsqrt_ru")] public static float __fsqrt_ru(float x) => x;
                [CudaName("__fmaf_ru")] public static float __fmaf_ru(float x, float y, float z) => (x * y) + z;

                [CudaName("__fadd_rd")] public static float __fadd_rd(float x, float y) => x + y;
                [CudaName("__fsub_rd")] public static float __fsub_rd(float x, float y) => x - y;
                [CudaName("__fmul_rd")] public static float __fmul_rd(float x, float y) => x * y;
                [CudaName("__fdiv_rd")] public static float __fdiv_rd(float x, float y) => x / y;
                [CudaName("__frcp_rd")] public static float __frcp_rd(float x) => 1f / x;
                [CudaName("__fsqrt_rd")] public static float __fsqrt_rd(float x) => x;
                [CudaName("__fmaf_rd")] public static float __fmaf_rd(float x, float y, float z) => (x * y) + z;

                [CudaName("__frsqrt_rn")] public static float __frsqrt_rn(float x) => x;

                [CudaName("__float2int_rn")] public static int __float2int_rn(float x) => (int)x;
                [CudaName("__float2int_rz")] public static int __float2int_rz(float x) => (int)x;
                [CudaName("__float2int_ru")] public static int __float2int_ru(float x) => (int)x;
                [CudaName("__float2int_rd")] public static int __float2int_rd(float x) => (int)x;

                [CudaName("__float2uint_rn")] public static uint __float2uint_rn(float x) => (uint)x;
                [CudaName("__float2uint_rz")] public static uint __float2uint_rz(float x) => (uint)x;
                [CudaName("__float2uint_ru")] public static uint __float2uint_ru(float x) => (uint)x;
                [CudaName("__float2uint_rd")] public static uint __float2uint_rd(float x) => (uint)x;

                [CudaName("__float2ll_rn")] public static long __float2ll_rn(float x) => (long)x;
                [CudaName("__float2ll_rz")] public static long __float2ll_rz(float x) => (long)x;
                [CudaName("__float2ll_ru")] public static long __float2ll_ru(float x) => (long)x;
                [CudaName("__float2ll_rd")] public static long __float2ll_rd(float x) => (long)x;

                [CudaName("__float2ull_rn")] public static ulong __float2ull_rn(float x) => (ulong)x;
                [CudaName("__float2ull_rz")] public static ulong __float2ull_rz(float x) => (ulong)x;
                [CudaName("__float2ull_ru")] public static ulong __float2ull_ru(float x) => (ulong)x;
                [CudaName("__float2ull_rd")] public static ulong __float2ull_rd(float x) => (ulong)x;

                [CudaName("__double2float_rn")] public static float __double2float_rn(double x) => (float)x;
                [CudaName("__double2float_rz")] public static float __double2float_rz(double x) => (float)x;
                [CudaName("__double2float_ru")] public static float __double2float_ru(double x) => (float)x;
                [CudaName("__double2float_rd")] public static float __double2float_rd(double x) => (float)x;

                [CudaName("fabsf")] public static float fabsf(float x) => x;
                [CudaName("fmaf")] public static float fmaf(float x, float y, float z) => (x * y) + z;
                [CudaName("fmaxf")] public static float fmaxf(float x, float y) => x > y ? x : y;
                [CudaName("max")] public static float max(float a, float b) => a > b ? a : b;
                [CudaName("fminf")] public static float fminf(float x, float y) => x < y ? x : y;
                [CudaName("min")] public static float min(float a, float b) => a < b ? a : b;
                [CudaName("sqrtf")] public static float sqrtf(float x) => x;
                [CudaName("ceilf")] public static float ceilf(float x) => x;
                [CudaName("floorf")] public static float floorf(float x) => x;
                [CudaName("__saturatef")] public static float __saturatef(float x) => x;
                [CudaName("fdividef")] public static float fdividef(float x, float y) => x / y;

                [CudaName("__tanhf")] public static float __tanhf(float x) => x;

                [CudaName("jnf")] public static float jnf(int n, float x) => n + x;
                [CudaName("ynf")] public static float ynf(int n, float x) => n + x;

                [CudaName("sincosf")] public static void sincosf(float x, out float sptr, out float cptr) { sptr = x; cptr = x; }
                [CudaName("sincospif")] public static void sincospif(float x, out float sptr, out float cptr) { sptr = x; cptr = x; }
                [CudaName("__sincosf")] public static void __sincosf(float x, out float sptr, out float cptr) { sptr = x; cptr = x; }
                [CudaName("__sincos2pif")] public static void __sincos2pif(float x, out float sptr, out float cptr) { sptr = x; cptr = x; }

                [CudaName("__fadd2_rn")] public static float2 __fadd2_rn(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };
                [CudaName("__fadd2_rz")] public static float2 __fadd2_rz(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };
                [CudaName("__fadd2_ru")] public static float2 __fadd2_ru(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };
                [CudaName("__fadd2_rd")] public static float2 __fadd2_rd(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };

                [CudaName("__fmul2_rn")] public static float2 __fmul2_rn(float2 x, float2 y) => new() { x = x.x * y.x, y = x.y * y.y };
                [CudaName("__fmul2_rz")] public static float2 __fmul2_rz(float2 x, float2 y) => new() { x = x.x * y.x, y = x.y * y.y };
                [CudaName("__fmul2_ru")] public static float2 __fmul2_ru(float2 x, float2 y) => new() { x = x.x * y.x, y = x.y * y.y };
                [CudaName("__fmul2_rd")] public static float2 __fmul2_rd(float2 x, float2 y) => new() { x = x.x * y.x, y = x.y * y.y };

                [CudaName("__ffma2_rn")] public static float2 __ffma2_rn(float2 x, float2 y, float2 z) => new() { x = (x.x * y.x) + z.x, y = (x.y * y.y) + z.y };
                [CudaName("__ffma2_rz")] public static float2 __ffma2_rz(float2 x, float2 y, float2 z) => new() { x = (x.x * y.x) + z.x, y = (x.y * y.y) + z.y };
                [CudaName("__ffma2_ru")] public static float2 __ffma2_ru(float2 x, float2 y, float2 z) => new() { x = (x.x * y.x) + z.x, y = (x.y * y.y) + z.y };
                [CudaName("__ffma2_rd")] public static float2 __ffma2_rd(float2 x, float2 y, float2 z) => new() { x = (x.x * y.x) + z.x, y = (x.y * y.y) + z.y };

                [CudaName("cuCaddf")] public static float2 cuCaddf(float2 x, float2 y) => new() { x = x.x + y.x, y = x.y + y.y };
                [CudaName("cuCsubf")] public static float2 cuCsubf(float2 x, float2 y) => new() { x = x.x - y.x, y = x.y - y.y };
                [CudaName("cuCmulf")] public static float2 cuCmulf(float2 x, float2 y) => new() { x = x.x * y.x, y = x.y * y.y };
                [CudaName("cuCfmaf")] public static float2 cuCfmaf(float2 p, float2 q, float2 r) => new() { x = (p.x * q.x) + r.x, y = (p.y * q.y) + r.y };
                [CudaName("cuCdivf")] public static float2 cuCdivf(float2 x, float2 y) => new() { x = x.x / y.x, y = x.y / y.y };
                [CudaName("cuCabsf")] public static float cuCabsf(float2 z) => z.x + z.y;
                [CudaName("cuComplexDoubleToFloat")] public static float2 cuComplexDoubleToFloat(double2 z) => new() { x = (float)z.x, y = (float)z.y };
                [CudaName("cuComplexFloatToDouble")] public static double2 cuComplexFloatToDouble(float2 z) => new() { x = z.x, y = z.y };

                [CudaName("normf")] public static float normf(int dim, ReadOnlySpan<float> p) => dim > 0 ? p[0] : 0f;
                [CudaName("rnormf")] public static float rnormf(int dim, ReadOnlySpan<float> p) => dim > 0 ? p[0] : 0f;

                [CudaName("expf")] public static float expf(float x) => x;
                [CudaName("logf")] public static float logf(float x) => x;
                [CudaName("powf")] public static float powf(float x, float y) => x + y;
                [CudaName("__powf")] public static float __powf(float x, float y) => x + y;
                [CudaName("hypotf")] public static float hypotf(float x, float y) => x + y;
                [CudaName("sinf")] public static float sinf(float x) => x;
                [CudaName("erff")] public static float erff(float x) => x;
                [CudaName("norm3df")] public static float norm3df(float a, float b, float c) => a + b + c;
                [CudaName("cyl_bessel_i0f")] public static float cyl_bessel_i0f(float x) => x;

                [CudaName("unknown_ftz_op")] public static float unknown_ftz_op(float x) => x;
            }
        }
        """;

    [Theory]
    [InlineData("CudaFloatFtz.__fadd_rn(a[i], b[i])", "csharp2cuda_ftz_fadd_rn", "add.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd_rz(a[i], b[i])", "csharp2cuda_ftz_fadd_rz", "add.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd_ru(a[i], b[i])", "csharp2cuda_ftz_fadd_ru", "add.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd_rd(a[i], b[i])", "csharp2cuda_ftz_fadd_rd", "add.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsub_rn(a[i], b[i])", "csharp2cuda_ftz_fsub_rn", "sub.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsub_rz(a[i], b[i])", "csharp2cuda_ftz_fsub_rz", "sub.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsub_ru(a[i], b[i])", "csharp2cuda_ftz_fsub_ru", "sub.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsub_rd(a[i], b[i])", "csharp2cuda_ftz_fsub_rd", "sub.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul_rn(a[i], b[i])", "csharp2cuda_ftz_fmul_rn", "mul.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul_rz(a[i], b[i])", "csharp2cuda_ftz_fmul_rz", "mul.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul_ru(a[i], b[i])", "csharp2cuda_ftz_fmul_ru", "mul.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul_rd(a[i], b[i])", "csharp2cuda_ftz_fmul_rd", "mul.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fdiv_rn(a[i], b[i])", "csharp2cuda_ftz_fdiv_rn", "div.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fdiv_rz(a[i], b[i])", "csharp2cuda_ftz_fdiv_rz", "div.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fdiv_ru(a[i], b[i])", "csharp2cuda_ftz_fdiv_ru", "div.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fdiv_rd(a[i], b[i])", "csharp2cuda_ftz_fdiv_rd", "div.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__frcp_rn(a[i])", "csharp2cuda_ftz_frcp_rn", "rcp.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__frcp_rz(a[i])", "csharp2cuda_ftz_frcp_rz", "rcp.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__frcp_ru(a[i])", "csharp2cuda_ftz_frcp_ru", "rcp.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__frcp_rd(a[i])", "csharp2cuda_ftz_frcp_rd", "rcp.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsqrt_rn(a[i])", "csharp2cuda_ftz_fsqrt_rn", "sqrt.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsqrt_rz(a[i])", "csharp2cuda_ftz_fsqrt_rz", "sqrt.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsqrt_ru(a[i])", "csharp2cuda_ftz_fsqrt_ru", "sqrt.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fsqrt_rd(a[i])", "csharp2cuda_ftz_fsqrt_rd", "sqrt.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmaf_rn(a[i], b[i], c[i])", "csharp2cuda_ftz_fmaf_rn", "fma.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmaf_rz(a[i], b[i], c[i])", "csharp2cuda_ftz_fmaf_rz", "fma.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmaf_ru(a[i], b[i], c[i])", "csharp2cuda_ftz_fmaf_ru", "fma.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmaf_rd(a[i], b[i], c[i])", "csharp2cuda_ftz_fmaf_rd", "fma.rm.ftz.f32")]
    public void RoundingIntrinsicsEmitExactFtzPtxAndGuard(
        string callExpression,
        string expectedHelper,
        string expectedPtx)
    {
        ArgumentNullException.ThrowIfNull(callExpression);
        ArgumentNullException.ThrowIfNull(expectedHelper);
        ArgumentNullException.ThrowIfNull(expectedPtx);

        var result = TranspileGlobalKernel($$"""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = {{callExpression}};
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains(expectedPtx, result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("intOut[i] = CudaFloatFtz.__float2int_rn(a[i]);", "csharp2cuda_ftz_float2int_rn", "cvt.rni.ftz.s32.f32")]
    [InlineData("intOut[i] = CudaFloatFtz.__float2int_rz(a[i]);", "csharp2cuda_ftz_float2int_rz", "cvt.rzi.ftz.s32.f32")]
    [InlineData("intOut[i] = CudaFloatFtz.__float2int_ru(a[i]);", "csharp2cuda_ftz_float2int_ru", "cvt.rpi.ftz.s32.f32")]
    [InlineData("intOut[i] = CudaFloatFtz.__float2int_rd(a[i]);", "csharp2cuda_ftz_float2int_rd", "cvt.rmi.ftz.s32.f32")]
    [InlineData("uintOut[i] = CudaFloatFtz.__float2uint_rn(a[i]);", "csharp2cuda_ftz_float2uint_rn", "cvt.rni.ftz.u32.f32")]
    [InlineData("uintOut[i] = CudaFloatFtz.__float2uint_rz(a[i]);", "csharp2cuda_ftz_float2uint_rz", "cvt.rzi.ftz.u32.f32")]
    [InlineData("uintOut[i] = CudaFloatFtz.__float2uint_ru(a[i]);", "csharp2cuda_ftz_float2uint_ru", "cvt.rpi.ftz.u32.f32")]
    [InlineData("uintOut[i] = CudaFloatFtz.__float2uint_rd(a[i]);", "csharp2cuda_ftz_float2uint_rd", "cvt.rmi.ftz.u32.f32")]
    [InlineData("longOut[i] = CudaFloatFtz.__float2ll_rn(a[i]);", "csharp2cuda_ftz_float2ll_rn", "cvt.rni.ftz.s64.f32")]
    [InlineData("longOut[i] = CudaFloatFtz.__float2ll_rz(a[i]);", "csharp2cuda_ftz_float2ll_rz", "cvt.rzi.ftz.s64.f32")]
    [InlineData("longOut[i] = CudaFloatFtz.__float2ll_ru(a[i]);", "csharp2cuda_ftz_float2ll_ru", "cvt.rpi.ftz.s64.f32")]
    [InlineData("longOut[i] = CudaFloatFtz.__float2ll_rd(a[i]);", "csharp2cuda_ftz_float2ll_rd", "cvt.rmi.ftz.s64.f32")]
    [InlineData("ulongOut[i] = CudaFloatFtz.__float2ull_rn(a[i]);", "csharp2cuda_ftz_float2ull_rn", "cvt.rni.ftz.u64.f32")]
    [InlineData("ulongOut[i] = CudaFloatFtz.__float2ull_rz(a[i]);", "csharp2cuda_ftz_float2ull_rz", "cvt.rzi.ftz.u64.f32")]
    [InlineData("ulongOut[i] = CudaFloatFtz.__float2ull_ru(a[i]);", "csharp2cuda_ftz_float2ull_ru", "cvt.rpi.ftz.u64.f32")]
    [InlineData("ulongOut[i] = CudaFloatFtz.__float2ull_rd(a[i]);", "csharp2cuda_ftz_float2ull_rd", "cvt.rmi.ftz.u64.f32")]
    [InlineData("floatOut[i] = CudaFloatFtz.__double2float_rn(d[i]);", "csharp2cuda_ftz_double2float_rn", "cvt.rn.ftz.f32.f64")]
    [InlineData("floatOut[i] = CudaFloatFtz.__double2float_rz(d[i]);", "csharp2cuda_ftz_double2float_rz", "cvt.rz.ftz.f32.f64")]
    [InlineData("floatOut[i] = CudaFloatFtz.__double2float_ru(d[i]);", "csharp2cuda_ftz_double2float_ru", "cvt.rp.ftz.f32.f64")]
    [InlineData("floatOut[i] = CudaFloatFtz.__double2float_rd(d[i]);", "csharp2cuda_ftz_double2float_rd", "cvt.rm.ftz.f32.f64")]
    public void ConversionIntrinsicsEmitExactFtzCvtPtx(
        string statement,
        string expectedHelper,
        string expectedPtx)
    {
        ArgumentNullException.ThrowIfNull(statement);
        ArgumentNullException.ThrowIfNull(expectedHelper);
        ArgumentNullException.ThrowIfNull(expectedPtx);

        var result = TranspileGlobalKernel(
            $$"""
            int i = (int)CudaCalls.threadIdx.x;
            {{statement}}
            """,
            "float* a, double* d, int* intOut, uint* uintOut, long* longOut, ulong* ulongOut, float* floatOut");

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains(expectedPtx, result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("CudaFloatFtz.fabsf(a[i])", "csharp2cuda_ftz_fabsf", "abs.ftz.f32")]
    [InlineData("CudaFloatFtz.fmaf(a[i], b[i], c[i])", "csharp2cuda_ftz_fmaf_rn", "fma.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.fmaxf(a[i], b[i])", "csharp2cuda_ftz_fmaxf", "max.ftz.f32")]
    [InlineData("CudaFloatFtz.max(a[i], b[i])", "csharp2cuda_ftz_fmaxf", "max.ftz.f32")]
    [InlineData("CudaFloatFtz.fminf(a[i], b[i])", "csharp2cuda_ftz_fminf", "min.ftz.f32")]
    [InlineData("CudaFloatFtz.min(a[i], b[i])", "csharp2cuda_ftz_fminf", "min.ftz.f32")]
    [InlineData("CudaFloatFtz.sqrtf(a[i])", "csharp2cuda_ftz_fsqrt_rn", "sqrt.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.ceilf(a[i])", "csharp2cuda_ftz_ceilf", "cvt.rpi.ftz.f32.f32")]
    [InlineData("CudaFloatFtz.floorf(a[i])", "csharp2cuda_ftz_floorf", "cvt.rmi.ftz.f32.f32")]
    [InlineData("CudaFloatFtz.__saturatef(a[i])", "csharp2cuda_ftz_saturatef", "cvt.ftz.sat.f32.f32")]
    [InlineData("CudaFloatFtz.fdividef(a[i], b[i])", "csharp2cuda_ftz_fdiv_rn", "div.rn.ftz.f32")]
    public void ExactOperationsEmitExpectedFtzPtxAndAliases(
        string callExpression,
        string expectedHelper,
        string expectedPtx)
    {
        ArgumentNullException.ThrowIfNull(callExpression);
        ArgumentNullException.ThrowIfNull(expectedHelper);
        ArgumentNullException.ThrowIfNull(expectedPtx);

        var result = TranspileGlobalKernel($$"""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = {{callExpression}};
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains(expectedPtx, result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void ReciprocalSqrtUsesWrappedIntrinsicInsteadOfPtxRsqrt()
    {
        var result = TranspileGlobalKernel("""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = CudaFloatFtz.__frsqrt_rn(a[i]);
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_ftz_f32(__frsqrt_rn(csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("rsqrt.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void FastTanhFlushesInputOnlyWithoutFlushingOutput()
    {
        var result = TranspileGlobalKernel("""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = CudaFloatFtz.__tanhf(a[i]);
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__tanhf(csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_f32(__tanhf(", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("jnf")]
    [InlineData("ynf")]
    public void BesselOrderNLeavesIntOrderUnflushedWhileFlushingFloatArgAndReturn(string functionName)
    {
        ArgumentNullException.ThrowIfNull(functionName);

        var result = TranspileGlobalKernel(
            $$"""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = CudaFloatFtz.{{functionName}}(n, a[i]);
            """,
            "int n, float* a, float* output");

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"csharp2cuda_ftz_f32({functionName}(((int)(n)), csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain($"{functionName}(csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("sincosf", "csharp2cuda_ftz_sincosf")]
    [InlineData("sincospif", "csharp2cuda_ftz_sincospif")]
    [InlineData("__sincosf", "csharp2cuda_ftz_fast_sincosf")]
    [InlineData("__sincos2pif", "csharp2cuda_ftz_fast_sincos2pif")]
    public void SincosVariantsLowerOutParametersToAliasSafeFtzHelpers(
        string cudaName,
        string expectedHelper)
    {
        ArgumentNullException.ThrowIfNull(cudaName);
        ArgumentNullException.ThrowIfNull(expectedHelper);

        var result = TranspileGlobalKernel($$"""
            int i = (int)CudaCalls.threadIdx.x;
            float sinVal;
            float cosVal;
            CudaFloatFtz.{{cudaName}}(a[i], out sinVal, out cosVal);
            output[i] = sinVal + cosVal;
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"void {expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains($"{cudaName}(csharp2cuda_ftz_f32(x), &s, &c);", result.Source, StringComparison.Ordinal);
        Assert.Contains("&(sinVal)", result.Source, StringComparison.Ordinal);
        Assert.Contains("&(cosVal)", result.Source, StringComparison.Ordinal);
        Assert.Contains("((float*)(", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("CudaFloatFtz.__fadd2_rn(a[i], b[i])", "csharp2cuda_ftz_fadd2_rn", "csharp2cuda_ftz_fadd_rn", "add.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd2_rz(a[i], b[i])", "csharp2cuda_ftz_fadd2_rz", "csharp2cuda_ftz_fadd_rz", "add.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd2_ru(a[i], b[i])", "csharp2cuda_ftz_fadd2_ru", "csharp2cuda_ftz_fadd_ru", "add.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fadd2_rd(a[i], b[i])", "csharp2cuda_ftz_fadd2_rd", "csharp2cuda_ftz_fadd_rd", "add.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul2_rn(a[i], b[i])", "csharp2cuda_ftz_fmul2_rn", "csharp2cuda_ftz_fmul_rn", "mul.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul2_rz(a[i], b[i])", "csharp2cuda_ftz_fmul2_rz", "csharp2cuda_ftz_fmul_rz", "mul.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul2_ru(a[i], b[i])", "csharp2cuda_ftz_fmul2_ru", "csharp2cuda_ftz_fmul_ru", "mul.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__fmul2_rd(a[i], b[i])", "csharp2cuda_ftz_fmul2_rd", "csharp2cuda_ftz_fmul_rd", "mul.rm.ftz.f32")]
    [InlineData("CudaFloatFtz.__ffma2_rn(a[i], b[i], c[i])", "csharp2cuda_ftz_ffma2_rn", "csharp2cuda_ftz_fmaf_rn", "fma.rn.ftz.f32")]
    [InlineData("CudaFloatFtz.__ffma2_rz(a[i], b[i], c[i])", "csharp2cuda_ftz_ffma2_rz", "csharp2cuda_ftz_fmaf_rz", "fma.rz.ftz.f32")]
    [InlineData("CudaFloatFtz.__ffma2_ru(a[i], b[i], c[i])", "csharp2cuda_ftz_ffma2_ru", "csharp2cuda_ftz_fmaf_ru", "fma.rp.ftz.f32")]
    [InlineData("CudaFloatFtz.__ffma2_rd(a[i], b[i], c[i])", "csharp2cuda_ftz_ffma2_rd", "csharp2cuda_ftz_fmaf_rd", "fma.rm.ftz.f32")]
    public void Float2OperationsUseScalarFtzHelpersWithoutPackedF32x2Ptx(
        string callExpression,
        string expectedVectorHelper,
        string expectedScalarHelper,
        string expectedScalarPtx)
    {
        ArgumentNullException.ThrowIfNull(callExpression);
        ArgumentNullException.ThrowIfNull(expectedVectorHelper);
        ArgumentNullException.ThrowIfNull(expectedScalarHelper);
        ArgumentNullException.ThrowIfNull(expectedScalarPtx);

        var result = TranspileGlobalKernel(
            $$"""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = {{callExpression}};
            """,
            "float2* a, float2* b, float2* c, float2* output");

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedVectorHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains($"{expectedScalarHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains(expectedScalarPtx, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(".f32x2", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("float2Out[i] = CudaFloatFtz.cuCaddf(a[i], b[i]);", "csharp2cuda_ftz_cuCaddf", "add.rn.ftz.f32")]
    [InlineData("float2Out[i] = CudaFloatFtz.cuCsubf(a[i], b[i]);", "csharp2cuda_ftz_cuCsubf", "sub.rn.ftz.f32")]
    [InlineData("float2Out[i] = CudaFloatFtz.cuCmulf(a[i], b[i]);", "csharp2cuda_ftz_cuCmulf", "mul.rn.ftz.f32")]
    [InlineData("float2Out[i] = CudaFloatFtz.cuCfmaf(a[i], b[i], c[i]);", "csharp2cuda_ftz_cuCfmaf", "mul.rn.ftz.f32")]
    [InlineData("float2Out[i] = CudaFloatFtz.cuCdivf(a[i], b[i]);", "csharp2cuda_ftz_cuCdivf", "#include <cuComplex.h>")]
    [InlineData("floatOut[i] = CudaFloatFtz.cuCabsf(a[i]);", "csharp2cuda_ftz_cuCabsf", "csharp2cuda_ftz_f32(")]
    [InlineData("float2Out[i] = CudaFloatFtz.cuComplexDoubleToFloat(d[i]);", "csharp2cuda_ftz_cuComplexDoubleToFloat", "csharp2cuda_ftz_double2float_rn(")]
    [InlineData("double2Out[i] = CudaFloatFtz.cuComplexFloatToDouble(a[i]);", "csharp2cuda_ftz_cuComplexFloatToDouble", "csharp2cuda_ftz_f32(")]
    public void ComplexOperationsEmitExpectedFtzHelpers(
        string statement,
        string expectedHelper,
        string expectedToken)
    {
        ArgumentNullException.ThrowIfNull(statement);
        ArgumentNullException.ThrowIfNull(expectedHelper);
        ArgumentNullException.ThrowIfNull(expectedToken);

        var result = TranspileGlobalKernel(
            $$"""
            int i = (int)CudaCalls.threadIdx.x;
            {{statement}}
            """,
            "float2* a, float2* b, float2* c, double2* d, float2* float2Out, double2* double2Out, float* floatOut");

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains(expectedToken, result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void ComplexDivisionIncludesCuComplexHeaderBeforeHelperAndMulFmaEmitStepByStepFtzHelpers()
    {
        var result = TranspileGlobalKernel(
            """
            int i = (int)CudaCalls.threadIdx.x;
            float2 m = CudaFloatFtz.cuCmulf(a[i], b[i]);
            float2 f = CudaFloatFtz.cuCfmaf(a[i], b[i], c[i]);
            output[i] = CudaFloatFtz.cuCdivf(m, f);
            """,
            "float2* a, float2* b, float2* c, float2* output");

        Assert.True(result.Succeeded, Format(result));
        var includeIndex = result.Source.IndexOf("#include <cuComplex.h>", StringComparison.Ordinal);
        var divHelperIndex = result.Source.IndexOf("csharp2cuda_ftz_cuCdivf", StringComparison.Ordinal);
        Assert.True(includeIndex >= 0, result.Source);
        Assert.True(divHelperIndex > includeIndex, result.Source);
        Assert.Contains("csharp2cuda_ftz_cuCmulf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_cuCfmaf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fmul_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fsub_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("mul.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("add.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("sub.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("normf", "csharp2cuda_ftz_normf")]
    [InlineData("rnormf", "csharp2cuda_ftz_rnormf")]
    public void VectorNormsWithReadOnlySpanEmitFtzLoopHelpers(
        string methodName,
        string expectedHelper)
    {
        ArgumentNullException.ThrowIfNull(methodName);
        ArgumentNullException.ThrowIfNull(expectedHelper);

        var result = TranspileGlobalKernel(
            $$"""
            int i = (int)CudaCalls.threadIdx.x;
            var values = new ReadOnlySpan<float>(input, dim);
            output[i] = CudaFloatFtz.{{methodName}}(dim, values);
            """,
            "int dim, float* input, float* output");

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains($"{expectedHelper}(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_double2float_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("for (", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Theory]
    [InlineData("CudaFloatFtz.expf(a[i])", "csharp2cuda_ftz_f32(expf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.logf(a[i])", "csharp2cuda_ftz_f32(logf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.powf(a[i], b[i])", "csharp2cuda_ftz_f32(powf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.__powf(a[i], b[i])", "csharp2cuda_ftz_f32(__powf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.hypotf(a[i], b[i])", "csharp2cuda_ftz_f32(hypotf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.sinf(a[i])", "csharp2cuda_ftz_f32(sinf(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.erff(a[i])", "csharp2cuda_ftz_f32(erff(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.norm3df(a[i], b[i], c[i])", "csharp2cuda_ftz_f32(norm3df(csharp2cuda_ftz_f32(")]
    [InlineData("CudaFloatFtz.cyl_bessel_i0f(a[i])", "csharp2cuda_ftz_f32(cyl_bessel_i0f(csharp2cuda_ftz_f32(")]
    public void RepresentativeMathFastMathAndSpecialFunctionsWrapInputsAndReturn(
        string callExpression,
        string expectedCallPrefix)
    {
        ArgumentNullException.ThrowIfNull(callExpression);
        ArgumentNullException.ThrowIfNull(expectedCallPrefix);

        var result = TranspileGlobalKernel($$"""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = {{callExpression}};
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains(expectedCallPrefix, result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void MarkedMethodEmitsIdenticalFtzHelpersAndExactMathGuard()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static float ComputeFtz(float x, float y)
            {
                float sum = CudaFloatFtz.__fadd_rn(x, y);
                float root = CudaFloatFtz.sqrtf(sum);
                float hyp = CudaFloatFtz.__tanhf(root);
                var p = CudaCalls.make_float2(hyp, x);
                var q = CudaCalls.make_float2(y, root);
                var prod = CudaFloatFtz.cuCmulf(p, q);
                return prod.x + prod.y;
            }
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_ftz_fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("add.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fsqrt_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sqrt.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("__tanhf(csharp2cuda_ftz_f32(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_f32(__tanhf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_cuCmulf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("mul.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void MinimalHelperEmissionIncludesOnlyUsedFtzHelper()
    {
        var result = TranspileGlobalKernel("""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = CudaFloatFtz.__fadd_rn(a[i], b[i]);
            """);

        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_ftz_fadd_rn", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_normf", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_cuCdivf", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_sincosf", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_ftz_cuCmulf", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cuComplex.h>", result.Source, StringComparison.Ordinal);
        AssertExactMathGuardAndNoVolatileAsm(result.Source);
    }

    [Fact]
    public void UnknownFtzMethodIsRefusedInCudaGlobalWithCs2Cuda005()
    {
        var result = TranspileGlobalKernel("""
            int i = (int)CudaCalls.threadIdx.x;
            output[i] = CudaFloatFtz.unknown_ftz_op(a[i]);
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.DoesNotContain("unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownFtzMethodIsRefusedInMarkedMethodWithCs2Cuda061()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static float UnknownFtz(float x) => CudaFloatFtz.unknown_ftz_op(x);
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.DoesNotContain("unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MetadataRegistersAll149DocumentedFtzCudaNamesAndRejectsUnknowns()
    {
        Assert.Equal(149, DocumentedFtzCudaNames.Length);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        foreach (var name in DocumentedFtzCudaNames)
        {
            Assert.True(seen.Add(name), $"Duplicate FTZ CUDA name in test table: {name}");
            Assert.True(CudaFloatFtzMetadata.IsSupported(name), $"Expected CudaFloatFtzMetadata.IsSupported(\"{name}\") to be true.");
        }

        Assert.False(CudaFloatFtzMetadata.IsSupported("unknown_ftz_op"));
        Assert.False(CudaFloatFtzMetadata.IsSupported(string.Empty));
        Assert.False(CudaFloatFtzMetadata.IsSupported("-ftz=true"));
        Assert.False(CudaFloatFtzMetadata.IsSupported("fmodf"));
    }

    private static CudaTranspilationResult TranspileGlobalKernel(
        string body,
        string parameters = "float* a, float* b, float* c, float* output") =>
        CudaTestCompiler.Transpile(
            FunctionsStubs + $$"""

            [TranspileToCUDA]
            public static unsafe class GlobalFtzModule
            {
                [CudaGlobal(Name = "k")]
                public static void K({{parameters}})
                {
                    {{body}}
                }
            }
            """,
            new CudaTranspilationOptions { EmitLineDirectives = false });

    private static CudaTranspilationResult TranspileMarkedMethods(string methods) =>
        CudaTestCompiler.Transpile(
            FunctionsStubs + $$"""

            public static unsafe class MarkedFtzModule
            {
                {{methods}}
            }
            """,
            new CudaTranspilationOptions { EmitLineDirectives = false });

    private static void AssertExactMathGuardAndNoVolatileAsm(string source)
    {
        Assert.Contains(ExpectedExactMathGuard, source, StringComparison.Ordinal);
        const string helperStartMarker = "#ifndef CSHARP2CUDA_FLOAT_FTZ_HELPERS";
        const string helperEndMarker = "\n#endif";
        var startIndex = source.IndexOf(helperStartMarker, StringComparison.Ordinal);
        Assert.True(startIndex >= 0, source);
        var endIndex = source.IndexOf(helperEndMarker, startIndex, StringComparison.Ordinal);
        Assert.True(endIndex > startIndex, source);
        var helperBlock = source[startIndex..(endIndex + helperEndMarker.Length)];
        Assert.DoesNotContain("asm volatile", helperBlock, StringComparison.Ordinal);
    }

    private static string Format(CudaTranspilationResult result)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (!first)
            {
                builder.AppendLine();
            }

            first = false;
            builder.Append(diagnostic.ToString());
        }

        return builder.ToString();
    }
}
