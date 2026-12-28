using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsPatch3To5EdgeTests
{
    private const string Stubs = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [CudaName("cudaStream_t")]
            public struct cudaStream_t
            {
                public nint Value;
            }

            [CudaName("cuda::device::address_space")]
            public enum cuda_device_address_space
            {
                [CudaName("cuda::device::address_space::global")] global = 0,
                [CudaName("cuda::device::address_space::shared")] shared = 1,
                [CudaName("cuda::device::address_space::constant")] constant = 2,
                [CudaName("cuda::device::address_space::local")] local = 3,
                [CudaName("cuda::device::address_space::grid_constant")] grid_constant = 4,
                [CudaName("cuda::device::address_space::cluster_shared")] cluster_shared = 5
            }

            [CudaName("__nv_bfloat16")]
            public struct BFloat16
            {
                public ushort raw;
                public BFloat16(float value) { raw = 0; }
            }

            [CudaName("__float128")]
            public struct __float128
            {
                public ulong lo;
                public ulong hi;
                public static implicit operator __float128(int value) => default;
                public static implicit operator __float128(float value) => default;
                public static implicit operator __float128(double value) => default;
                public static implicit operator __float128(CLong value) => default;
                public static implicit operator __float128(CULong value) => default;
                public static implicit operator __float128(Half value) => default;
                public static implicit operator __float128(BFloat16 value) => default;
                public static explicit operator double(__float128 value) => 0d;
                public static __float128 operator +(__float128 value) => value;
                public static __float128 operator -(__float128 value) => value;
                public static __float128 operator ++(__float128 value) => value;
                public static __float128 operator --(__float128 value) => value;
                public static __float128 operator +(__float128 left, __float128 right) => left;
                public static __float128 operator -(__float128 left, __float128 right) => left;
                public static __float128 operator *(__float128 left, __float128 right) => left;
                public static __float128 operator /(__float128 left, __float128 right) => left;
                public static bool operator ==(__float128 left, __float128 right) => false;
                public static bool operator !=(__float128 left, __float128 right) => false;
                public static bool operator <(__float128 left, __float128 right) => false;
                public static bool operator <=(__float128 left, __float128 right) => false;
                public static bool operator >(__float128 left, __float128 right) => false;
                public static bool operator >=(__float128 left, __float128 right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<float>")]
            public struct CudaComplexFloat
            {
                public float re;
                public float im;
                public CudaComplexFloat(float re) { this.re = re; im = 0f; }
                public CudaComplexFloat(float re, float im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly float real() => re;
                [CudaName("imag")] public readonly float imag() => im;
                public static CudaComplexFloat operator -(CudaComplexFloat value) => value;
                public static CudaComplexFloat operator +(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator +(CudaComplexFloat left, float right) => left;
                public static CudaComplexFloat operator +(float left, CudaComplexFloat right) => right;
                public static CudaComplexFloat operator -(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator *(float left, CudaComplexFloat right) => right;
                public static CudaComplexFloat operator *(CudaComplexFloat left, float right) => left;
                public static CudaComplexFloat operator *(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator /(CudaComplexFloat left, float right) => left;
                public static bool operator ==(CudaComplexFloat left, CudaComplexFloat right) => false;
                public static bool operator !=(CudaComplexFloat left, CudaComplexFloat right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<double>")]
            public struct CudaComplexDouble
            {
                public double re;
                public double im;
                public CudaComplexDouble(double re) { this.re = re; im = 0d; }
                public CudaComplexDouble(double re, double im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly double real() => re;
                [CudaName("imag")] public readonly double imag() => im;
                public static CudaComplexDouble operator +(CudaComplexDouble left, CudaComplexDouble right) => left;
                public static CudaComplexDouble operator +(CudaComplexDouble left, double right) => left;
                public static CudaComplexDouble operator *(double left, CudaComplexDouble right) => right;
                public static CudaComplexDouble operator /(CudaComplexDouble left, double right) => left;
                public static bool operator ==(CudaComplexDouble left, CudaComplexDouble right) => false;
                public static bool operator !=(CudaComplexDouble left, CudaComplexDouble right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<__half>")]
            public struct CudaComplexHalf
            {
                public Half re;
                public Half im;
                public CudaComplexHalf(Half re, Half im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly Half real() => re;
                [CudaName("imag")] public readonly Half imag() => im;
                public static CudaComplexHalf operator +(CudaComplexHalf left, Half right) => left;
                public static CudaComplexHalf operator *(Half left, CudaComplexHalf right) => right;
                public static CudaComplexHalf operator /(CudaComplexHalf left, Half right) => left;
            }

            [CudaName("cuda::std::complex<__nv_bfloat16>")]
            public struct CudaComplexBFloat16
            {
                public BFloat16 re;
                public BFloat16 im;
                public CudaComplexBFloat16(BFloat16 re, BFloat16 im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly BFloat16 real() => re;
                [CudaName("imag")] public readonly BFloat16 imag() => im;
                public static CudaComplexBFloat16 operator +(CudaComplexBFloat16 left, BFloat16 right) => left;
                public static CudaComplexBFloat16 operator *(BFloat16 left, CudaComplexBFloat16 right) => right;
                public static CudaComplexBFloat16 operator /(CudaComplexBFloat16 left, BFloat16 right) => left;
            }

            [CudaName("cooperative_groups::plus")]
            public struct plus<T> { }

            [CudaName("cooperative_groups::cluster_group")]
            public struct cluster_group
            {
                [CudaName("sync")] public void sync() { }
                [CudaName("map_shared_rank")] public unsafe T* map_shared_rank<T>(T* addr, uint rank) where T : unmanaged => addr;
            }

            [CudaName("cooperative_groups::thread_block")]
            public struct thread_block
            {
                [CudaName("sync")] public void sync() { }
            }

            [CudaName("cudaGraphConditionalHandle")]
            public sealed class cudaGraphConditionalHandle
            {
                public cudaGraphConditionalHandle() { }
                public cudaGraphConditionalHandle(uint defaultValue) { }
            }

            [CudaName("cudaGraphExec_t")]
            public sealed class cudaGraphExec_t
            {
                public cudaGraphExec_t(Action graph) { }
            }

            [CudaName("CUtensorMap")]
            public struct CUtensorMap { public ulong opaque; }

            [CudaName("__mbarrier_t")]
            public struct __mbarrier_t { public ulong state; }

            [CudaName("__mbarrier_token_t")]
            public struct __mbarrier_token_t { public ulong token; }

            [CudaName("cuda::barrier")]
            public struct CudaBarrier
            {
                [CudaName("init")] public void init(nint expectedCount) { }
                [CudaName("init")] public void init(nint expectedCount, Action completion) { }
            }

            [CudaName("cuda::device::lane_mask")]
            public readonly struct lane_mask
            {
                public lane_mask(uint bits) { }
                [CudaName("all")] public static lane_mask all() => default;
                [CudaName("operator uint32_t")] public static explicit operator uint(lane_mask mask) => 0u;
            }

            [CudaName("cuda::device::warp_shuffle_result")]
            public readonly struct warp_shuffle_result<T>
            {
                public readonly T data;
                public readonly bool pred;
                [CudaName("operator T")] public static implicit operator T(warp_shuffle_result<T> result) => result.data;
            }

            [CudaName("cuda::arch_traits")]
            public readonly struct arch_traits
            {
                [CudaName("max_threads_per_block")] public readonly int max_threads_per_block;
                [CudaName("max_shared_memory_per_block")] public readonly int max_shared_memory_per_block;
                [CudaName("max_cluster_size")] public readonly int max_cluster_size;
                [CudaName("cluster_supported")] public readonly bool cluster_supported;
                [CudaName("cp_async_supported")] public readonly bool cp_async_supported;
            }

            public static unsafe partial class CudaCalls
            {
                [CudaName("__nv_fp128_sin")] public static __float128 __nv_fp128_sin(__float128 a) => a;
                [CudaName("__nv_fp128_exp")] public static __float128 __nv_fp128_exp(__float128 a) => a;
                [CudaName("__nv_fp128_log")] public static __float128 __nv_fp128_log(__float128 a) => a;
                [CudaName("__nv_fp128_pow")] public static __float128 __nv_fp128_pow(__float128 a, __float128 b) => a;
                [CudaName("__nv_fp128_fma")] public static __float128 __nv_fp128_fma(__float128 a, __float128 b, __float128 c) => a;
                [CudaName("__nv_fp128_hypot")] public static __float128 __nv_fp128_hypot(__float128 a, __float128 b) => a;
                [CudaName("__nv_fp128_atanh")] public static __float128 __nv_fp128_atanh(__float128 a) => a;
                [CudaName("__nv_fp128_isnan")] public static int __nv_fp128_isnan(__float128 a) => 0;

                [CudaName("cuda::std::polar")] public static CudaComplexFloat polar(float r, float theta) => default;
                [CudaName("cuda::std::polar")] public static CudaComplexDouble polar(double r, double theta) => default;
                [CudaName("cuda::std::conj")] public static CudaComplexFloat conj(CudaComplexFloat value) => value;
                [CudaName("cuda::std::conj")] public static CudaComplexDouble conj(CudaComplexDouble value) => value;
                [CudaName("cuda::std::conj")] public static CudaComplexHalf conj(CudaComplexHalf value) => value;
                [CudaName("cuda::std::conj")] public static CudaComplexBFloat16 conj(CudaComplexBFloat16 value) => value;
                [CudaName("cuda::std::abs")] public static float abs(CudaComplexFloat value) => 0f;
                [CudaName("cuda::std::abs")] public static double abs(CudaComplexDouble value) => 0d;
                [CudaName("cuda::std::arg")] public static float arg(CudaComplexFloat value) => 0f;
                [CudaName("cuda::std::arg")] public static double arg(CudaComplexDouble value) => 0d;
                [CudaName("cuda::std::norm")] public static float norm(CudaComplexFloat value) => 0f;
                [CudaName("cuda::std::norm")] public static double norm(CudaComplexDouble value) => 0d;
                [CudaName("cuda::std::exp")] public static CudaComplexFloat exp(CudaComplexFloat value) => value;
                [CudaName("cuda::std::exp")] public static CudaComplexDouble exp(CudaComplexDouble value) => value;
                [CudaName("cuda::std::sqrt")] public static CudaComplexFloat sqrt(CudaComplexFloat value) => value;
                [CudaName("cuda::std::sqrt")] public static CudaComplexDouble sqrt(CudaComplexDouble value) => value;
                [CudaName("cuda::std::sin")] public static CudaComplexFloat sin(CudaComplexFloat value) => value;
                [CudaName("cuda::std::sin")] public static CudaComplexDouble sin(CudaComplexDouble value) => value;
                [CudaName("cuda::std::cos")] public static CudaComplexFloat cos(CudaComplexFloat value) => value;
                [CudaName("cuda::std::cos")] public static CudaComplexDouble cos(CudaComplexDouble value) => value;

                [CudaName("cooperative_groups::this_cluster")] public static cluster_group this_cluster() => default;
                [CudaName("cooperative_groups::this_thread_block")] public static thread_block this_thread_block() => default;
                [CudaName("cooperative_groups::reduce_store_async")] public static void reduce_store_async<TGroup, T, TOp>(TGroup group, T* dst, T value, TOp op) where T : unmanaged { }
                [CudaName("cooperative_groups::inclusive_scan_update")] public static T inclusive_scan_update<TGroup, T, TOp>(TGroup group, ref T dst, T value, TOp op) => value;
                [CudaName("cooperative_groups::exclusive_scan_update")] public static T exclusive_scan_update<TGroup, T, TOp>(TGroup group, ref T dst, T value, TOp op) => value;
                [CudaName("cooperative_groups::wait_prior")] public static void wait_prior<TGroup>(TGroup group, nuint n) { }

                [CudaName("cudaGraphSetConditional")] public static void cudaGraphSetConditional(cudaGraphConditionalHandle handle, uint value) { }
                [CudaName("cudaGraphLaunch")] public static int cudaGraphLaunch(cudaGraphExec_t? graphExec, cudaStream_t stream) => 0;
                [CudaName("cudaGridDependencySynchronize")] public static void cudaGridDependencySynchronize() { }
                [CudaName("cudaTriggerProgrammaticLaunchCompletion")] public static void cudaTriggerProgrammaticLaunchCompletion() { }
                [CudaName("printf")] public static int printf(string format, params object[] args) => 0;
                [CudaName("assert")] public static void assert(bool condition) { }
                [CudaName("__brkpt")] public static void __brkpt() { }
                [CudaName("__prof_trigger")] public static void __prof_trigger(int counter) { }

                [CudaName("cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared")]
                public static void cp_async_bulk_tensor_2d_global_to_shared(void* dst, in CUtensorMap map, int c0, int c1, ref CudaBarrier bar) { }
                [CudaName("cuda::device::experimental::fence_proxy_async_shared_cta")] public static void fence_proxy_async_shared_cta() { }
                [CudaName("cuda::ptx::tensormap_replace_global_address")] public static void tensormap_replace_global_address(CUtensorMap* smemDesc, void* newAddr) { }
                [CudaName("__mbarrier_init")] public static void __mbarrier_init(ref __mbarrier_t bar, uint expectedCount) { }
                [CudaName("__mbarrier_arrive")] public static __mbarrier_token_t __mbarrier_arrive(ref __mbarrier_t bar) => default;
                [CudaName("__mbarrier_try_wait_parity")] public static bool __mbarrier_try_wait_parity(ref __mbarrier_t bar, uint phaseParity, uint suspendTimeHint) => false;

                [CudaName("cuda::device::warp_match_all")] public static bool warp_match_all<T>(in T value, lane_mask mask) => false;
                [CudaName("cuda::device::warp_shuffle_down")] public static warp_shuffle_result<T> warp_shuffle_down<T>(in T value, int delta, [CudaTemplateArgument] int width = 32) => default;
                [CudaName("cuda::device::warp_shuffle_up")] public static warp_shuffle_result<T> warp_shuffle_up<T>(in T value, int delta, [CudaTemplateArgument] int width = 32) => default;
                [CudaName("cuda::device::warp_shuffle_xor")] public static warp_shuffle_result<T> warp_shuffle_xor<T>(in T value, int laneMask, [CudaTemplateArgument] int width = 32) => default;
                [CudaName("cuda::device::current_arch_traits")] public static arch_traits current_arch_traits() => default;
                [CudaName("cuda::device::is_address_from")] public static bool is_address_from(void* address, cuda_device_address_space space) => false;
                [CudaName("cuda::std::bit_cast")] public static TTo bit_cast<TTo, TFrom>(TFrom value) => default!;
                [CudaName("cuda::std::assume_aligned")] public static T* assume_aligned<T>([CudaTemplateArgument] nuint alignment, T* address) where T : unmanaged => address;
                [CudaName("cuda::std::terminate")] public static void terminate() { }
                [CudaName("__lanemask_lt")] public static uint __lanemask_lt() => 0u;
            }
        }
        """;

    [Fact]
    public void Float128ComparisonsIncrementDecrementAndUnaryMinusEmitBuiltInOps()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class Float128OperatorsModule
            {
                [CudaGlobal(Name = "fp128_ops")]
                public static void Run(int* flags, __float128 a, __float128 b)
                {
                    __float128 neg = -a;
                    __float128 preInc = ++neg;
                    __float128 postDec = preInc--;
                    __float128 preDec = --b;
                    __float128 postInc = postDec++;
                    int mask = 0;
                    if (postInc < preDec) mask |= 1;
                    if (postInc <= preDec) mask |= 2;
                    if (postInc > preDec) mask |= 4;
                    if (postInc >= preDec) mask |= 8;
                    if (postInc == preDec) mask |= 16;
                    if (postInc != preDec) mask |= 32;
                    flags[0] = mask;
                }
            }
            """);

        AssertSucceeded(result);
        Assert.DoesNotContain("#include <crt/device_fp128_functions.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("(-(a))", result.Source, StringComparison.Ordinal);
        Assert.Contains("preInc = ++(*(", result.Source, StringComparison.Ordinal);
        Assert.Contains("))--;", result.Source, StringComparison.Ordinal);
        Assert.Contains("preDec = --(*(", result.Source, StringComparison.Ordinal);
        Assert.Contains("))++;", result.Source, StringComparison.Ordinal);
        Assert.Contains(") < (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") <= (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") > (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") >= (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") == (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") != (", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Float128ConversionsFromCLongCULongHalfBFloat16AndTranscendentalsWork()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class Float128TranscendentalsModule
            {
                [CudaGlobal(Name = "fp128_math")]
                public static void Run(double* output, int* nanFlag, CLong cl, CULong cul, Half h, BFloat16 bf)
                {
                    __float128 a = cl;
                    __float128 b = cul;
                    __float128 c = h;
                    __float128 d = bf;
                    __float128 s = CudaCalls.__nv_fp128_sin(a);
                    __float128 e = CudaCalls.__nv_fp128_exp(b);
                    __float128 l = CudaCalls.__nv_fp128_log(c);
                    __float128 p = CudaCalls.__nv_fp128_pow(s, d);
                    __float128 f = CudaCalls.__nv_fp128_fma(e, l, p);
                    __float128 hy = CudaCalls.__nv_fp128_hypot(f, c);
                    __float128 at = CudaCalls.__nv_fp128_atanh(hy);
                    nanFlag[0] = CudaCalls.__nv_fp128_isnan(at);
                    output[0] = (double)at;
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <crt/device_fp128_functions.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__float128>(cl)", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__float128>(cul)", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__float128>(h)", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__float128>(bf)", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_sin(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_exp(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_log(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_pow(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_fma(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_hypot(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_atanh(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_isnan(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ComplexFloatAndDoubleMixedScalarOpsAndStdMathFunctionsWork()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class ComplexScalarAndMathModule
            {
                [CudaGlobal(Name = "complex_ops")]
                public static void Run(float* outF, double* outD, float r, float theta, double dr, double dtheta)
                {
                    var zf = CudaCalls.polar(r, theta);
                    var zfMixed = ((zf + 1.0f) * 2.0f) / 3.0f;
                    var zfMath = CudaCalls.cos(CudaCalls.sin(CudaCalls.sqrt(CudaCalls.exp(CudaCalls.conj(zfMixed)))));
                    outF[0] = CudaCalls.abs(zfMath) + CudaCalls.arg(zfMath) + CudaCalls.norm(zfMath);

                    var zd = CudaCalls.polar(dr, dtheta);
                    var zdMixed = (2.0 * (zd + 1.0)) / 3.0;
                    var zdMath = CudaCalls.cos(CudaCalls.sin(CudaCalls.sqrt(CudaCalls.exp(CudaCalls.conj(zdMixed)))));
                    outD[0] = CudaCalls.abs(zdMath) + CudaCalls.arg(zdMath) + CudaCalls.norm(zdMath);
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cuda/std/complex>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::polar(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::conj(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::abs(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::arg(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::norm(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::exp(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::sqrt(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::sin(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::cos(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ComplexHalfAndBFloat16MixedScalarOpsAndConjugateIncludePrecisionHeaders()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class ComplexLowPrecisionModule
            {
                [CudaGlobal(Name = "complex_lp")]
                public static void Run(Half* outH, BFloat16* outB, Half h, BFloat16 b)
                {
                    var zh = new CudaComplexHalf(h, h);
                    var zh2 = CudaCalls.conj((h * (zh + h)) / h);
                    var zb = new CudaComplexBFloat16(b, b);
                    var zb2 = CudaCalls.conj((b * (zb + b)) / b);
                    outH[0] = zh2.real();
                    outB[0] = zb2.imag();
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cuda/std/complex>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::complex<__half>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::complex<__nv_bfloat16>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::conj(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CooperativeGroupsClusterMapSharedRankReduceAndScanUpdatesWork()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class CgEdgeModule
            {
                [CudaGlobal(Name = "cg_edge")]
                public static void Run(int* dst, int* smemPtr, int value)
                {
                    var cluster = CudaCalls.this_cluster();
                    var block = CudaCalls.this_thread_block();
                    int* peer = cluster.map_shared_rank(smemPtr, 0u);
                    var op = default(plus<int>);
                    CudaCalls.reduce_store_async(cluster, dst, value, op);
                    int s1 = CudaCalls.inclusive_scan_update(block, ref dst[0], peer[0], op);
                    int s2 = CudaCalls.exclusive_scan_update(block, ref dst[1], s1, op);
                    CudaCalls.wait_prior(block, 0);
                    cluster.sync();
                    dst[2] = s2;
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups/reduce.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups/scan.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups/memcpy_async.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::this_cluster()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cluster.map_shared_rank(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::reduce_store_async(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::inclusive_scan_update(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::exclusive_scan_update(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::wait_prior(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cluster.sync()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClusterOnlyKernelDoesNotPullOptionalCooperativeGroupsSubHeaders()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class CgClusterOnlyModule
            {
                [CudaGlobal(Name = "cg_cluster_only")]
                public static void Run(int* smemPtr, int* output)
                {
                    var cluster = CudaCalls.this_cluster();
                    int* peer = cluster.map_shared_rank(smemPtr, 1u);
                    cluster.sync();
                    output[0] = peer[0];
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cooperative_groups/reduce.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cooperative_groups/scan.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cooperative_groups/memcpy_async.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DeviceGraphsAndProgrammaticLaunchApisEmitExpectedCalls()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class DeviceGraphsModule
            {
                [CudaGlobal(Name = "graph_launch")]
                public static void Run(cudaStream_t stream, cudaGraphExec_t? graphExec)
                {
                    CudaCalls.cudaGridDependencySynchronize();
                    var defaultHandle = new cudaGraphConditionalHandle();
                    var seededHandle = new cudaGraphConditionalHandle(1u);
                    CudaCalls.cudaGraphSetConditional(defaultHandle, 0u);
                    CudaCalls.cudaGraphSetConditional(seededHandle, 1u);
                    _ = CudaCalls.cudaGraphLaunch(graphExec, stream);
                    CudaCalls.cudaTriggerProgrammaticLaunchCompletion();
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("cudaGridDependencySynchronize()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaTriggerProgrammaticLaunchCompletion()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGraphConditionalHandle defaultHandle = cudaGraphConditionalHandle();", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGraphConditionalHandle seededHandle = cudaGraphConditionalHandle(((unsigned int)(1u)));", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGraphSetConditional(defaultHandle,", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGraphSetConditional(seededHandle,", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGraphLaunch(graphExec, stream)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PrintfPromotionsAssertBreakptAndProfTriggerEmitExactCuda()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static class PrintfAndDebugModule
            {
                [CudaGlobal(Name = "printf_debug")]
                public static void Run(
                    float fVal,
                    short sVal,
                    byte bVal,
                    bool flagVal,
                    int iVal,
                    double dVal)
                {
                    CudaCalls.printf("v=%f %d %d %d %d %f\n", fVal, sVal, bVal, flagVal, iVal, dVal);
                    CudaCalls.assert(flagVal);
                    CudaCalls.__brkpt();
                    CudaCalls.__prof_trigger(2);
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <stdio.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <assert.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("((double)(fVal))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)(sVal))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)(bVal))", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)(flagVal))", result.Source, StringComparison.Ordinal);
        Assert.Contains(", iVal, dVal)", result.Source, StringComparison.Ordinal);
        Assert.Contains("assert(((bool)(flagVal)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("__brkpt()", result.Source, StringComparison.Ordinal);
        Assert.Contains("__prof_trigger(((int)(2)))", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PrintfWithNonConstantFormatStringIsRefusedWithCs2Cuda071()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static class NonConstPrintfModule
            {
                [CudaGlobal(Name = "bad_printf")]
                public static void Run(int x)
                {
                    CudaCalls.printf(x > 0 ? "%d\n" : "%u\n", x);
                }
            }
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA071");
    }

    [Fact]
    public void TmaTensorMapReplaceAndMbarrierPrimitivesEmitExpectedCallsAndHeaders()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class TmaAndMbarrierModule
            {
                [CudaGlobal(Name = "tma_mbar")]
                public static void Run(
                    void* dst,
                    void* nextGlobal,
                    CUtensorMap map,
                    CudaBarrier* bar,
                    __mbarrier_t* mbar,
                    int* readyOut)
                {
                    CudaCalls.__mbarrier_init(ref *mbar, 32u);
                    __mbarrier_token_t token = CudaCalls.__mbarrier_arrive(ref *mbar);
                    _ = token;
                    bool done = CudaCalls.__mbarrier_try_wait_parity(ref *mbar, 0u, 1000u);
                    CudaCalls.tensormap_replace_global_address(&map, nextGlobal);
                    CudaCalls.fence_proxy_async_shared_cta();
                    CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(dst, in map, 0, 16, ref *bar);
                    readyOut[0] = done ? 1 : 0;
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cuda.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/barrier>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/ptx>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_awbarrier_primitives.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__mbarrier_init(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__mbarrier_token_t token = __mbarrier_arrive(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__mbarrier_try_wait_parity(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::ptx::tensormap_replace_global_address(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::experimental::fence_proxy_async_shared_cta()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BarrierInitWithCompletionDelegateIsRefusedWithCs2Cuda073()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class BarrierCompletionModule
            {
                [CudaDevice]
                private static void OnComplete() { }

                [CudaGlobal(Name = "bad_bar_init")]
                public static void Run(CudaBarrier* bar)
                {
                    (*bar).init(32, OnComplete);
                }
            }
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA073");
    }

    [Fact]
    public void LibcuWarpShufflesMatchAllAndLaneMaskLtEmitExactWidths()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class LibcuWarpEdgeModule
            {
                [CudaGlobal(Name = "libcu_warp")]
                public static void Run(int* output)
                {
                    uint ltBits = CudaCalls.__lanemask_lt();
                    var ltMask = new lane_mask(ltBits);
                    int downDefault = CudaCalls.warp_shuffle_down(output[0], 1);
                    var downExplicit = CudaCalls.warp_shuffle_down(output[0], 1, 16);
                    int upDefault = CudaCalls.warp_shuffle_up(downDefault, 1);
                    int upExplicit = CudaCalls.warp_shuffle_up(upDefault, 2, 8);
                    int xorDefault = CudaCalls.warp_shuffle_xor(upExplicit, 1);
                    int xorExplicit = CudaCalls.warp_shuffle_xor(xorDefault, 1, 4);
                    bool matched = CudaCalls.warp_match_all(xorExplicit, ltMask);
                    if (matched && downExplicit.pred)
                        output[0] = downExplicit.data + xorExplicit;
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cuda/warp>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__lanemask_lt()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_down<32>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_down<16>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_up<32>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_up<8>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_xor<32>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_shuffle_xor<4>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::warp_match_all(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<int>(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("static_cast<T>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LibcuArchTraitsAddressSpacesBitCastAssumeAlignedAndTerminateWork()
    {
        var result = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class LibcuDeviceEdgeModule
            {
                [CudaGlobal(Name = "libcu_device")]
                public static void Run(int* output, float* fPtr, long bits, void* anyPtr)
                {
                    var traits = CudaCalls.current_arch_traits();
                    bool addrOk =
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.global) ||
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.shared) ||
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.constant) ||
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.local) ||
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.grid_constant) ||
                        CudaCalls.is_address_from(anyPtr, cuda_device_address_space.cluster_shared);
                    float* aligned = CudaCalls.assume_aligned(32, fPtr);
                    uint rawBits = CudaCalls.bit_cast<uint, float>(aligned[0]);
                    double asDouble = CudaCalls.bit_cast<double, long>(bits);
                    if (addrOk && traits.max_cluster_size > 0 && traits.cp_async_supported && asDouble >= 0.0)
                        output[0] = (int)rawBits + traits.max_shared_memory_per_block;
                    else
                        CudaCalls.terminate();
                }
            }
            """);

        AssertSucceeded(result);
        Assert.Contains("#include <cuda/devices>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/memory>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/std/bit>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/std/memory>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/std/exception>", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::current_arch_traits()", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::global", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::shared", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::constant", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::local", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::grid_constant", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::device::address_space::cluster_shared", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::bit_cast<unsigned int>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::std::bit_cast<double>(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("cuda::std::bit_cast<unsigned int, float>(", result.Source, StringComparison.Ordinal);
        Assert.Matches(@"cuda::std::assume_aligned<32(u|ull)?>\(", result.Source);
        Assert.Contains("cuda::std::terminate()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NonConstantWarpShuffleWidthAndAssumeAlignedRefuseWithCs2Cuda072()
    {
        var badWidth = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class BadShuffleWidthModule
            {
                [CudaGlobal(Name = "bad_shfl")]
                public static void Run(int* output, int runtimeWidth)
                {
                    output[0] = CudaCalls.warp_shuffle_down(output[0], 1, runtimeWidth);
                }
            }
            """);
        CudaTestCompiler.AssertRefused(badWidth, "CS2CUDA072");

        var badAlign = TranspileModule("""
            [TranspileToCUDA]
            public static unsafe class BadAlignModule
            {
                [CudaGlobal(Name = "bad_align")]
                public static void Run(float* ptr, nuint runtimeAlign)
                {
                    float* aligned = CudaCalls.assume_aligned(runtimeAlign, ptr);
                    aligned[0] = 1.0f;
                }
            }
            """);
        CudaTestCompiler.AssertRefused(badAlign, "CS2CUDA072");
    }

    private static CudaTranspilationResult TranspileModule(string moduleCode)
    {
        var source = $$"""
            using System;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            {{moduleCode}}
            """;
        return CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
    }

    private static void AssertSucceeded(CudaTranspilationResult result) =>
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

    private static string FormatDiagnostics(ImmutableArray<Diagnostic> diagnostics)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }
}
