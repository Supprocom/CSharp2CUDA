using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsPatch1And2Tests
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

            [CudaName("cudaRoundMode")]
            public enum cudaRoundMode
            {
                [CudaName("cudaRoundNearest")] cudaRoundNearest = 0,
                [CudaName("cudaRoundZero")] cudaRoundZero = 1,
                [CudaName("cudaRoundPosInf")] cudaRoundPosInf = 2,
                [CudaName("cudaRoundMinInf")] cudaRoundMinInf = 3
            }

            [CudaName("__nv_saturation_t")]
            public enum __nv_saturation_t
            {
                [CudaName("__NV_NOSAT")] __NV_NOSAT = 0,
                [CudaName("__NV_SATFINITE")] __NV_SATFINITE = 1
            }

            [CudaName("__nv_fp8_interpretation_t")]
            public enum __nv_fp8_interpretation_t
            {
                [CudaName("__NV_E4M3")] __NV_E4M3 = 0,
                [CudaName("__NV_E5M2")] __NV_E5M2 = 1
            }

            [CudaName("__nv_fp6_interpretation_t")]
            public enum __nv_fp6_interpretation_t
            {
                [CudaName("__NV_E2M3")] __NV_E2M3 = 0,
                [CudaName("__NV_E3M2")] __NV_E3M2 = 1
            }

            [CudaName("__nv_fp4_interpretation_t")]
            public enum __nv_fp4_interpretation_t
            {
                [CudaName("__NV_E2M1")] __NV_E2M1 = 0
            }

            [CudaName("float2")] public struct float2 { public float x; public float y; }
            [CudaName("float4")] public struct float4 { public float x; public float y; public float z; public float w; }
            [CudaName("double2")] public struct double2 { public double x; public double y; }
            [CudaName("uint3")] public struct uint3 { public uint x; public uint y; public uint z; }

            [CudaName("long4_16a")]
            public struct long4_16a
            {
                private CLong _x;
                private CLong _y;
                private CLong _z;
                private CLong _w;
                [UnscopedRef, CudaName("x")] public ref CLong x => ref _x;
                [UnscopedRef, CudaName("y")] public ref CLong y => ref _y;
                [UnscopedRef, CudaName("z")] public ref CLong z => ref _z;
                [UnscopedRef, CudaName("w")] public ref CLong w => ref _w;
            }

            [CudaName("__half_raw")]
            public struct __half_raw
            {
                public ushort x;
                public static explicit operator Half(__half_raw value) => default;
                public static explicit operator __half_raw(Half value) => default;
                public static bool operator ==(__half_raw left, __half_raw right) => false;
                public static bool operator !=(__half_raw left, __half_raw right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("__half2_raw")]
            public struct __half2_raw
            {
                public ushort x;
                public ushort y;
                public static bool operator ==(__half2_raw left, __half2_raw right) => false;
                public static bool operator !=(__half2_raw left, __half2_raw right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("__nv_bfloat16_raw")]
            public struct __nv_bfloat16_raw
            {
                public ushort x;
                public static bool operator ==(__nv_bfloat16_raw left, __nv_bfloat16_raw right) => false;
                public static bool operator !=(__nv_bfloat16_raw left, __nv_bfloat16_raw right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("__nv_bfloat162_raw")]
            public struct __nv_bfloat162_raw
            {
                public ushort x;
                public ushort y;
                public static bool operator ==(__nv_bfloat162_raw left, __nv_bfloat162_raw right) => false;
                public static bool operator !=(__nv_bfloat162_raw left, __nv_bfloat162_raw right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("__nv_bfloat16")]
            public struct BFloat16
            {
                public BFloat16(__nv_bfloat16_raw value) { }
                public static implicit operator float(BFloat16 value) => 0;
                public static explicit operator BFloat16(float value) => default;
                public static explicit operator BFloat16(int value) => default;
                public static explicit operator Half(BFloat16 value) => default;
                public static explicit operator __nv_bfloat16_raw(BFloat16 value) => default;
                public static explicit operator bool(BFloat16 value) => false;
                public static BFloat16 operator +(BFloat16 value) => value;
                public static BFloat16 operator -(BFloat16 value) => value;
                public static BFloat16 operator ++(BFloat16 value) => value;
                public static BFloat16 operator --(BFloat16 value) => value;
                public static BFloat16 operator +(BFloat16 a, BFloat16 b) => a;
                public static BFloat16 operator -(BFloat16 a, BFloat16 b) => a;
                public static BFloat16 operator *(BFloat16 a, BFloat16 b) => a;
                public static BFloat16 operator /(BFloat16 a, BFloat16 b) => a;
                public static bool operator ==(BFloat16 a, BFloat16 b) => false;
                public static bool operator !=(BFloat16 a, BFloat16 b) => false;
                public static bool operator <(BFloat16 a, BFloat16 b) => false;
                public static bool operator <=(BFloat16 a, BFloat16 b) => false;
                public static bool operator >(BFloat16 a, BFloat16 b) => false;
                public static bool operator >=(BFloat16 a, BFloat16 b) => false;
            }

            [CudaName("__half2")]
            public struct Half2
            {
                public Half x;
                public Half y;
                public Half2(Half x, Half y) { this.x = x; this.y = y; }
                public Half2(__half2_raw value) { x = default; y = default; }
                public static explicit operator Half2(__half2_raw value) => default;
                public static explicit operator __half2_raw(Half2 value) => default;
                public static Half2 operator +(Half2 a, Half2 b) => a;
                public static Half2 operator *(Half2 a, Half2 b) => a;
            }

            [CudaName("__nv_bfloat162")]
            public struct BFloat16x2
            {
                public BFloat16 x;
                public BFloat16 y;
                public BFloat16x2(BFloat16 x, BFloat16 y) { this.x = x; this.y = y; }
                public BFloat16x2(__nv_bfloat162_raw value) { x = default; y = default; }
                public static explicit operator BFloat16x2(__nv_bfloat162_raw value) => default;
                public static explicit operator __nv_bfloat162_raw(BFloat16x2 value) => default;
                public static BFloat16x2 operator -(BFloat16x2 a, BFloat16x2 b) => a;
            }

            [CudaName("__nv_tf32")]
            public struct Tf32
            {
                public Tf32() { }
                public Tf32(float value) { }
                [CudaName("operator float")] public static explicit operator float(Tf32 value) => 0;
                [CudaName("operator double")] public static explicit operator double(Tf32 value) => 0;
                [CudaName("operator __half")] public static explicit operator Half(Tf32 value) => default;
                [CudaName("operator __nv_bfloat16")] public static explicit operator BFloat16(Tf32 value) => default;
                [CudaName("operator bool")] public static explicit operator bool(Tf32 value) => false;
                [CudaName("operator signed char")] public static explicit operator sbyte(Tf32 value) => 0;
                [CudaName("operator unsigned char")] public static explicit operator byte(Tf32 value) => 0;
                [CudaName("operator short")] public static explicit operator short(Tf32 value) => 0;
                [CudaName("operator unsigned short")] public static explicit operator ushort(Tf32 value) => 0;
                [CudaName("operator int")] public static explicit operator int(Tf32 value) => 0;
                [CudaName("operator unsigned int")] public static explicit operator uint(Tf32 value) => 0;
                [CudaName("operator long")] public static explicit operator CLong(Tf32 value) => default;
                [CudaName("operator unsigned long")] public static explicit operator CULong(Tf32 value) => default;
                [CudaName("operator long long")] public static explicit operator long(Tf32 value) => 0;
                [CudaName("operator unsigned long long")] public static explicit operator ulong(Tf32 value) => 0;
            }

            [CudaName("__nv_fp8_e4m3")]
            public struct Fp8E4M3
            {
                public Fp8E4M3() { }
                public Fp8E4M3(float value) { }
                public Fp8E4M3(int value) { }
                [CudaName("operator float")] public static explicit operator float(Fp8E4M3 v) => 0;
                [CudaName("operator __half")] public static explicit operator Half(Fp8E4M3 v) => default;
                [CudaName("operator __nv_bfloat16")] public static explicit operator BFloat16(Fp8E4M3 v) => default;
            }

            [CudaName("__nv_fp8x2_e4m3")]
            public struct Fp8E4M3x2
            {
                public Fp8E4M3x2(float2 f) { }
                [CudaName("operator float2")] public static explicit operator float2(Fp8E4M3x2 v) => default;
                [CudaName("operator __half2")] public static explicit operator Half2(Fp8E4M3x2 v) => default;
                [CudaName("operator __nv_bfloat162")] public static explicit operator BFloat16x2(Fp8E4M3x2 v) => default;
            }

            [CudaName("__nv_fp8x4_e4m3")]
            public struct Fp8E4M3x4
            {
                public Fp8E4M3x4(float4 f) { }
                [CudaName("operator float4")] public static explicit operator float4(Fp8E4M3x4 v) => default;
            }

            [CudaName("__nv_fp6_e2m3")]
            public struct Fp6E2M3
            {
                public Fp6E2M3(float value) { }
            }

            [CudaName("__nv_fp4_e2m1")]
            public struct Fp4E2M1
            {
                public Fp4E2M1(float value) { }
            }

            public static class CudaCalls
            {
                [CudaName("CUDART_INF_FP16")] public static Half CUDART_INF_FP16 { get; }
                [CudaName("CUDART_INF_BF16")] public static BFloat16 CUDART_INF_BF16 { get; }
                [CudaName("cuCadd")] public static double2 cuCadd(double2 a, double2 b) => default;
                [CudaName("__hadd")] public static Half __hadd(Half a, Half b) => default;
                [CudaName("h2exp")] public static Half2 h2exp(Half2 a) => default;
                [CudaName("__nv_cvt_float_to_e8m0")]
                public static byte __nv_cvt_float_to_e8m0(float x, __nv_saturation_t sat, cudaRoundMode mode) => 0;
                [CudaName("__nv_cvt_float_to_ue5m3")]
                public static byte __nv_cvt_float_to_ue5m3(float x, __nv_saturation_t sat, cudaRoundMode mode) => 0;
                [CudaName("__nv_cvt_float_to_fp6")]
                public static byte __nv_cvt_float_to_fp6(float x, __nv_fp6_interpretation_t interp, cudaRoundMode mode) => 0;
                [CudaName("__nv_cvt_float_to_fp4")]
                public static byte __nv_cvt_float_to_fp4(float x, __nv_fp4_interpretation_t interp, cudaRoundMode mode) => 0;
                [CudaName("make_half2")] public static Half2 make_half2(Half a, Half b) => default;
                [CudaName("make_bfloat162")] public static BFloat16x2 make_bfloat162(BFloat16 a, BFloat16 b) => default;
                [CudaName("__ldg")] public static BFloat16 __ldg(ref readonly BFloat16 p) => default;
            }
        }
        """;

    [Fact]
    public void BFloat16AndHalf2OperatorsAndConversionsEmitBuiltInCpp()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class Bf16Module
            {
                [CudaGlobal(Name = "k")]
                public static void K(BFloat16* output, float x, __nv_bfloat16_raw raw, __half2_raw hraw)
                {
                    var a = (BFloat16)x;
                    var b = new BFloat16(raw);
                    var c = -(a + b) * (a - b) / a;
                    c += a;
                    c++;
                    bool eq = a == b && a < b && (bool)c;
                    var h2 = new Half2(hraw);
                    h2 = h2 + h2 * h2;
                    var bf2 = new BFloat16x2(a, b);
                    bf2 = bf2 - bf2;
                    output[0] = eq ? c : (BFloat16)(float)a;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__nv_bfloat16>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<bool>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<float>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_bfloat16(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__half2(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_bfloat162(", result.Source, StringComparison.Ordinal);
        Assert.Contains(") + (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") - (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") * (", result.Source, StringComparison.Ordinal);
        Assert.Contains(") / (", result.Source, StringComparison.Ordinal);
        Assert.Contains(")++", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Tf32AndSmallFloatConstructorsAndConversionsEmitStaticCast()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class SmallFloatModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* output, float x, float2 f2, float4 f4)
                {
                    var t = new Tf32(x);
                    var e = new Fp8E4M3(x);
                    var e2 = new Fp8E4M3x2(f2);
                    var e4 = new Fp8E4M3x4(f4);
                    var p6 = new Fp6E2M3(x);
                    var p4 = new Fp4E2M1(x);
                    _ = p6;
                    _ = p4;
                    long ll = (long)t;
                    ulong ull = (ulong)t;
                    CLong cl = (CLong)t;
                    CULong cul = (CULong)t;
                    Half h = (Half)e;
                    BFloat16 bf = (BFloat16)e;
                    float2 rf2 = (float2)e2;
                    Half2 rh2 = (Half2)e2;
                    BFloat16x2 rbf2 = (BFloat16x2)e2;
                    float4 rf4 = (float4)e4;
                    output[0] = (float)t + (float)e + (float)ll + (float)ull + (float)cl.Value + (float)cul.Value + (float)bf + rf2.x + rf4.x;
                    _ = h;
                    _ = rh2;
                    _ = rbf2;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp8.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp6.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp4.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_tf32(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp8_e4m3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp8x2_e4m3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp8x4_e4m3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp6_e2m3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp4_e2m1(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<long long>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<unsigned long long>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<long>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<unsigned long>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__half>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__nv_bfloat16>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<float2>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__half2>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<__nv_bfloat162>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<float4>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StandaloneSaturationEnumIncludesCudaFp8Header()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class SaturationModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    __nv_saturation_t s = __nv_saturation_t.__NV_SATFINITE;
                    output[0] = (int)s;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp8.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__NV_SATFINITE", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void SmallFloatCvtE8M0Ue5M3Fp6Fp4AndRawAndConstantsIncludeHeaders()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class HeadersModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(byte* output, float x, double2 z, __half_raw a, __half_raw b, long4_16a v, BFloat16* bp)
                {
                    output[0] = CudaCalls.__nv_cvt_float_to_e8m0(x, __nv_saturation_t.__NV_SATFINITE, cudaRoundMode.cudaRoundPosInf);
                    output[1] = CudaCalls.__nv_cvt_float_to_ue5m3(x, __nv_saturation_t.__NV_NOSAT, cudaRoundMode.cudaRoundNearest);
                    output[2] = CudaCalls.__nv_cvt_float_to_fp6(x, __nv_fp6_interpretation_t.__NV_E2M3, cudaRoundMode.cudaRoundZero);
                    output[3] = CudaCalls.__nv_cvt_float_to_fp4(x, __nv_fp4_interpretation_t.__NV_E2M1, cudaRoundMode.cudaRoundMinInf);
                    var sum = CudaCalls.cuCadd(z, z);
                    var h = CudaCalls.__hadd(CudaCalls.CUDART_INF_FP16, (Half)a);
                    var h2 = CudaCalls.h2exp(CudaCalls.make_half2(h, h));
                    var bf = CudaCalls.__ldg(in bp[0]);
                    var bf2 = CudaCalls.make_bfloat162(bf, CudaCalls.CUDART_INF_BF16);
                    bool same = a.x == b.x;
                    v.x = new System.Runtime.InteropServices.CLong(5);
                    if (same && sum.x > 0 && h2.x > (Half)0 && bf2.x == bf && v.x.Value == 5)
                        output[4] = 1;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp8.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp6.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp4.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuComplex.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_cvt_float_to_e8m0(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_cvt_float_to_ue5m3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__NV_E2M3", result.Source, StringComparison.Ordinal);
        Assert.Contains("__NV_E2M1", result.Source, StringComparison.Ordinal);
        Assert.Contains("CUDART_INF_FP16", result.Source, StringComparison.Ordinal);
        Assert.Contains("CUDART_INF_BF16", result.Source, StringComparison.Ordinal);
        Assert.Contains("(v).x", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RawHalfOnlyIncludesCudaFp16Header()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class RawHalfModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, __half_raw a, __half_raw b)
                {
                    output[0] = a.x == b.x ? 1 : 0;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RawBFloat16OnlyIncludesCudaBf16Header()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class RawBf16Module
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, __nv_bfloat16_raw a, __nv_bfloat16_raw b)
                {
                    output[0] = a.x != b.x ? 1 : 0;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_bf16.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RawHalfEqualityOperatorIsRefused()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class RawHalfOpRefusedModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, __half_raw a, __half_raw b)
                {
                    output[0] = a == b ? 1 : 0;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.False(result.Succeeded);
    }

    [Fact]
    public void RawBFloat16InequalityOperatorIsRefused()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{Stubs}}

            [TranspileToCUDA]
            public static unsafe class RawBf16OpRefusedModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, __nv_bfloat16_raw a, __nv_bfloat16_raw b)
                {
                    output[0] = a != b ? 1 : 0;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.False(result.Succeeded);
    }
}
