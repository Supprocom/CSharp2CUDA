using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsLowererPerfRegressionTests
{
    private const string Stubs = """
        using System;
        using System.Runtime.CompilerServices;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor)]
            public sealed class CudaConstevalAttribute : Attribute;

            [CudaName("__cluster_dims__")]
            [AttributeUsage(AttributeTargets.Method)]
            public sealed class ClusterDimsAttribute : Attribute
            {
                public ClusterDimsAttribute() { }
                public ClusterDimsAttribute(uint x) : this(x, 1, 1) { }
                public ClusterDimsAttribute(uint x, uint y) : this(x, y, 1) { }
                public ClusterDimsAttribute(uint x, uint y, uint z)
                {
                    X = x;
                    Y = y;
                    Z = z;
                }

                public uint X { get; }
                public uint Y { get; }
                public uint Z { get; }
            }

            [CudaName("cutile::hint")]
            [AttributeUsage(AttributeTargets.Method, AllowMultiple = true)]
            public sealed class CutileHintAttribute(int arch) : Attribute
            {
                public int Arch { get; } = arch;
                public int NumCtaInCga { get; set; }
                public int Occupancy { get; set; }
                public int NumWorkerWarpsPerCta { get; set; }
                public int Latency { get; set; }
                public bool AllowTma { get; set; } = true;
            }

            [CudaName("dim3")]
            public struct dim3
            {
                public uint x;
                public uint y;
                public uint z;
                public dim3(uint x) { this.x = x; y = 1; z = 1; }
                public dim3(uint x, uint y, uint z = 1) { this.x = x; this.y = y; this.z = z; }
                [CudaName("dim3")] public static implicit operator dim3(uint x) => new(x);
            }

            [CudaName("*")]
            public struct ptr<T>;

            [CudaName("cuFloatComplex")]
            public struct cuFloatComplex
            {
                public float x;
                public float y;
            }

            [CudaName("cuda::std::complex<float>")]
            public struct CudaComplexFloat
            {
                public float re;
                public float im;
                public CudaComplexFloat(float re, float im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly float real() => re;
                [CudaName("imag")] public readonly float imag() => im;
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
                public static implicit operator __float128(double value) => default;
                public static explicit operator double(__float128 value) => 0d;
            }

            [CudaName("cuda::aligned_size_t")]
            public readonly struct aligned_size_t
            {
                public aligned_size_t([CudaTemplateArgument] nuint align, nuint size) { }
            }

            public static class CudaCalls
            {
                [CudaName("atomicAdd")]
                public static int atomicAdd(ref int address, int val) => val;

                [CudaName("make_cuFloatComplex")]
                public static cuFloatComplex make_cuFloatComplex(float r, float i) => new() { x = r, y = i };

                [CudaName("cuCaddf")]
                public static cuFloatComplex cuCaddf(cuFloatComplex a, cuFloatComplex b) => a;

                [CudaName("__nv_fp128_add")]
                public static __float128 __nv_fp128_add(__float128 a, __float128 b) => a;

                [CudaName("__float2half")]
                public static Half __float2half(float value) => default;

                [CudaName("__half2float")]
                public static float __half2float(Half value) => 0f;

                [CudaName("log_value")]
                public static int log_value(int value, [CallerLineNumber] int line = 0) => value + line;

                [CudaName("shift_val")]
                public static int shift_val([CudaTemplateArgument] int shift, int value) => value << shift;

                [CudaName("cudaLaunchAttributeClusterDimension")]
                public static void launch(dim3 grid, dim3 block, dim3 cluster, Action kernel) { }
            }

            public static class ct
            {
                [CudaName("&")]
                public static ptr<T> make_ptr<T>(Memory<T> data) => default;
            }
        }

        internal static class ConstHelpers
        {
            [CudaConsteval]
            public static int Square(int x) => x * x;
        }
        """;

    private static readonly CudaTranspilationOptions Options = new()
    {
        EmitLineDirectives = false,
        NewLine = "\n"
    };

    [Fact]
    public void AtomicsComplexHalfBFloat16AndFp128KernelIsDeterministic()
    {
        var (first, second) = TranspileTwice("""
            [CudaGlobal(Name = "k")]
            public static void K(int* output, float* floats, double* doubles)
            {
                var c1 = CudaCalls.make_cuFloatComplex(floats[0], floats[1]);
                var c2 = CudaCalls.cuCaddf(c1, c1);
                var sc = new CudaComplexFloat(c2.x, c2.y);
                Half h = CudaCalls.__float2half(floats[0]);
                var bf = new BFloat16(CudaCalls.__half2float(h));
                __float128 q = CudaCalls.__nv_fp128_add(doubles[0], doubles[1]);
                doubles[0] = (double)q;
                floats[0] = sc.real() + sc.imag() + (bf.raw == 0 ? 0f : 1f);
                CudaCalls.atomicAdd(ref output[0], 1);
            }
            """);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Contains("#include <cuComplex.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/std/complex>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <crt/device_fp128_functions.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("atomicAdd(", first.Source, StringComparison.Ordinal);
        Assert.Contains("__nv_fp128_add(", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplatesConstevalCallerInfoAndUtf8KernelIsDeterministic()
    {
        var (first, second) = TranspileTwice("""
            [CudaGlobal(Name = "k")]
            public static void K(int* output, nuint bytes)
            {
                var align = new aligned_size_t(size: bytes, align: 16);
                _ = align;
                int shifted = CudaCalls.shift_val(value: 7, shift: 2);
                int logged = CudaCalls.log_value(shifted);
                int sq = ConstHelpers.Square(5);
                ReadOnlySpan<byte> text = "hé"u8;
                ReadOnlySpan<byte> empty = ""u8;
                output[0] = logged + sq + text[1] + empty.Length;
            }
            """);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Matches(@"cuda::aligned_size_t<16(u|ull)?>", first.Source);
        Assert.Contains("shift_val<2>(", first.Source, StringComparison.Ordinal);
        Assert.Contains("log_value(((int)(shifted)))", first.Source, StringComparison.Ordinal);
        Assert.Contains("25", first.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Square", first.Source, StringComparison.Ordinal);
        Assert.Contains("[3] = { 0x68, 0xc3, 0xa9 };", first.Source, StringComparison.Ordinal);
        Assert.Contains("[1] = { 0 };", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ClusterTileCutileHintsAndDeviceVariablesAreDeterministic()
    {
        var (first, second) = TranspileTwice("""
            [CudaConstant]
            private static readonly int[] Table = [1, 2, 3, 4];

            [CudaDeviceMemory]
            private static int Counter = 5;

            [CudaDevice(Tile = true)]
            [CutileHint(900, AllowTma = true)]
            public static int TileHelper(int x) => x + Table[0];

            [CudaGlobal(Name = "tile_k", Tile = true)]
            [CutileHint(100, NumCtaInCga = 2, Occupancy = 4, AllowTma = false)]
            public static void TileKernel(int* output)
            {
                output[0] = TileHelper(Counter);
            }

            [CudaGlobal(Name = "cluster_child")]
            [ClusterDims(2, 1, 1)]
            public static void ClusterChild(int* output)
            {
                output[0] = Table[1];
            }

            [CudaGlobal(Name = "launcher")]
            public static void Launcher(int* output)
            {
                CudaCalls.launch(new dim3(2u), new dim3(1u), new dim3(z: 1u, y: 1u, x: 2u), () => ClusterChild(output));
            }
            """);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Contains("__constant__ int Table[4]", first.Source, StringComparison.Ordinal);
        Assert.Contains("[[cutile::hint(900, allow_tma=true)]]\n__tile__ int TileHelper(", first.Source, StringComparison.Ordinal);
        Assert.Contains("[[cutile::hint(100, num_cta_in_cga=2, occupancy=4, allow_tma=false)]]\n__tile_global__ void tile_k(", first.Source, StringComparison.Ordinal);
        Assert.Contains("void __cluster_dims__(2, 1, 1) cluster_child(", first.Source, StringComparison.Ordinal);
        Assert.Contains("cluster_child<<<", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InlineAsmOperandOrderingAndSectionsAreDeterministic()
    {
        var (first, second) = TranspileTwice("""
            [CudaDevice, CudaAsm("add.u32 %0, %1, %2;", Volatile = true, Clobbers = new[] { "memory" })]
            private static void AddAsm(
                [CudaAsmOperand("r")] uint a,
                [CudaAsmOperand("r")] uint b,
                [CudaAsmOperand("=r")] out uint d) => d = a + b;

            [CudaDevice, CudaAsm("t %0;")]
            private static void InputOnly([CudaAsmOperand("r")] uint a) => _ = a;

            [CudaDevice, CudaAsm("t %0;")]
            private static void OutputOnly([CudaAsmOperand("=r")] out uint d) => d = 0u;

            [CudaDevice, CudaAsm("membar.gl;", Volatile = true, Clobbers = new[] { "memory" })]
            private static void ClobberOnly() { }

            [CudaGlobal(Name = "k")]
            public static void K(uint* output)
            {
                uint d;
                uint e;
                AddAsm(output[0], output[1], out d);
                InputOnly(d);
                OutputOnly(out e);
                ClobberOnly();
                output[0] = d + e;
            }
            """);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Contains("asm volatile(\"add.u32 %0, %1, %2;\" : \"=r\"(*d) : \"r\"(a), \"r\"(b) : \"memory\");", first.Source, StringComparison.Ordinal);
        Assert.Contains("asm(\"t %0;\" : : \"r\"(a));", first.Source, StringComparison.Ordinal);
        Assert.Contains("asm(\"t %0;\" : \"=r\"(*d));", first.Source, StringComparison.Ordinal);
        Assert.Contains("asm volatile(\"membar.gl;\" : : : \"memory\");", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MemoryPtrHelperAndOutOfOrderDim3AreDeterministic()
    {
        var (first, second) = TranspileTwice("""
            [CudaGlobal(Name = "k", Tile = true)]
            public static void K(Memory<float> data, uint* output)
            {
                var p = ct.make_ptr(data);
                var d = new dim3(z: 3u, y: 2u, x: 1u);
                output[0] = d.x + d.y + d.z;
                _ = p;
            }
            """);

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Contains("dim3(((unsigned int)(1u)), ((unsigned int)(2u)), ((unsigned int)(3u)))", first.Source, StringComparison.Ordinal);
        Assert.Contains("&(data)[0]", first.Source, StringComparison.Ordinal);
    }

    private static (CudaTranspilationResult First, CudaTranspilationResult Second) TranspileTwice(string members)
    {
        var source = Stubs + $$"""

            [TranspileToCUDA]
            public static unsafe class PerfModule
            {
                {{members}}
            }
            """;
        var first = CudaTestCompiler.Transpile(source, Options);
        var second = CudaTestCompiler.Transpile(source, Options);
        return (first, second);
    }
}
