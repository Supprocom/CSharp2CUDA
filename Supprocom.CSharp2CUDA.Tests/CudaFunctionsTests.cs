using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Supprocom.CSharp2CUDA.Functions members are recognized purely from [CudaName] and namespace metadata.
// Zero reference to Supprocom.CSharp2CUDA.Functions; zero compiler flags emitted.
// Translations/CudaFunctionsTests.txt holds the C# and expected CUDA body of every translated case.
public sealed class CudaFunctionsTests
{
    private const string Pairs = nameof(CudaFunctionsTests);

    private const string HalfHeader = "#include <cuda_fp16.h>";
    private const string BFloat16Header = "#include <cuda_bf16.h>";
    private const string AtomicHeader = "#include <cuda/atomic>";

    private const string Stubs = """
        using System;
        using System.Runtime.CompilerServices;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.Method | AttributeTargets.Property | AttributeTargets.Field | AttributeTargets.Struct | AttributeTargets.Class, Inherited = false)]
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

            [CudaName("dim3")]
            public record struct dim3
            {
                public uint x;
                public uint y;
                public uint z;
                public dim3(uint x) { this.x = x; y = 1; z = 1; }
                public dim3(uint x, uint y) { this.x = x; this.y = y; z = 1; }
                public dim3(uint x, uint y, uint z) { this.x = x; this.y = y; this.z = z; }
                [CudaName("dim3")]
                public static implicit operator dim3(uint v) => new(v);
                [CudaName("dim3")]
                public static implicit operator dim3(uint3 v) => new(v.x, v.y, v.z);
                [CudaName("operator uint3")]
                public static implicit operator uint3(dim3 v) => new() { x = v.x, y = v.y, z = v.z };
            }

            [CudaName("__half2")]
            [StructLayout(LayoutKind.Explicit)]
            public record struct Half2
            {
                [FieldOffset(0)] public Half x;
                [FieldOffset(2)] public Half y;
            }

            [CudaName("__nv_bfloat16")]
            [StructLayout(LayoutKind.Sequential)]
            public readonly record struct BFloat16;

            [CudaName("__nv_bfloat162")]
            [StructLayout(LayoutKind.Explicit)]
            public record struct BFloat16x2
            {
                [FieldOffset(0)] public BFloat16 x;
                [FieldOffset(2)] public BFloat16 y;
            }

            [CudaName("cuda::atomic_ref")]
            public readonly ref struct CudaAtomicRef<T> where T : unmanaged
            {
                public CudaAtomicRef(ref T target) { }
                public CudaAtomicRef(ref T target, int scope) { }
                [CudaName("load")] public T load() => default;
                [CudaName("load")] public T load(int order) => default;
                [CudaName("store")] public void store(T desired) { }
                [CudaName("store")] public void store(T desired, int order) { }
                [CudaName("exchange")] public T exchange(T desired) => default;
                [CudaName("exchange")] public T exchange(T desired, int order) => default;
                [CudaName("compare_exchange_weak")] public bool compare_exchange_weak(ref T expected, T desired) => false;
                [CudaName("compare_exchange_weak")] public bool compare_exchange_weak(ref T expected, T desired, int order) => false;
                [CudaName("compare_exchange_weak")] public bool compare_exchange_weak(ref T expected, T desired, int success, int failure) => false;
                [CudaName("compare_exchange_strong")] public bool compare_exchange_strong(ref T expected, T desired) => false;
                [CudaName("compare_exchange_strong")] public bool compare_exchange_strong(ref T expected, T desired, int order) => false;
                [CudaName("compare_exchange_strong")] public bool compare_exchange_strong(ref T expected, T desired, int success, int failure) => false;
                [CudaName("fetch_add")] public T fetch_add(T val) => default;
                [CudaName("fetch_add")] public T fetch_add(T val, int order) => default;
                [CudaName("fetch_sub")] public T fetch_sub(T val) => default;
                [CudaName("fetch_sub")] public T fetch_sub(T val, int order) => default;
                [CudaName("fetch_and")] public T fetch_and(T val) => default;
                [CudaName("fetch_and")] public T fetch_and(T val, int order) => default;
                [CudaName("fetch_or")] public T fetch_or(T val) => default;
                [CudaName("fetch_or")] public T fetch_or(T val, int order) => default;
                [CudaName("fetch_xor")] public T fetch_xor(T val) => default;
                [CudaName("fetch_xor")] public T fetch_xor(T val, int order) => default;
                [CudaName("fetch_min")] public T fetch_min(T val) => default;
                [CudaName("fetch_min")] public T fetch_min(T val, int order) => default;
                [CudaName("fetch_max")] public T fetch_max(T val) => default;
                [CudaName("fetch_max")] public T fetch_max(T val, int order) => default;
            }

            [CudaName("-ftz=false")]
            public static class CudaFloat
            {
                [CudaName("__fadd_rn")] public static float __fadd_rn(float a, float b) => a + b;
            }

            [CudaName("-ftz=true")]
            public static class CudaFloatFtz
            {
                [CudaName("__fadd_rn")] public static float __fadd_rn(float a, float b) => a + b;
                [CudaName("sqrtf")] public static float sqrtf(float x) => x;
                [CudaName("__unknown_ftz_op")] public static float __unknown_ftz_op(float x) => x;
            }

            public static unsafe class CudaCalls
            {
                [CudaName("threadIdx")] public static uint3 threadIdx => default;
                [CudaName("blockIdx")] public static uint3 blockIdx => default;
                [CudaName("blockDim")] public static uint3 blockDim => default;
                [CudaName("gridDim")] public static uint3 gridDim => default;
                [CudaName("warpSize")] public static int warpSize => 32;

                [CudaName("__NV_ATOMIC_RELAXED")] public const int __NV_ATOMIC_RELAXED = 0;
                [CudaName("__NV_ATOMIC_CONSUME")] public const int __NV_ATOMIC_CONSUME = 1;
                [CudaName("__NV_ATOMIC_ACQUIRE")] public const int __NV_ATOMIC_ACQUIRE = 2;
                [CudaName("__NV_ATOMIC_RELEASE")] public const int __NV_ATOMIC_RELEASE = 3;
                [CudaName("__NV_ATOMIC_ACQ_REL")] public const int __NV_ATOMIC_ACQ_REL = 4;
                [CudaName("__NV_ATOMIC_SEQ_CST")] public const int __NV_ATOMIC_SEQ_CST = 5;

                [CudaName("__NV_THREAD_SCOPE_THREAD")] public const int __NV_THREAD_SCOPE_THREAD = 0;
                [CudaName("__NV_THREAD_SCOPE_BLOCK")] public const int __NV_THREAD_SCOPE_BLOCK = 1;
                [CudaName("__NV_THREAD_SCOPE_CLUSTER")] public const int __NV_THREAD_SCOPE_CLUSTER = 2;
                [CudaName("__NV_THREAD_SCOPE_DEVICE")] public const int __NV_THREAD_SCOPE_DEVICE = 3;
                [CudaName("__NV_THREAD_SCOPE_SYSTEM")] public const int __NV_THREAD_SCOPE_SYSTEM = 4;

                [CudaName("__ldg")] public static int __ldg(ref int p) => p;
                [CudaName("__ldcg")] public static int __ldcg(ref int p) => p;
                [CudaName("__ldca")] public static int __ldca(ref int p) => p;
                [CudaName("__ldcs")] public static int __ldcs(ref int p) => p;
                [CudaName("__ldlu")] public static int __ldlu(ref int p) => p;
                [CudaName("__ldcv")] public static int __ldcv(ref int p) => p;
                [CudaName("__stwb")] public static void __stwb(ref int p, int v) { p = v; }
                [CudaName("__stcg")] public static void __stcg(ref int p, int v) { p = v; }
                [CudaName("__stcs")] public static void __stcs(ref int p, int v) { p = v; }
                [CudaName("__stwt")] public static void __stwt(ref int p, int v) { p = v; }
                [CudaName("__trap")] public static void __trap() { }

                [CudaName("lrint")] public static CLong lrint(double x) => new((nint)x);
                [CudaName("lrintf")] public static CLong lrintf(float x) => new((nint)x);
                [CudaName("lround")] public static CLong lround(double x) => new((nint)x);
                [CudaName("lroundf")] public static CLong lroundf(float x) => new((nint)x);
                [CudaName("scalbln")] public static double scalbln(double x, CLong n) => x;
                [CudaName("scalblnf")] public static float scalblnf(float x, CLong n) => x;
                [CudaName("labs")] public static CLong labs(CLong x) => x;
                [CudaName("abs")] public static CLong abs(CLong x) => x;
                [CudaName("min")] public static CLong min(CLong a, CLong b) => a;
                [CudaName("max")] public static CULong max(CULong a, CULong b) => a;

                [CudaName("atomicAdd")] public static int atomicAdd(ref int address, int val) => address;
                [CudaName("atomicAdd")] public static Half atomicAdd(ref Half address, Half val) => address;
                [CudaName("atomicAdd")] public static Half2 atomicAdd(ref Half2 address, Half2 val) => address;
                [CudaName("atomicAdd")] public static BFloat16 atomicAdd(ref BFloat16 address, BFloat16 val) => address;
                [CudaName("atomicAdd")] public static BFloat16x2 atomicAdd(ref BFloat16x2 address, BFloat16x2 val) => address;
                [CudaName("atomicExch")] public static T atomicExch<T>(ref T address, T val) where T : unmanaged => address;
                [CudaName("atomicExch_block")] public static T atomicExch_block<T>(ref T address, T val) where T : unmanaged => address;
                [CudaName("atomicCAS")] public static T atomicCAS<T>(ref T address, T compare, T val) where T : unmanaged => address;
                [CudaName("atomicCAS_block")] public static T atomicCAS_block<T>(ref T address, T compare, T val) where T : unmanaged => address;

                [CudaName("__vadd2")] public static uint __vadd2(uint a, uint b) => a;
                [CudaName("__vsadu4")] public static uint __vsadu4(uint a, uint b) => a;
                [CudaName("__vcmpeq2")] public static uint __vcmpeq2(uint a, uint b) => a;

                [CudaName("__float2bfloat16")] public static BFloat16 __float2bfloat16(float a) => default;
                [CudaName("__bfloat162float")] public static float __bfloat162float(BFloat16 a) => 0f;

                [CudaName("__nv_atomic_load")] public static void __nv_atomic_load<T>(ref T address, out T ret, int order, int scope) where T : unmanaged { ret = default; }
                [CudaName("__nv_atomic_load")] public static void __nv_atomic_load(ref int* address, out int* ret, int order, int scope) { ret = null; }
                [CudaName("__nv_atomic_load_n")] public static T __nv_atomic_load_n<T>(ref T address, int order, int scope) where T : unmanaged => default;
                [CudaName("__nv_atomic_store")] public static void __nv_atomic_store<T>(ref T address, ref T val, int order, int scope) where T : unmanaged { }
                [CudaName("__nv_atomic_store_n")] public static void __nv_atomic_store_n<T>(ref T address, T val, int order, int scope) where T : unmanaged { }
                [CudaName("__nv_atomic_exchange")] public static void __nv_atomic_exchange<T>(ref T address, ref T val, out T ret, int order, int scope) where T : unmanaged { ret = default; }
                [CudaName("__nv_atomic_exchange_n")] public static T __nv_atomic_exchange_n<T>(ref T address, T val, int order, int scope) where T : unmanaged => default;
                [CudaName("__nv_atomic_compare_exchange")] public static bool __nv_atomic_compare_exchange<T>(ref T address, ref T expected, ref T desired, bool weak, int success_order, int failure_order, int scope) where T : unmanaged => false;
                [CudaName("__nv_atomic_compare_exchange_n")] public static bool __nv_atomic_compare_exchange_n<T>(ref T address, ref T expected, T desired, bool weak, int success_order, int failure_order, int scope) where T : unmanaged => false;
                [CudaName("__nv_atomic_fetch_add")] public static int __nv_atomic_fetch_add(ref int address, int val, int order, int scope) => 0;
                [CudaName("__nv_atomic_add")] public static void __nv_atomic_add(ref int address, int val, int order, int scope) { }
                [CudaName("__nv_atomic_thread_fence")] public static void __nv_atomic_thread_fence(int order, int scope) { }

                [CudaName("__isGlobal")] public static uint __isGlobal<T>(ref T address) where T : unmanaged => 1u;
                [CudaName("__isShared")] public static uint __isShared(void* address) => 0u;
                [CudaName("__isConstant")] public static uint __isConstant<T>(ref T address) where T : unmanaged => 0u;
                [CudaName("__isGridConstant")] public static uint __isGridConstant(void* address) => 0u;
                [CudaName("__isLocal")] public static uint __isLocal<T>(ref T address) where T : unmanaged => 0u;
                [CudaName("__cvta_generic_to_global")] public static nuint __cvta_generic_to_global(void* address) => (nuint)address;
                [CudaName("__cvta_global_to_generic")] public static void* __cvta_global_to_generic(nuint raw_ptr) => (void*)raw_ptr;

                [CudaName("__assume")] public static void __assume(bool predicate) { }
                [CudaName("__builtin_assume")] public static void __builtin_assume(bool predicate) { }
                [CudaName("__builtin_expect")] public static CLong __builtin_expect(CLong input, CLong expected) => input;
                [CudaName("__builtin_unreachable")] public static void __builtin_unreachable() { }
                [CudaName("__builtin_constant_p")] public static int __builtin_constant_p<T>(T expression) => 0;
                [CudaName("__builtin_assume_aligned")] public static ref T __builtin_assume_aligned<T>(ref T address, nuint align) => ref address;
                [CudaName("__builtin_assume_aligned")] public static ref T __builtin_assume_aligned<T>(ref T address, nuint align, nint offset) => ref address;
                [CudaName("__builtin_assume_aligned")] public static ref int* __builtin_assume_aligned(ref int* address, nuint align) => ref address;
                [CudaName("__builtin_assume_aligned")] public static void* __builtin_assume_aligned(void* address, nuint align) => address;
                [CudaName("__builtin_assume_aligned")] public static void* __builtin_assume_aligned(void* address, nuint align, nint offset) => address;

                [CudaName("<<<grid, block, sharedBytes>>>")] public static void launch(dim3 grid, dim3 block, Action kernel) { }
                [CudaName("<<<grid, block, sharedBytes>>>")] public static void launch(dim3 grid, dim3 block, nuint sharedBytes, Action kernel) { }
                [CudaName("__shared__")] public static ref T shared<T>(string name, [CallerFilePath] string file = "", [CallerMemberName] string member = "") => throw null!;
                [CudaName("__shared__")] public static Span<T> sharedArray<T>(string name, int length, [CallerFilePath] string file = "", [CallerMemberName] string member = "") => default;
                [CudaName("extern __shared__")] public static Span<T> sharedDynamic<T>() => default;
                [CudaName("volatile")] public static int volatileLoad(ref int x) => x;
                [CudaName("volatile")] public static void volatileStore(ref int x, int v) { x = v; }
                [CudaName("volatile")] public static int* volatileLoad(ref int* x) => x;
                [CudaName("volatile")] public static void volatileStore(ref int* x, int* v) { x = v; }

                [CudaName("__future_call")] public static int futureCall(int a, float b) => a;
                [CudaName("__future_opt")] public static int futureOpt(int a, int b = 7, float c = 1.5f) => a + b;
                [CudaName("__future_opt_ext")] public static int futureOptExt(
                    int a,
                    bool flag = true,
                    double d = 2.5,
                    long l = 9,
                    FutureMode mode = FutureMode.Two,
                    CLong cl = default,
                    CULong cul = default,
                    Half h = default,
                    dim3 dim = default) => a;
            }

            public enum FutureMode
            {
                Zero = 0,
                Two = 2
            }
        }
        """;

    private static string ModuleSource(string body) => Stubs + "\n\n" + body;

    public static TheoryData<string> PlainCases() =>
    [
        "properties_and_vectors",
        "dim3_and_conversions",
        "clong_and_culong",
        "ftz_ignored_and_cache_hints",
        "simd_and_legacy_128_atomics",
        "nv_atomic_builtins_and_const_fields",
        "address_space_and_hints",
        "launch_three_and_four_arg",
        "shared_and_volatile",
        "future_generic_call",
        "dim3_initializers",
        "pointer_const_suffix"
    ];

    [Theory]
    [MemberData(nameof(PlainCases))]
    public void TranslatesWithoutHeadersOrFlags(string name)
    {
        var code = CaseBodies[name];
        var result = CudaTestCompiler.Transpile(ModuleSource(code));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        const string floatingPointGuard = """
            #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
            #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
            #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
            #endif
            #endif
            """;
        var withoutGuard = result.Source.Replace(floatingPointGuard.ReplaceLineEndings("\n"), string.Empty, StringComparison.Ordinal);
        Assert.DoesNotContain("-ftz", withoutGuard, StringComparison.Ordinal);
        Assert.DoesNotContain(HalfHeader, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(BFloat16Header, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(AtomicHeader, result.Source, StringComparison.Ordinal);
        var developerCode = result.Source[result.Source.IndexOf("extern \"C\"", StringComparison.Ordinal)..];
        Assert.DoesNotContain("static_assert", developerCode, StringComparison.Ordinal);
        Assert.DoesNotContain("struct float2", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("struct uint3", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("struct dim3", result.Source, StringComparison.Ordinal);
        CudaTranslationPairs.AssertPair(Pairs, name, code, result);
    }

    [Theory]
    [InlineData("half_types_and_atomics", HalfHeader, BFloat16Header, AtomicHeader)]
    [InlineData("bfloat16_types_and_atomics", BFloat16Header, HalfHeader, AtomicHeader)]
    [InlineData("cuda_atomic_ref", AtomicHeader, HalfHeader, BFloat16Header)]
    public void EmitsOnlyRequiredHeader(string name, string required, string absent1, string absent2)
    {
        ArgumentNullException.ThrowIfNull(required);
        var code = CaseBodies[name];
        var result = CudaTestCompiler.Transpile(ModuleSource(code));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.StartsWith(required + "\n\n", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(absent1, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(absent2, result.Source, StringComparison.Ordinal);
        var withoutHeader = result.Source[(required.Length + 2)..];
        var trimmed = new CudaTranspilationResult(withoutHeader, result.Diagnostics, result.RequestedOutputPath, result.EntryPoints);
        CudaTranslationPairs.AssertPair(Pairs, name, code, trimmed);
    }

    [Fact]
    public void TranslatesPopcAndFloat4FromFunctionsNamespace()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            namespace Supprocom.CSharp2CUDA.Functions
            {
                [AttributeUsage(AttributeTargets.Method | AttributeTargets.Struct, Inherited = false)]
                public sealed class CudaNameAttribute(string name) : Attribute
                {
                    public string Name { get; } = name;
                }

                [CudaName("float4")]
                public struct float4
                {
                    public float x;
                    public float y;
                    public float z;
                    public float w;
                }

                public static class CudaCalls
                {
                    [CudaName("__popc")]
                    public static int __popc(uint x) => 0;
                }
            }

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(float4* outp, uint* bits, int* counts)
                {
                    float4 v = new float4 { x = 1f, y = 2f, z = 3f, w = 4f };
                    outp[0] = v;
                    counts[0] = CudaCalls.__popc(bits[0]);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("struct float4", result.Source, StringComparison.Ordinal);
        Assert.Contains("float4*", result.Source, StringComparison.Ordinal);
        Assert.Contains("float4 csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.Contains("__popc(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, [.. PlainCases(), "half_types_and_atomics", "bfloat16_types_and_atomics", "cuda_atomic_ref"]);

    [Fact]
    public void SharedDynamicDoesNotUseZeroLengthView()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(CaseBodies["shared_and_volatile"]));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("_dynamic_shared, 0)", result.Source, StringComparison.Ordinal);
        Assert.Contains("_dynamic_shared, 2147483647)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Dim3InitializersArePreserved()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(CaseBodies["dim3_initializers"]));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(").x);", result.Source, StringComparison.Ordinal);
        Assert.Contains("(*(csharp2cuda_temp_1) = 4u);", result.Source, StringComparison.Ordinal);
        Assert.Contains(").y);", result.Source, StringComparison.Ordinal);
        Assert.Contains("(*(csharp2cuda_temp_2) = 2u);", result.Source, StringComparison.Ordinal);
        Assert.Contains("(*(csharp2cuda_temp_4) = 2u);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PointerRefUsesSuffixConst()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(CaseBodies["pointer_const_suffix"]));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("const int**", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("const volatile int**", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("volatile int**", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* const*", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* const volatile*", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* volatile*", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranslatesFunctionsNamespacePopcAndFloat4()
    {
        var source = """
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            namespace Supprocom.CSharp2CUDA.Functions
            {
                [AttributeUsage(AttributeTargets.Method | AttributeTargets.Struct, Inherited = false)]
                public sealed class CudaNameAttribute(string name) : Attribute
                {
                    public string Name { get; } = name;
                }

                [CudaName("float4")]
                public struct float4
                {
                    public float x;
                    public float y;
                    public float z;
                    public float w;
                }

                public static class CudaCalls
                {
                    [CudaName("__popc")] public static int __popc(uint x) => 0;
                }
            }

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* bits, float4* outp)
                {
                    int c = CudaCalls.__popc(bits[0]);
                    float4 v = new float4 { x = c, y = 1f, z = 2f, w = 3f };
                    outp[0] = v;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("struct float4", result.Source, StringComparison.Ordinal);
        Assert.Contains("__popc(((unsigned int)(", result.Source, StringComparison.Ordinal);
        Assert.Contains("float4*", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RefusesAtomicRefAsGlobalParameter()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class RefusalModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(CudaAtomicRef<int> a) { _ = a.load(); }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.False(result.Succeeded, "Expected CudaAtomicRef<int> global parameter to be refused");
    }

    [Fact]
    public void AssumeAlignedSeparatesConstSlotFromReadOnlyPointee()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int** data, [CudaReadOnly] int** ro, int* outp)
                {
                    int* p = ro[0];
                    ref int* w = ref CudaCalls.__builtin_assume_aligned(ref data[0], 16);
                    ref int* q = ref CudaCalls.__builtin_assume_aligned(ref p, 16);
                    ref int* r = ref CudaCalls.__builtin_assume_aligned(ref ro[0], 16);
                    outp[0] = *w + *q + *r;
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("static_cast<int**>(__builtin_assume_aligned(", result.Source, StringComparison.Ordinal);
        Assert.Contains("int** w =", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<const int**>(__builtin_assume_aligned(", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int** q =", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_cast<const int* const*>(__builtin_assume_aligned(", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* const* r =", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatFtzCallsEmitExactFtzPtxWithGuardIntact()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* f)
                {
                    f[0] = CudaFloatFtz.__fadd_rn(1e-45f, 0f);
                    f[1] = CudaFloatFtz.sqrtf(f[0]);
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("add.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fsqrt_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sqrt.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sqrtf(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownFloatFtzCallIsRefused()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* f)
                {
                    f[0] = CudaFloatFtz.__unknown_ftz_op(f[0]);
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.DoesNotContain("__unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ScopedAtomicRefLocalCopyPreservesScope()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    var b = a;
                    data[1] = b.load();
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::atomic_ref<int, cuda::thread_scope_block> b = a;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ScopedAtomicRefRefusedWhenPassedToHelperOrReassigned()
    {
        var passSource = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaDevice] private static int Read(CudaAtomicRef<int> r) => r.load();
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    data[1] = Read(a);
                }
            }
            """);
        var assignSource = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    var b = new CudaAtomicRef<int>(ref data[1], CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                    a = b;
                    data[2] = a.load();
                }
            }
            """);
        var passInSource = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                static int ReadIn(in CudaAtomicRef<int> r) => r.load();
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    data[1] = ReadIn(in a);
                }
            }
            """);
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(passSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(passInSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(assignSource), "CS2CUDA005");
    }

    [Fact]
    public void ScopedAtomicRefRefusedWhenPassedToReducedExtension()
    {
        var extSource = ModuleSource("""
            public static class AtomicRefExtensions
            {
                public static int ReadExt(this CudaAtomicRef<int> r) => 0;
            }
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    data[1] = a.ReadExt();
                }
            }
            """);
        var indexerSource = ModuleSource("""
            public struct Holder
            {
                public int this[CudaAtomicRef<int> r] => 0;
            }
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    Holder h = default;
                    var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    data[1] = h[a];
                }
            }
            """);
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(extSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(indexerSource), "CS2CUDA005");
    }

    [Fact]
    public void OptionalParametersEmitDefaultValues()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* outp)
                {
                    outp[0] = CudaCalls.futureOpt(outp[0]);
                    outp[1] = CudaCalls.futureOptExt(outp[0]);
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("nullptr", result.Source, StringComparison.Ordinal);
        Assert.Contains("__future_opt(((int)(csharp2cuda_temp_1)), ((int)(7)), ((float)(1.5f)))", result.Source, StringComparison.Ordinal);
        Assert.Contains("__future_opt_ext(((int)(csharp2cuda_temp_4)), ((bool)(true)), ((double)(2.5)), ((long long)(9LL)), 2, long{}, unsigned long{}, __half{}, dim3{})", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("parameter", "public static void K(int* acc) { ref int s = ref CudaCalls.shared<int>(\"acc\"); s = 1; }")]
    [InlineData("local", "public static void K(int* data) { int acc = 0; ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; data[0] = s; }")]
    [InlineData("foreach", "public static void K(int* data) { Span<int> span = new Span<int>(data, 2); foreach (int acc in span) { ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; } }")]
    [InlineData("out_var", "public static void K(int* data) { Set(out var acc); ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; data[0] = s; static void Set(out int v) { v = 1; } }")]
    [InlineData("function", "public static void K(int* data) { ref int s = ref CudaCalls.shared<int>(\"k\"); s = 1; data[0] = s; }")]
    public void SharedNameCollisionIsRefused(string kind, string method)
    {
        var source = ModuleSource($$"""
            [TranspileToCUDA]
            public static unsafe class CollisionModule
            {
                [CudaGlobal(Name = "k")]
                {{method}}
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.False(result.Succeeded, $"{kind}: expected CS2CUDA010");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA010");
    }

    [Fact]
    public void SharedNameDoesNotCollideWithNestedLocalFunctionLocal()
    {
        var source = ModuleSource("""
            [TranspileToCUDA]
            public static unsafe class CollisionModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    ref int s = ref CudaCalls.shared<int>("acc");
                    s = Inner();
                    data[0] = s;
                    static int Inner() { int acc = 7; return acc; }
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
    }

    [Fact]
    public void InstanceRefPropertyAndStaticHalfConstantProperty()
    {
        const string source = """
            using System;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            namespace Supprocom.CSharp2CUDA.Functions
            {
                [AttributeUsage(AttributeTargets.All, Inherited = false)]
                public sealed class CudaNameAttribute(string name) : Attribute
                {
                    public string Name { get; } = name;
                }

                [CudaName("long2")]
                public struct long2
                {
                    private long _x;
                    private long _y;
                    [CudaName("x")] public ref CLong x => throw null!;
                    [CudaName("y")] public ref CLong y => throw null!;
                }

                public static class CudaCalls
                {
                    [CudaName("CUDART_INF_FP16")] public static Half CUDART_INF_FP16 => default;
                }
            }

            [TranspileToCUDA]
            public static unsafe class PropModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(long2* p, Half* h)
                {
                    long2 v = default;
                    v.x = new CLong(5);
                    p[0].y = v.x;
                    h[0] = CudaCalls.CUDART_INF_FP16;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp16.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("(v).x", result.Source, StringComparison.Ordinal);
        Assert.Contains(").y", result.Source, StringComparison.Ordinal);
        Assert.Contains("CUDART_INF_FP16", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("launch_lambda", "CudaCalls.launch(new dim3(1), new dim3(1), () => { });", "CS2CUDA005")]
    [InlineData("launch_non_kernel", "CudaCalls.launch(new dim3(1), new dim3(1), Helper);", "CS2CUDA005")]
    [InlineData("shared_non_const", "CudaCalls.shared<int>(data[0] == 0 ? \"a\" : \"b\") = 1;", "CS2CUDA005")]
    [InlineData("shared_bad_id", "CudaCalls.shared<int>(\"1bad\") = 1;", "CS2CUDA010")]
    [InlineData("shared_array_zero", "var s = CudaCalls.sharedArray<int>(\"s\", 0);", "CS2CUDA005")]
    [InlineData("shared_conflict", "CudaCalls.shared<int>(\"s\") = 1; CudaCalls.shared<float>(\"s\") = 2f;", "CS2CUDA005")]
    [InlineData("local_atomic_add", "int x = 0; CudaCalls.atomicAdd(ref x, 1);", "CS2CUDA005")]
    [InlineData("local_atomic_cas_128", "Wide128 x = default; CudaCalls.atomicCAS(ref x, x, x);", "CS2CUDA005")]
    [InlineData("local_nv_atomic_fetch_add", "int x = 0; CudaCalls.__nv_atomic_fetch_add(ref x, 1, CudaCalls.__NV_ATOMIC_RELAXED, CudaCalls.__NV_THREAD_SCOPE_DEVICE);", "CS2CUDA005")]
    [InlineData("local_nv_atomic_load_n", "int x = 0; _ = CudaCalls.__nv_atomic_load_n(ref x, CudaCalls.__NV_ATOMIC_RELAXED, CudaCalls.__NV_THREAD_SCOPE_DEVICE);", "CS2CUDA005")]
    [InlineData("local_atomic_ref", "int x = 0; var a = new CudaAtomicRef<int>(ref x); _ = a.load();", "CS2CUDA005")]
    [InlineData("local_atomic_ref_direct", "int x = 0; _ = (new CudaAtomicRef<int>(ref x)).load();", "CS2CUDA005")]
    [InlineData("atomic_ref_non_const_scope", "var a = new CudaAtomicRef<int>(ref data[0], data[1]); _ = a.load();", "CS2CUDA005")]
    [InlineData("atomic_ref_bad_scope", "var a = new CudaAtomicRef<int>(ref data[0], 99); _ = a.load();", "CS2CUDA005")]
    [InlineData("atomic_ref_non_const_order", "var a = new CudaAtomicRef<int>(ref data[0]); _ = a.load(data[1]);", "CS2CUDA005")]
    [InlineData("atomic_ref_bad_order", "var a = new CudaAtomicRef<int>(ref data[0]); a.store(1, 9);", "CS2CUDA005")]
    [InlineData("readonly_stwb", "CudaCalls.__stwb(ref ro[0], 1);", "CS2CUDA031")]
    [InlineData("readonly_volatile_store", "CudaCalls.volatileStore(ref ro[0], 1);", "CS2CUDA031")]
    [InlineData("readonly_atomic_add", "CudaCalls.atomicAdd(ref ro[0], 1);", "CS2CUDA031")]
    [InlineData("readonly_nv_atomic_store", "int v = 1; CudaCalls.__nv_atomic_store(ref ro[0], ref v, CudaCalls.__NV_ATOMIC_RELEASE, CudaCalls.__NV_THREAD_SCOPE_DEVICE);", "CS2CUDA031")]
    [InlineData("readonly_nv_atomic_cex_n", "int e = 0; _ = CudaCalls.__nv_atomic_compare_exchange_n(ref ro[0], ref e, 1, false, CudaCalls.__NV_ATOMIC_SEQ_CST, CudaCalls.__NV_ATOMIC_SEQ_CST, CudaCalls.__NV_THREAD_SCOPE_DEVICE);", "CS2CUDA031")]
    [InlineData("readonly_atomic_ref", "var a = new CudaAtomicRef<int>(ref ro[0]); _ = a.load();", "CS2CUDA031")]
    public void RefusesInvalidFunctionsUsage(string caseName, string body, string diagnosticId)
    {
        var source = ModuleSource($$"""
            [StructLayout(LayoutKind.Sequential)]
            public struct Wide128 { public ulong Lo; public ulong Hi; }
            [TranspileToCUDA]
            public static unsafe class RefusalModule
            {
                [CudaDevice] private static void Helper() { }
                [CudaGlobal(Name = "k")]
                public static void K(int* data, [CudaReadOnly] int* ro)
                {
                    {{body}}
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.False(result.Succeeded, $"{caseName}: expected {diagnosticId}");
        CudaTestCompiler.AssertRefused(result, diagnosticId);
    }

    private static readonly Dictionary<string, string> CaseBodies = new(StringComparer.Ordinal)
    {
        ["properties_and_vectors"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* outp)
                {
                    uint id = CudaCalls.threadIdx.x + CudaCalls.blockIdx.x * CudaCalls.blockDim.x + CudaCalls.gridDim.x;
                    int w = CudaCalls.warpSize;
                    float2 v = new float2 { x = 1f, y = 2f };
                    uint3 z = new uint3();
                    outp[id] = v.x + v.y + w + z.x;
                }
            }
            """,
        ["dim3_and_conversions"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* outp)
                {
                    dim3 a = new dim3(4u);
                    dim3 b = new dim3(2u, 3u);
                    dim3 c = new dim3(1u, 2u, 3u);
                    dim3 d = 8u;
                    uint3 u = d;
                    dim3 e = u;
                    outp[0] = a.x + b.y + c.z + e.x;
                }
            }
            """,
        ["clong_and_culong"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(double* outp)
                {
                    CLong n = CudaCalls.lrint(outp[0]);
                    CLong r = CudaCalls.lroundf(1.5f);
                    CLong s = CudaCalls.labs(CudaCalls.abs(CudaCalls.min(n, r)));
                    CULong m = CudaCalls.max(new CULong(2u), new CULong(5u));
                    double y = CudaCalls.scalbln(outp[0], s);
                    float z = CudaCalls.scalblnf(1f, new CLong(2));
                    outp[0] = y + z + (double)s.Value + (double)m.Value;
                }
            }
            """,
        ["ftz_ignored_and_cache_hints"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data, [CudaReadOnly] int* ro, float* f)
                {
                    int v = CudaCalls.__ldg(ref ro[0]) + CudaCalls.__ldcg(ref ro[1]) + CudaCalls.__ldca(ref ro[2]) +
                        CudaCalls.__ldcs(ref ro[3]) + CudaCalls.__ldlu(ref ro[4]) + CudaCalls.__ldcv(ref ro[5]);
                    CudaCalls.__stwb(ref data[0], v);
                    CudaCalls.__stcg(ref data[1], v);
                    CudaCalls.__stcs(ref data[2], v);
                    CudaCalls.__stwt(ref data[3], v);
                    f[0] = CudaFloat.__fadd_rn(1f, 2f) + CudaFloat.__fadd_rn(3f, 4f);
                    if (v < 0) CudaCalls.__trap();
                }
            }
            """,
        ["simd_and_legacy_128_atomics"] = """
            public struct Wide128 { public ulong Lo; public ulong Hi; }
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* data, Wide128* wide)
                {
                    data[0] = CudaCalls.__vadd2(data[1], data[2]) ^ CudaCalls.__vsadu4(data[1], data[2]) ^ CudaCalls.__vcmpeq2(data[1], data[2]);
                    wide[0] = CudaCalls.atomicExch(ref wide[1], wide[2]);
                    wide[3] = CudaCalls.atomicCAS_block(ref wide[1], wide[0], wide[2]);
                }
            }
            """,
        ["nv_atomic_builtins_and_const_fields"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data, [CudaReadOnly] int* ro)
                {
                    int loaded;
                    CudaCalls.__nv_atomic_load(ref ro[0], out loaded, CudaCalls.__NV_ATOMIC_ACQUIRE, CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                    int n = CudaCalls.__nv_atomic_load_n(ref ro[1], CudaCalls.__NV_ATOMIC_RELAXED, CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    int val = loaded + n;
                    CudaCalls.__nv_atomic_store(ref data[0], ref ro[0], CudaCalls.__NV_ATOMIC_RELEASE, CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                    int expected = val;
                    _ = CudaCalls.__nv_atomic_compare_exchange_n(ref data[0], ref expected, 9, false, CudaCalls.__NV_ATOMIC_ACQ_REL, CudaCalls.__NV_ATOMIC_ACQUIRE, CudaCalls.__NV_THREAD_SCOPE_SYSTEM);
                    data[1] = CudaCalls.__nv_atomic_fetch_add(ref data[0], expected, CudaCalls.__NV_ATOMIC_SEQ_CST, CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                    CudaCalls.__nv_atomic_thread_fence(CudaCalls.__NV_ATOMIC_SEQ_CST, CudaCalls.__NV_THREAD_SCOPE_SYSTEM);
                }
            }
            """,
        ["address_space_and_hints"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data, [CudaReadOnly] int* ro)
                {
                    uint flags = CudaCalls.__isGlobal(ref ro[0]) + CudaCalls.__isShared(data) +
                        CudaCalls.__isConstant(ref ro[0]) + CudaCalls.__isGridConstant(ro) + CudaCalls.__isLocal(ref data[0]);
                    nuint raw = CudaCalls.__cvta_generic_to_global(data);
                    void* back = CudaCalls.__cvta_global_to_generic(raw);
                    CudaCalls.__assume(flags != 0);
                    CudaCalls.__builtin_assume(back != null);
                    CLong pred = CudaCalls.__builtin_expect(new CLong((nint)flags), new CLong(1));
                    int isConst = CudaCalls.__builtin_constant_p(flags);
                    ref int aligned = ref CudaCalls.__builtin_assume_aligned(ref data[0], 16, 4);
                    void* paligned = CudaCalls.__builtin_assume_aligned(back, 16);
                    aligned = (int)pred.Value + isConst + (paligned != null ? 1 : 0);
                }
            }
            """,
        ["launch_three_and_four_arg"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "worker")]
                public static void Worker() { }
                [CudaGlobal(Name = "driver")]
                public static void Driver()
                {
                    CudaCalls.launch(new dim3(2u), new dim3(64u), Worker);
                    CudaCalls.launch(new dim3(2u), new dim3(64u), 1024u, Worker);
                }
            }
            """,
        ["shared_and_volatile"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data, [CudaReadOnly] int* ro)
                {
                    ref int s = ref CudaCalls.shared<int>("acc");
                    Span<int> buf = CudaCalls.sharedArray<int>("hist", 8);
                    Span<int> dyn = CudaCalls.sharedDynamic<int>();
                    CudaCalls.atomicAdd(ref s, 1);
                    int r = CudaCalls.volatileLoad(ref ro[0]);
                    CudaCalls.volatileStore(ref data[0], s + r + buf[0] + dyn[0] + dyn.Length);
                }
            }
            """,
        ["future_generic_call"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* outp)
                {
                    outp[0] = CudaCalls.futureCall(outp[0], 1.5f);
                }
            }
            """,
        ["dim3_initializers"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* outp)
                {
                    dim3 a = new dim3 { x = 4u, y = 2u };
                    dim3 b = new dim3(3u) { y = 2u };
                    outp[0] = a.x + a.y + b.x + b.y;
                }
            }
            """,
        ["pointer_const_suffix"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int** data, [CudaReadOnly] int** ro, int* outp)
                {
                    int* loaded;
                    CudaCalls.__nv_atomic_load(ref data[0], out loaded, CudaCalls.__NV_ATOMIC_ACQUIRE, CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                    int* r = CudaCalls.volatileLoad(ref ro[0]);
                    int* v = CudaCalls.volatileLoad(ref data[0]);
                    CudaCalls.volatileStore(ref data[1], v);
                    data[2] = loaded;
                    outp[0] = *r;
                }
            }
            """,
        ["half_types_and_atomics"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(Half* h, Half2* h2)
                {
                    h[0] = CudaCalls.atomicAdd(ref h[1], h[2]);
                    h2[0] = CudaCalls.atomicAdd(ref h2[1], h2[2]);
                }
            }
            """,
        ["bfloat16_types_and_atomics"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(BFloat16* b, BFloat16x2* b2, float* f)
                {
                    BFloat16 v = CudaCalls.__float2bfloat16(f[0]);
                    f[1] = CudaCalls.__bfloat162float(CudaCalls.atomicAdd(ref b[0], v));
                    b2[0] = CudaCalls.atomicAdd(ref b2[1], b2[2]);
                }
            }
            """,
        ["cuda_atomic_ref"] = """
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* data)
                {
                    var a = new CudaAtomicRef<int>(ref data[0]);
                    var b = new CudaAtomicRef<int>(ref data[1], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                    int expected = a.load(CudaCalls.__NV_ATOMIC_ACQUIRE);
                    b.store(expected, CudaCalls.__NV_ATOMIC_RELEASE);
                    _ = b.exchange(3, CudaCalls.__NV_ATOMIC_ACQ_REL);
                    _ = a.compare_exchange_weak(ref expected, 5, CudaCalls.__NV_ATOMIC_ACQ_REL, CudaCalls.__NV_ATOMIC_ACQUIRE);
                    _ = b.compare_exchange_strong(ref expected, 6, CudaCalls.__NV_ATOMIC_SEQ_CST);
                    data[2] = a.fetch_add(1, CudaCalls.__NV_ATOMIC_RELAXED) +
                        a.fetch_sub(1) + a.fetch_and(7) + a.fetch_or(2) + a.fetch_xor(3) + a.fetch_min(4) + a.fetch_max(5);
                    data[3] = (new CudaAtomicRef<int>(ref data[4], CudaCalls.__NV_THREAD_SCOPE_DEVICE)).load();
                }
            }
            """
    };
}
