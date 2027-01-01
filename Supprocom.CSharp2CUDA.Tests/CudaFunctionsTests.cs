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

    private static string CaseSource(string name) => ModuleSource(CudaTranslationPairs.Source(Pairs, name));

    private static string Kernels(string members, string types = "") => ModuleSource($$"""
        {{types}}
        [TranspileToCUDA]
        public static unsafe class M
        {
            {{members}}
        }
        """);

    private static string PopcModule(string kernel) => $$"""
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
            {{kernel}}
        }
        """;

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    // A case that needs a header starts with it; the others have no header and no compiler flag of their own.
    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesWithOnlyTheRequiredHeader(string name)
    {
        var result = CudaTestCompiler.Transpile(CaseSource(name));
        var cuda = CudaTestCompiler.Translated(result);
        var header = name switch
        {
            "half_types_and_atomics" => HalfHeader,
            "bfloat16_types_and_atomics" => BFloat16Header,
            "cuda_atomic_ref" => AtomicHeader,
            _ => null
        };
        foreach (var other in new[] { HalfHeader, BFloat16Header, AtomicHeader })
        {
            if (!string.Equals(other, header, StringComparison.Ordinal))
                Assert.DoesNotContain(other, cuda, StringComparison.Ordinal);
        }

        if (header is not null)
        {
            Assert.StartsWith(header + "\n\n", cuda, StringComparison.Ordinal);
            var trimmed = new CudaTranspilationResult(
                cuda[(header.Length + 2)..], result.Diagnostics, result.RequestedOutputPath, result.EntryPoints);
            CudaTranslationPairs.AssertCuda(Pairs, name, trimmed);
            return;
        }

        const string floatingPointGuard = """
            #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
            #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
            #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
            #endif
            #endif
            """;
        var withoutGuard = cuda.Replace(
            floatingPointGuard.ReplaceLineEndings("\n"), string.Empty, StringComparison.Ordinal);
        Assert.DoesNotContain("-ftz", withoutGuard, StringComparison.Ordinal);
        var developerCode = cuda[cuda.IndexOf("extern \"C\"", StringComparison.Ordinal)..];
        Assert.DoesNotContain("static_assert", developerCode, StringComparison.Ordinal);
        Assert.DoesNotContain("struct float2", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("struct uint3", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("struct dim3", cuda, StringComparison.Ordinal);
        CudaTranslationPairs.AssertCuda(Pairs, name, result);
    }

    [Fact]
    public void TranslatesPopcAndFloat4FromFunctionsNamespace()
    {
        var cuda = CudaTestCompiler.Translate(PopcModule("""
            public static void K(float4* outp, uint* bits, int* counts)
            {
                float4 v = new float4 { x = 1f, y = 2f, z = 3f, w = 4f };
                outp[0] = v;
                counts[0] = CudaCalls.__popc(bits[0]);
            }
            """));
        Assert.DoesNotContain("struct float4", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "float4*", "float4 csharp2cuda_temp_", "__popc(");
    }

    [Fact]
    public void SharedDynamicDoesNotUseZeroLengthView()
    {
        var cuda = CudaTestCompiler.Translate(CaseSource("shared_and_volatile"));
        Assert.DoesNotContain("_dynamic_shared, 0)", cuda, StringComparison.Ordinal);
        Assert.Contains("_dynamic_shared, 2147483647)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Dim3InitializersArePreserved()
    {
        var cuda = CudaTestCompiler.Translate(CaseSource("dim3_initializers"));
        CudaTestCompiler.AssertContains(
            cuda,
            ").x);",
            "(*(csharp2cuda_temp_1) = 4u);",
            ").y);",
            "(*(csharp2cuda_temp_2) = 2u);",
            "(*(csharp2cuda_temp_4) = 2u);");
    }

    [Fact]
    public void PointerRefUsesSuffixConst()
    {
        var cuda = CudaTestCompiler.Translate(CaseSource("pointer_const_suffix"));
        Assert.DoesNotContain("const int**", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("const volatile int**", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("volatile int**", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "int* const*", "const int* const volatile*", "int* volatile*");
    }

    [Fact]
    public void TranslatesFunctionsNamespacePopcAndFloat4()
    {
        var cuda = CudaTestCompiler.Translate(PopcModule("""
            public static void K(uint* bits, float4* outp)
            {
                int c = CudaCalls.__popc(bits[0]);
                float4 v = new float4 { x = c, y = 1f, z = 2f, w = 3f };
                outp[0] = v;
            }
            """));
        Assert.DoesNotContain("struct float4", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "__popc(((unsigned int)(", "float4*");
    }

    [Fact]
    public void RefusesAtomicRefAsGlobalParameter()
    {
        var result = CudaTestCompiler.Transpile(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(CudaAtomicRef<int> a) { _ = a.load(); }
            """));
        Assert.False(result.Succeeded, "Expected CudaAtomicRef<int> global parameter to be refused");
    }

    [Fact]
    public void AssumeAlignedSeparatesConstSlotFromReadOnlyPointee()
    {
        var cuda = CudaTestCompiler.Translate(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int** data, [CudaReadOnly] int** ro, int* outp)
            {
                int* p = ro[0];
                ref int* w = ref CudaCalls.__builtin_assume_aligned(ref data[0], 16);
                ref int* q = ref CudaCalls.__builtin_assume_aligned(ref p, 16);
                ref int* r = ref CudaCalls.__builtin_assume_aligned(ref ro[0], 16);
                outp[0] = *w + *q + *r;
            }
            """));
        CudaTestCompiler.AssertContains(
            cuda,
            "static_cast<int**>(__builtin_assume_aligned(",
            "int** w =",
            "static_cast<const int**>(__builtin_assume_aligned(",
            "const int** q =",
            "static_cast<const int* const*>(__builtin_assume_aligned(",
            "const int* const* r =");
    }

    [Fact]
    public void FloatFtzCallsEmitExactFtzPtxWithGuardIntact()
    {
        var cuda = CudaTestCompiler.Translate(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(float* f)
            {
                f[0] = CudaFloatFtz.__fadd_rn(1e-45f, 0f);
                f[1] = CudaFloatFtz.sqrtf(f[0]);
            }
            """));
        CudaTestCompiler.AssertContains(
            cuda,
            "#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"",
            "csharp2cuda_ftz_fadd_rn(",
            "add.rn.ftz.f32",
            "csharp2cuda_ftz_fsqrt_rn(",
            "sqrt.rn.ftz.f32");
        Assert.DoesNotContain("__fadd_rn(", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("sqrtf(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownFloatFtzCallIsRefused()
    {
        var result = CudaTestCompiler.Transpile(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(float* f)
            {
                f[0] = CudaFloatFtz.__unknown_ftz_op(f[0]);
            }
            """));
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.DoesNotContain("__unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ScopedAtomicRefLocalCopyPreservesScope()
    {
        var cuda = CudaTestCompiler.Translate(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                var b = a;
                data[1] = b.load();
            }
            """));
        Assert.Contains("cuda::atomic_ref<int, cuda::thread_scope_block> b = a;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ScopedAtomicRefRefusedWhenPassedToHelperOrReassigned()
    {
        var passSource = Kernels("""
            [CudaDevice] private static int Read(CudaAtomicRef<int> r) => r.load();
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                data[1] = Read(a);
            }
            """);
        var assignSource = Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                var b = new CudaAtomicRef<int>(ref data[1], CudaCalls.__NV_THREAD_SCOPE_DEVICE);
                a = b;
                data[2] = a.load();
            }
            """);
        var passInSource = Kernels("""
            static int ReadIn(in CudaAtomicRef<int> r) => r.load();
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                data[1] = ReadIn(in a);
            }
            """);
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(passSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(passInSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(assignSource), "CS2CUDA005");
    }

    [Fact]
    public void ScopedAtomicRefRefusedWhenPassedToReducedExtension()
    {
        var extSource = Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                data[1] = a.ReadExt();
            }
            """, """
            public static class AtomicRefExtensions
            {
                public static int ReadExt(this CudaAtomicRef<int> r) => 0;
            }
            """);
        var indexerSource = Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                Holder h = default;
                var a = new CudaAtomicRef<int>(ref data[0], CudaCalls.__NV_THREAD_SCOPE_BLOCK);
                data[1] = h[a];
            }
            """, """
            public struct Holder
            {
                public int this[CudaAtomicRef<int> r] => 0;
            }
            """);
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(extSource), "CS2CUDA005");
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(indexerSource), "CS2CUDA005");
    }

    [Fact]
    public void OptionalParametersEmitDefaultValues()
    {
        var cuda = CudaTestCompiler.Translate(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* outp)
            {
                outp[0] = CudaCalls.futureOpt(outp[0]);
                outp[1] = CudaCalls.futureOptExt(outp[0]);
            }
            """));
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("nullptr", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(
            cuda,
            "__future_opt(((int)(csharp2cuda_temp_1)), ((int)(7)), ((float)(1.5f)))",
            "__future_opt_ext(((int)(csharp2cuda_temp_4)), ((bool)(true)), ((double)(2.5)), ((long long)(9LL)), " +
                "2, long{}, unsigned long{}, __half{}, dim3{})",
            "#include <cuda_fp16.h>");
    }

    [Theory]
    [InlineData("parameter", "public static void K(int* acc) { ref int s = ref CudaCalls.shared<int>(\"acc\"); s = 1; }")]
    [InlineData("local", "public static void K(int* data) { int acc = 0; ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; data[0] = s; }")]
    [InlineData("foreach", "public static void K(int* data) { Span<int> span = new Span<int>(data, 2); foreach (int acc in span) { ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; } }")]
    [InlineData("out_var", "public static void K(int* data) { Set(out var acc); ref int s = ref CudaCalls.shared<int>(\"acc\"); s = acc; data[0] = s; static void Set(out int v) { v = 1; } }")]
    [InlineData("function", "public static void K(int* data) { ref int s = ref CudaCalls.shared<int>(\"k\"); s = 1; data[0] = s; }")]
    public void SharedNameCollisionIsRefused(string kind, string method)
    {
        var result = CudaTestCompiler.Transpile(Kernels($$"""
            [CudaGlobal(Name = "k")]
            {{method}}
            """));
        Assert.False(result.Succeeded, $"{kind}: expected CS2CUDA010");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA010");
    }

    [Fact]
    public void SharedNameDoesNotCollideWithNestedLocalFunctionLocal()
    {
        CudaTestCompiler.Translate(Kernels("""
            [CudaGlobal(Name = "k")]
            public static void K(int* data)
            {
                ref int s = ref CudaCalls.shared<int>("acc");
                s = Inner();
                data[0] = s;
                static int Inner() { int acc = 7; return acc; }
            }
            """));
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
        var cuda = CudaTestCompiler.Translate(source);
        CudaTestCompiler.AssertContains(cuda, "#include <cuda_fp16.h>", "(v).x", ").y", "CUDART_INF_FP16");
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
        var result = CudaTestCompiler.Transpile(Kernels($$"""
            [CudaDevice] private static void Helper() { }
            [CudaGlobal(Name = "k")]
            public static void K(int* data, [CudaReadOnly] int* ro)
            {
                {{body}}
            }
            """, """
            [StructLayout(LayoutKind.Sequential)]
            public struct Wide128 { public ulong Lo; public ulong Hi; }
            """));
        Assert.False(result.Succeeded, $"{caseName}: expected {diagnosticId}");
        CudaTestCompiler.AssertRefused(result, diagnosticId);
    }
}
