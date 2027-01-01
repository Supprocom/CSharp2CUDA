using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsNameTests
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

            [AttributeUsage(AttributeTargets.Parameter, Inherited = false)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [CudaName("float2")] public struct float2 { public float x, y; }
            [CudaName("__half")] public struct HalfStub { public ushort bits; }
            [CudaName("__nv_fp8_e4m3")] public struct Fp8E4M3 { public byte bits; }
            [CudaName("__float128")] public struct Float128 { public ulong lo, hi; }
            [CudaName("cudaTextureObject_t")] public struct cudaTextureObject_t { public ulong value; }
            [CudaName("__mbarrier_t")] public struct __mbarrier_t { public ulong value; }
            [CudaName("cooperative_groups::thread_block")]
            public struct thread_block
            {
                [CudaName("sync")] public void sync() { }
            }
            [CudaName("cooperative_groups::plus")]
            public struct plus<T> where T : unmanaged { }
            [CudaName("cuda::barrier")]
            public struct CudaBarrier
            {
                [CudaName("init")] public void init(long count, Action completion) { }
            }
            [CudaName("cuda::pipeline")]
            public struct CudaPipeline { }
            [CudaName("cuda::pipeline_shared_state")]
            public struct CudaPipelineSharedState
            {
                public CudaPipelineSharedState(int stages) { }
            }

            public static unsafe class CudaCalls
            {
                [CudaName("tex1D")] public static T tex1D<T>(cudaTextureObject_t t, float x) where T : unmanaged => default;
                [CudaName("max")] public static T max<T>(T a, T b) where T : unmanaged => a;
                [CudaName("cooperative_groups::this_grid")] public static int this_grid() => 0;
                [CudaName("cooperative_groups::reduce")] public static T reduce<T>(thread_block g, T v, plus<T> op) where T : unmanaged => v;
                [CudaName("cooperative_groups::reduce")] public static T reduce<T>(thread_block g, T v, Func<T, T, T> op) where T : unmanaged => v;
                [CudaName("cooperative_groups::invoke_one")] public static void invoke_one(thread_block g, Action f) { }
                [CudaName("__wgmma.mma_async")] public static void wgmma([CudaTemplateArgument] int m, [CudaTemplateArgument] int k) { }
                [CudaName("sinq")] public static Float128 sinq(Float128 x) => x;
                [CudaName("__hadd")] public static HalfStub __hadd(HalfStub a, HalfStub b) => a;
                [CudaName("__new_function")] public static int newer(int x) => x;
                public static int unnamed(int x) => x;
                public static int unnamedProp => 0;
                [CudaName("#pragma x")] public static void pragmaX() { }
                [CudaName("f")] public static int f(int x, int comp = 0) => x;
                [CudaName("assert")] public static void assert(bool e, [CallerLineNumber] int line = 0) { }
                [CudaName("__shared__")] public static ref T shared<T>(string name, [CallerFilePath] string file = "", [CallerMemberName] string member = "") => throw null!;
                [CudaName("cuda::pipeline_consumer_wait_prior")] public static void pipeline_consumer_wait_prior(ref CudaPipeline p, [CudaTemplateArgument] int n) { }
                [CudaName("cuda::memcpy_async")] public static void memcpy_async(int* d, int* s, int bytes, ref CudaPipeline p) { }
                [CudaName("__pipeline_commit")] public static void __pipeline_commit() { }
                [CudaName("__mbarrier_init")] public static void __mbarrier_init(ref __mbarrier_t b, int count) { }
                [CudaName("__mbarrier_arrive")] public static ulong __mbarrier_arrive(ref __mbarrier_t b) => 0;
                [CudaName("cuda::device::barrier_native_handle")] public static ulong barrier_native_handle(ref CudaBarrier bar) => 0;
                [CudaName("cuCmulf")] public static float2 cuCmulf(float2 x, float2 y) => x;
            }
        }
        """;

    private static CudaTranspilationResult Transpile(string body, string extraMembers = "", string extraParams = "") =>
        CudaTestCompiler.Transpile(Stubs + "\n" + $$"""
            [TranspileToCUDA]
            public static unsafe class M
            {
                {{extraMembers}}
                [CudaGlobal(Name = "k")]
                public static void K(int* a, float* f{{extraParams}})
                {
                    {{body}}
                }
            }
            """);

    [Theory]
    // Row1Tex1DExplicitTypeArg
    [InlineData("f[0] = CudaCalls.tex1D<float>(t, 0.5f);", "", ", cudaTextureObject_t t", "tex1D<float>(t, ")]
    // Row3QualifiedCooperativeGroupsCall
    [InlineData(
        "a[0] = CudaCalls.this_grid();",
        "",
        "",
        "cooperative_groups::this_grid()",
        "#include <cooperative_groups.h>")]
    // Row4QualifiedCooperativeGroupsLocalType
    [InlineData(
        "thread_block g = default; g.sync();",
        "",
        "",
        "cooperative_groups::thread_block ",
        "#include <cooperative_groups.h>")]
    // Row6TemplateArgumentAttributeInAngles
    [InlineData("CudaCalls.wgmma(64, 8);", "", "", "__wgmma.mma_async<64, 8>()")]
    // Row8Fp8PointerParameterIncludesFp8Header
    [InlineData("a[0] = 1;", "", ", Fp8E4M3* p", "#include <cuda_fp8.h>")]
    // Row9Float128CallIncludesCrtHeader
    [InlineData(
        "p[0] = CudaCalls.sinq(p[1]);",
        "",
        ", Float128* p",
        "#include <crt/device_fp128_functions.h>",
        "sinq(")]
    // Row12UnknownPlainNameEmittedVerbatim
    [InlineData("a[0] = CudaCalls.newer(a[1]);", "", "", "__new_function(")]
    // Row20InvokeOneWithLambda
    [InlineData(
        "thread_block g = default; CudaCalls.invoke_one(g, () => Set(a));",
        "[CudaDevice(Name = \"Set\")] public static void Set(int* p) { p[0] = 1; }",
        "",
        "cooperative_groups::invoke_one(g, [&]() {")]
    // Row21SharedBarrierUsesBlockScope
    [InlineData(
        "ref CudaBarrier b = ref CudaCalls.shared<CudaBarrier>(\"bar\"); _ = CudaCalls.barrier_native_handle(ref b);",
        "",
        "",
        "__shared__ cuda::barrier<cuda::thread_scope_block> bar;",
        "#include <cuda/barrier>")]
    // Row22PipelineConsumerWaitPriorTemplateArg
    [InlineData(
        "CudaPipeline p = default; CudaCalls.pipeline_consumer_wait_prior(ref p, 2);",
        "",
        "",
        "cuda::pipeline_consumer_wait_prior<2>(p)")]
    // Row23PipelineCommitIncludesPipelineHeader
    [InlineData("CudaCalls.__pipeline_commit();", "", "", "__pipeline_commit()", "#include <cuda_pipeline.h>")]
    // Row24MBarrierInitIncludesAwbarrierHeader
    [InlineData(
        "__mbarrier_t b = default; CudaCalls.__mbarrier_init(ref b, 8);",
        "",
        "",
        "__mbarrier_init(",
        "#include <cuda_awbarrier_primitives.h>")]
    // Row26BarrierNativeHandleWithoutAddressOf
    [InlineData(
        "CudaBarrier bar = default; _ = CudaCalls.barrier_native_handle(ref bar);",
        "",
        "",
        "cuda::device::barrier_native_handle(bar)")]
    // Row27MBarrierArriveKeepsAddressOf
    [InlineData(
        "__mbarrier_t b = default; _ = CudaCalls.__mbarrier_arrive(ref b);",
        "",
        "",
        "&(b)",
        "__mbarrier_arrive(((__mbarrier_t*)(csharp2cuda_temp_")]
    // Row28ComplexCuCmulfIncludesCuComplexHeader
    [InlineData("z[0] = CudaCalls.cuCmulf(z[1], z[2]);", "", ", float2* z", "cuCmulf(", "#include <cuComplex.h>")]
    public void Translates(string body, string extraMembers, string extraParams, params string[] expected) =>
        AssertContains(Translated(Transpile(body, extraMembers, extraParams)), expected);

    [Theory]
    // Row7NonConstantTemplateArgumentRefused
    [InlineData("CudaCalls.wgmma(a[0], 8);", "", "", "CS2CUDA072")]
    // Row13UnnamedFunctionsMethodRefused
    [InlineData("a[0] = CudaCalls.unnamed(a[1]);", "", "", "CS2CUDA026")]
    // Row14InvalidCudaNameRefused
    [InlineData("CudaCalls.pragmaX();", "", "", "CS2CUDA026")]
    // UnnamedFunctionsPropertyGetterRefused
    [InlineData("a[0] = CudaCalls.unnamedProp;", "", "", "CS2CUDA026")]
    public void Refuses(string body, string extraMembers, string extraParams, string id) =>
        AssertRefused(Transpile(body, extraMembers, extraParams), id);

    [Fact]
    public void Row2MaxOmitsMentionedTypeArg()
    {
        var cuda = Translated(Transpile("a[0] = CudaCalls.max(a[1], a[2]);"));
        Assert.Contains("max(", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("max<int>(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5InstanceMethodEmittedWithDot()
    {
        var cuda = Translated(Transpile("thread_block g = default; g.sync();"));
        Assert.Contains(".sync()", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("sync(g)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row10Float128CopyOnlyOmitsCrtHeader()
    {
        var cuda = Translated(Transpile("p[0] = p[1];", extraParams: ", Float128* p"));
        Assert.DoesNotContain("#include <crt/device_fp128_functions.h>", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row11HeaderOrderFp16ThenBarrierThenFp8()
    {
        var cuda = Translated(Transpile(
            "HalfStub h = CudaCalls.__hadd(hp[0], hp[0]); hp[1] = h; ref CudaBarrier b = ref CudaCalls.shared<CudaBarrier>(\"bar\"); _ = CudaCalls.barrier_native_handle(ref b);",
            extraParams: ", HalfStub* hp, Fp8E4M3* fp"));
        var fp16 = cuda.IndexOf("#include <cuda_fp16.h>", StringComparison.Ordinal);
        var barrier = cuda.IndexOf("#include <cuda/barrier>", StringComparison.Ordinal);
        var fp8 = cuda.IndexOf("#include <cuda_fp8.h>", StringComparison.Ordinal);
        Assert.True(fp16 >= 0 && barrier > fp16 && fp8 > barrier, cuda);
    }

    [Fact]
    public void Row15FloatOnlyFileHasNoNewIncludes()
    {
        var cuda = Translated(Transpile("f[0] = f[1] + 1f;"));
        Assert.DoesNotContain("#include <", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("#include \"cuda_tile.h\"", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row16OptionalDefaultPreserves039DefaultEmission()
    {
        // Preserves published 0.3.9 behavior tested by CudaFunctionsTests.OptionalParametersEmitDefaultValues.
        var cuda = Translated(Transpile("a[0] = CudaCalls.f(a[1]);"));
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
        Assert.Contains("f(((int)(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row17CallerLineNumberParameterOmitted()
    {
        var cuda = Translated(Transpile("CudaCalls.assert(a[0] > 0);"));
        Assert.DoesNotContain("csharp2cuda_invalid", cuda, StringComparison.Ordinal);
        var start = cuda.IndexOf("    assert(", StringComparison.Ordinal);
        Assert.True(start >= 0, cuda);
        var call = cuda[start..cuda.IndexOf(';', start)];
        Assert.DoesNotContain(",", call, StringComparison.Ordinal);
    }

    [Fact]
    public void Row18ReduceWithGenericPlusStruct()
    {
        var cuda = Translated(Transpile("thread_block g = default; a[0] = CudaCalls.reduce(g, a[1], new plus<int>());"));
        AssertContains(cuda, "cooperative_groups::reduce(", "cooperative_groups::plus<int>()");
        Assert.DoesNotContain("reduce<", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row19ReduceWithDeviceMethodGroup()
    {
        var cuda = Translated(Transpile(
            "thread_block g = default; a[0] = CudaCalls.reduce(g, a[1], Add);",
            "[CudaDevice(Name = \"Add\")] public static int Add(int x, int y) => x + y;"));
        Assert.Contains(", Add)", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Add()", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row25PipelinePassedWithoutAddressOf()
    {
        var cuda = Translated(Transpile("CudaPipeline p = default; CudaCalls.pipeline_consumer_wait_prior(ref p, 2); CudaCalls.memcpy_async(a, a, 4, ref p);"));
        AssertContains(cuda, "cuda::pipeline_consumer_wait_prior<2>(p)", ", p)");
        Assert.DoesNotContain("&(p)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void PipelineSharedStateParenthesizedAcceptedAndNonPositiveRefused()
    {
        var accepted = Translated(Transpile("var st = (new CudaPipelineSharedState(2)); _ = st;"));
        Assert.Contains("cuda::pipeline_shared_state<cuda::thread_scope_block, 2>", accepted, StringComparison.Ordinal);

        var refused = Transpile("var st = new CudaPipelineSharedState(0); _ = st;");
        AssertRefused(refused, "CS2CUDA072");
    }
}
