using Xunit;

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

    [Fact]
    public void Row1Tex1DExplicitTypeArg()
    {
        var result = Transpile("f[0] = CudaCalls.tex1D<float>(t, 0.5f);", extraParams: ", cudaTextureObject_t t");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("tex1D<float>(t, ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2MaxOmitsMentionedTypeArg()
    {
        var result = Transpile("a[0] = CudaCalls.max(a[1], a[2]);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("max(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("max<int>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3QualifiedCooperativeGroupsCall()
    {
        var result = Transpile("a[0] = CudaCalls.this_grid();");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cooperative_groups::this_grid()", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row4QualifiedCooperativeGroupsLocalType()
    {
        var result = Transpile("thread_block g = default; g.sync();");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cooperative_groups::thread_block ", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5InstanceMethodEmittedWithDot()
    {
        var result = Transpile("thread_block g = default; g.sync();");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(".sync()", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sync(g)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6TemplateArgumentAttributeInAngles()
    {
        var result = Transpile("CudaCalls.wgmma(64, 8);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__wgmma.mma_async<64, 8>()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row7NonConstantTemplateArgumentRefused()
    {
        var result = Transpile("CudaCalls.wgmma(a[0], 8);");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA072");
    }

    [Fact]
    public void Row8Fp8PointerParameterIncludesFp8Header()
    {
        var result = Transpile("a[0] = 1;", extraParams: ", Fp8E4M3* p");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <cuda_fp8.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row9Float128CallIncludesCrtHeader()
    {
        var result = Transpile("p[0] = CudaCalls.sinq(p[1]);", extraParams: ", Float128* p");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <crt/device_fp128_functions.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("sinq(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row10Float128CopyOnlyOmitsCrtHeader()
    {
        var result = Transpile("p[0] = p[1];", extraParams: ", Float128* p");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("#include <crt/device_fp128_functions.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row11HeaderOrderFp16ThenBarrierThenFp8()
    {
        var result = Transpile(
            "HalfStub h = CudaCalls.__hadd(hp[0], hp[0]); hp[1] = h; ref CudaBarrier b = ref CudaCalls.shared<CudaBarrier>(\"bar\"); _ = CudaCalls.barrier_native_handle(ref b);",
            extraParams: ", HalfStub* hp, Fp8E4M3* fp");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var fp16 = result.Source.IndexOf("#include <cuda_fp16.h>", StringComparison.Ordinal);
        var barrier = result.Source.IndexOf("#include <cuda/barrier>", StringComparison.Ordinal);
        var fp8 = result.Source.IndexOf("#include <cuda_fp8.h>", StringComparison.Ordinal);
        Assert.True(fp16 >= 0 && barrier > fp16 && fp8 > barrier, result.Source);
    }

    [Fact]
    public void Row12UnknownPlainNameEmittedVerbatim()
    {
        var result = Transpile("a[0] = CudaCalls.newer(a[1]);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__new_function(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row13UnnamedFunctionsMethodRefused()
    {
        var result = Transpile("a[0] = CudaCalls.unnamed(a[1]);");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA026");
    }

    [Fact]
    public void Row14InvalidCudaNameRefused()
    {
        var result = Transpile("CudaCalls.pragmaX();");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA026");
    }

    [Fact]
    public void Row15FloatOnlyFileHasNoNewIncludes()
    {
        var result = Transpile("f[0] = f[1] + 1f;");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("#include <", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include \"cuda_tile.h\"", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row16OptionalDefaultPreserves039DefaultEmission()
    {
        // Preserves published 0.3.9 behavior tested by CudaFunctionsTests.OptionalParametersEmitDefaultValues;
        // documented under "Not as ordered" against work order item 2 rule 9.
        var result = Transpile("a[0] = CudaCalls.f(a[1]);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
        Assert.Contains("f(((int)(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row17CallerLineNumberParameterOmitted()
    {
        var result = Transpile("CudaCalls.assert(a[0] > 0);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
        var start = result.Source.IndexOf("    assert(", StringComparison.Ordinal);
        Assert.True(start >= 0, result.Source);
        var call = result.Source[start..result.Source.IndexOf(';', start)];
        Assert.DoesNotContain(",", call, StringComparison.Ordinal);
    }

    [Fact]
    public void Row18ReduceWithGenericPlusStruct()
    {
        var result = Transpile("thread_block g = default; a[0] = CudaCalls.reduce(g, a[1], new plus<int>());");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cooperative_groups::reduce(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cooperative_groups::plus<int>()", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("reduce<", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row19ReduceWithDeviceMethodGroup()
    {
        var result = Transpile(
            "thread_block g = default; a[0] = CudaCalls.reduce(g, a[1], Add);",
            "[CudaDevice(Name = \"Add\")] public static int Add(int x, int y) => x + y;");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(", Add)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Add()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row20InvokeOneWithLambda()
    {
        var result = Transpile(
            "thread_block g = default; CudaCalls.invoke_one(g, () => Set(a));",
            "[CudaDevice(Name = \"Set\")] public static void Set(int* p) { p[0] = 1; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cooperative_groups::invoke_one(g, [&]() {", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row21SharedBarrierUsesBlockScope()
    {
        var result = Transpile("ref CudaBarrier b = ref CudaCalls.shared<CudaBarrier>(\"bar\"); _ = CudaCalls.barrier_native_handle(ref b);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__shared__ cuda::barrier<cuda::thread_scope_block> bar;", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/barrier>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row22PipelineConsumerWaitPriorTemplateArg()
    {
        var result = Transpile("CudaPipeline p = default; CudaCalls.pipeline_consumer_wait_prior(ref p, 2);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::pipeline_consumer_wait_prior<2>(p)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row23PipelineCommitIncludesPipelineHeader()
    {
        var result = Transpile("CudaCalls.__pipeline_commit();");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__pipeline_commit()", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_pipeline.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row24MBarrierInitIncludesAwbarrierHeader()
    {
        var result = Transpile("__mbarrier_t b = default; CudaCalls.__mbarrier_init(ref b, 8);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__mbarrier_init(", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_awbarrier_primitives.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row25PipelinePassedWithoutAddressOf()
    {
        var result = Transpile("CudaPipeline p = default; CudaCalls.pipeline_consumer_wait_prior(ref p, 2); CudaCalls.memcpy_async(a, a, 4, ref p);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::pipeline_consumer_wait_prior<2>(p)", result.Source, StringComparison.Ordinal);
        Assert.Contains(", p)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("&(p)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row26BarrierNativeHandleWithoutAddressOf()
    {
        var result = Transpile("CudaBarrier bar = default; _ = CudaCalls.barrier_native_handle(ref bar);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::device::barrier_native_handle(bar)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row27MBarrierArriveKeepsAddressOf()
    {
        var result = Transpile("__mbarrier_t b = default; _ = CudaCalls.__mbarrier_arrive(ref b);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("&(b)", result.Source, StringComparison.Ordinal);
        Assert.Contains("__mbarrier_arrive(((__mbarrier_t*)(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row28ComplexCuCmulfIncludesCuComplexHeader()
    {
        var result = Transpile("z[0] = CudaCalls.cuCmulf(z[1], z[2]);", extraParams: ", float2* z");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuCmulf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuComplex.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PipelineSharedStateParenthesizedAcceptedAndNonPositiveRefused()
    {
        var accepted = Transpile("var st = (new CudaPipelineSharedState(2)); _ = st;");
        Assert.True(accepted.Succeeded, string.Join(Environment.NewLine, accepted.Diagnostics));
        Assert.Contains("cuda::pipeline_shared_state<cuda::thread_scope_block, 2>", accepted.Source, StringComparison.Ordinal);

        var refused = Transpile("var st = new CudaPipelineSharedState(0); _ = st;");
        CudaTestCompiler.AssertRefused(refused, "CS2CUDA072");
    }

    [Fact]
    public void UnnamedFunctionsPropertyGetterRefused()
    {
        var result = Transpile("a[0] = CudaCalls.unnamedProp;");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA026");
    }
}
