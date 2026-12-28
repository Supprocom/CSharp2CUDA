using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsInteropSafetyTests
{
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

            [CudaName("float3")]
            public struct float3
            {
                public float x;
                public float y;
                public float z;
            }

            [CudaName("cudaStream_t")]
            public struct cudaStream_t
            {
                public nint Handle;
            }

            [CudaName("cudaLimit")]
            public enum cudaLimit
            {
                [CudaName("cudaLimitMallocHeapSize")]
                cudaLimitMallocHeapSize = 2
            }

            [CudaName("cudaDeviceAttr")]
            public enum cudaDeviceAttr
            {
                [CudaName("cudaDevAttrMaxThreadsPerBlock")]
                cudaDevAttrMaxThreadsPerBlock = 1
            }

            [CudaName("cudaFuncCache")]
            public enum cudaFuncCache
            {
                [CudaName("cudaFuncCachePreferNone")]
                cudaFuncCachePreferNone = 0
            }

            [CudaName("-ftz=false")]
            public static class CudaFloat
            {
                [CudaName("__fadd_rn")] public static float __fadd_rn(float a, float b) => a + b;
                [CudaName("sqrtf")] public static float sqrtf(float x) => x;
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
                [CudaName("sqrt")] public static double sqrt(double x) => x;
                [CudaName("make_float3")] public static float3 make_float3(float x, float y, float z) => new() { x = x, y = y, z = z };
                [CudaName("__popc")] public static int __popc(uint x) => 0;
                [CudaName("malloc")] public static void* malloc(nuint size) => null;
                [CudaName("free")] public static void free(void* ptr) { }

                [CudaName("cudaGetLastError")] public static int cudaGetLastError() => 0;
                [CudaName("cudaMalloc")] public static int cudaMalloc(out void* devPtr, nuint size) { devPtr = null; return 0; }
                [CudaName("cudaFree")] public static int cudaFree(void* devPtr) => 0;
                [CudaName("cudaMemcpyAsync")] public static int cudaMemcpyAsync(void* dst, void* src, nuint count, int kind, cudaStream_t stream) => 0;

                [CudaName("cudaDeviceGetLimit")] public static int cudaDeviceGetLimit(out ulong pValue, cudaLimit limit) { pValue = 0; return 0; }
                [CudaName("cudaDeviceGetAttribute")] public static int cudaDeviceGetAttribute(out int value, cudaDeviceAttr attr, int device) { value = 0; return 0; }
                [CudaName("cudaDeviceGetCacheConfig")] public static int cudaDeviceGetCacheConfig(out cudaFuncCache pCacheConfig) { pCacheConfig = default; return 0; }

                [CudaName("cudaMallocPitch")] public static int cudaMallocPitch(out void* devPtr, out nuint pitch, nuint width, nuint height) { devPtr = null; pitch = 0; return 0; }
                [CudaName("cudaGetChannelDesc")] public static int cudaGetChannelDesc(out int desc, void* array) { desc = 0; return 0; }
                [CudaName("cudaMemcpy2DToArray")] public static int cudaMemcpy2DToArray(void* dst, nuint wOffset, nuint hOffset, void* src, nuint spitch, nuint width, nuint height, int kind) => 0;
                [CudaName("cudaCreateTextureObject")] public static int cudaCreateTextureObject(out ulong texObj, void* resDesc, void* texDesc, void* resViewDesc) { texObj = 0; return 0; }
                [CudaName("cuTensorMapEncodeTiled")] public static int cuTensorMapEncodeTiled(void* tensorMap, int dataType, uint rank, void* globalAddress) => 0;
                [CudaName("cudaDeviceSetLimit")] public static int cudaDeviceSetLimit(cudaLimit limit, nuint value) => 0;
                [CudaName("cudaFuncSetAttribute")] public static int cudaFuncSetAttribute(void* func, int attr, int value) => 0;
                [CudaName("cudaLaunchCooperativeKernel")] public static int cudaLaunchCooperativeKernel(void* func, int gridDim, int blockDim) => 0;
                [CudaName("cudaRuntimeGetVersion")] public static int cudaRuntimeGetVersion(out int version) { version = 0; return 0; }
            }
        }
        """;

    private const string InternalAttributesAssemblySource = """
        using System;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            internal sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Parameter, Inherited = false)]
            internal sealed class CudaTemplateArgumentAttribute : Attribute;

            [AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor, Inherited = false)]
            internal sealed class CudaConstevalAttribute : Attribute;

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
        """;

    private static CudaTranspilationResult TranspileGlobalKernel(string body, string parameters = "float* output, void* ptr, cudaStream_t stream") =>
        CudaTestCompiler.Transpile(
            FunctionsStubs + $$"""

            [TranspileToCUDA]
            public static unsafe class GlobalModule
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

            public static unsafe class MarkedModule
            {
                {{methods}}
            }
            """,
            new CudaTranspilationOptions { EmitLineDirectives = false });

    private static string Format(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static d => d.ToString()));

    [Fact]
    public void FloatFtzAddInCudaGlobalEmitsExactFtzPtx()
    {
        var result = TranspileGlobalKernel("""
            output[0] = CudaFloatFtz.__fadd_rn(1e-45f, 0f);
            _ = ptr;
            _ = stream;
            """);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("add.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__fadd_rn(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatFtzSqrtInCudaGlobalEmitsExactFtzPtx()
    {
        var result = TranspileGlobalKernel("""
            float x = output[0];
            output[0] = CudaFloatFtz.sqrtf(x);
            _ = ptr;
            _ = stream;
            """);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fsqrt_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sqrt.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sqrtf(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FloatFtzInMarkedMethodEmitsExactFtzPtx()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static float AddAndSqrtFtz(float x) =>
                CudaFloatFtz.sqrtf(CudaFloatFtz.__fadd_rn(x, 1e-45f));
            """);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("#error \"CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false\"", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("add.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_ftz_fsqrt_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("sqrt.rn.ftz.f32", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__fadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("sqrtf(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownFloatFtzInCudaGlobalIsRefused()
    {
        var result = TranspileGlobalKernel("""
            output[0] = CudaFloatFtz.__unknown_ftz_op(output[0]);
            _ = ptr;
            _ = stream;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.DoesNotContain("__unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnknownFloatFtzInMarkedMethodIsRefused()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static float UnknownFtz(float x) => CudaFloatFtz.__unknown_ftz_op(x);
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.DoesNotContain("__unknown_ftz_op", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MarkedMethodTranslatesFunctionsSqrtMakeFloat3PopcAndMalloc()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static double[] SqrtLoop(double[] a)
            {
                var output = new double[a.Length];
                for (int i = 0; i < a.Length; i++)
                    output[i] = CudaCalls.sqrt(a[i]);
                return output;
            }

            [TranspileToCUDA]
            public static float VectorAndBits(float x, float y, float z, uint u)
            {
                var v = CudaCalls.make_float3(x, y, z);
                int bits = CudaCalls.__popc(u);
                return v.x + v.y + v.z + bits;
            }

            [TranspileToCUDA]
            public static unsafe void AllocAndFree()
            {
                void* p = CudaCalls.malloc(16);
                CudaCalls.free(p);
            }
            """);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("sqrt(", result.Source, StringComparison.Ordinal);
        Assert.Contains("make_float3(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__popc(", result.Source, StringComparison.Ordinal);
        Assert.Contains("malloc(", result.Source, StringComparison.Ordinal);
        Assert.Contains("free(", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("void* p; nuint pitch; _ = CudaCalls.cudaMallocPitch(out p, out pitch, 64, 4);")]
    [InlineData("int desc; _ = CudaCalls.cudaGetChannelDesc(out desc, ptr);")]
    [InlineData("_ = CudaCalls.cudaMemcpy2DToArray(ptr, 0, 0, ptr, 64, 64, 4, 0);")]
    [InlineData("ulong tex; _ = CudaCalls.cudaCreateTextureObject(out tex, ptr, ptr, ptr);")]
    [InlineData("_ = CudaCalls.cuTensorMapEncodeTiled(ptr, 0, 2u, ptr);")]
    [InlineData("_ = CudaCalls.cudaDeviceSetLimit(cudaLimit.cudaLimitMallocHeapSize, 1024);")]
    [InlineData("_ = CudaCalls.cudaFuncSetAttribute(ptr, 0, 1);")]
    [InlineData("_ = CudaCalls.cudaLaunchCooperativeKernel(ptr, 1, 1);")]
    [InlineData("int ver; _ = CudaCalls.cudaRuntimeGetVersion(out ver);")]
    public void HostOnlyRuntimeApiCallsAreRefusedInCudaGlobal(string callStatement)
    {
        ArgumentNullException.ThrowIfNull(callStatement);
        var result = TranspileGlobalKernel($$"""
            {{callStatement}}
            _ = output;
            _ = ptr;
            _ = stream;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void HostOnlyRuntimeApiCallIsRefusedInMarkedMethod()
    {
        var result = TranspileMarkedMethods("""
            [TranspileToCUDA]
            public static unsafe int TryMallocPitch()
            {
                void* p;
                nuint pitch;
                return CudaCalls.cudaMallocPitch(out p, out pitch, 64, 4);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
    }

    [Fact]
    public void SupportedDeviceRuntimeCallsStillTranslateInCudaGlobal()
    {
        var result = TranspileGlobalKernel("""
            void* buf;
            int e1 = CudaCalls.cudaMalloc(out buf, 64);
            int e2 = CudaCalls.cudaMemcpyAsync(buf, ptr, 64, 3, stream);
            int e3 = CudaCalls.cudaFree(buf);
            int e4 = CudaCalls.cudaGetLastError();
            output[0] = e1 + e2 + e3 + e4;
            """);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("cudaMalloc(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaMemcpyAsync(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaFree(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaGetLastError()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DeviceRuntimeEnumParametersEmitCudaEnumTypesNotInt()
    {
        var result = TranspileGlobalKernel(
            """
            int e1 = CudaCalls.cudaDeviceGetLimit(out ulong limit, cudaLimit.cudaLimitMallocHeapSize);
            int e2 = CudaCalls.cudaDeviceGetAttribute(out int attr, cudaDeviceAttr.cudaDevAttrMaxThreadsPerBlock, 0);
            int e3 = CudaCalls.cudaDeviceGetCacheConfig(out cudaFuncCache cacheCfg);
            limitOut[0] = limit;
            attrOut[0] = attr + (cacheCfg == cudaFuncCache.cudaFuncCachePreferNone ? 1 : 0);
            errOut[0] = e1 + e2 + e3;
            """,
            "ulong* limitOut, int* attrOut, int* errOut");
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("cudaDeviceGetLimit(", result.Source, StringComparison.Ordinal);
        Assert.Contains(", cudaLimitMallocHeapSize)", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaDeviceGetAttribute(", result.Source, StringComparison.Ordinal);
        Assert.Contains(", cudaDevAttrMaxThreadsPerBlock,", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaFuncCache cacheCfg", result.Source, StringComparison.Ordinal);
        Assert.Contains("cudaDeviceGetCacheConfig(((cudaFuncCache*)(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("cudaDeviceGetCacheConfig(((int*)(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("(int)(cudaLimitMallocHeapSize)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("(int)(cudaDevAttrMaxThreadsPerBlock)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("enum cudaLimit", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("enum cudaDeviceAttr", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("enum cudaFuncCache", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InternalCudaNameTemplateAndConstevalAttributesInReferencedAssemblyTranslate()
    {
        var stubCompilation = CudaTestCompiler.CreateCompilation(InternalAttributesAssemblySource, "FunctionsInternalAttrs.cs")
            .WithAssemblyName("Supprocom.CSharp2CUDA.Functions.InternalStub");
        using var peStream = new MemoryStream();
        var emitResult = stubCompilation.Emit(peStream);
        Assert.True(emitResult.Success, string.Join(Environment.NewLine, emitResult.Diagnostics));
        var metadataRef = MetadataReference.CreateFromImage(peStream.ToArray());

        const string kernelSource = """
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            [TranspileToCUDA]
            public static unsafe class MetadataKernel
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* input, float4* output, int* counts)
                {
                    counts[0] = CudaCalls.__popc(input[0]);
                    float4 v = output[0];
                    v.x = v.x + 1.0f;
                    output[0] = v;
                }
            }
            """;

        var kernelTree = CSharpSyntaxTree.ParseText(
            SourceText.From(kernelSource, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            "MetadataKernel.cs");
        var kernelCompilation = stubCompilation
            .WithAssemblyName("Supprocom.CSharp2CUDA.Tests.Input")
            .RemoveAllSyntaxTrees()
            .AddSyntaxTrees(kernelTree)
            .AddReferences(metadataRef);
        var result = CudaTestCompiler.Transpile(kernelCompilation, new CudaTranspilationOptions
        {
            EmitLineDirectives = false
        });
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__popc(", result.Source, StringComparison.Ordinal);
        Assert.Contains("float4", result.Source, StringComparison.Ordinal);
    }
}
