using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaRestrictTests
{
    private static CudaTranspilationResult TranspileModule(string members) =>
        CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """);

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Fact]
    public void Row1SinglePointerParameterEmitsRestrictTwiceAndLeavesManifestUnchanged()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict] float* a)
            {
                a[0] = 1.0f;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(float* __restrict__ a)"));
        Assert.True(result.Manifest.Kernels.Length == 1);
        var kernel = result.Manifest.Kernels[0];
        Assert.True(kernel.Parameters.Length == 1);
        var parameter = kernel.Parameters[0];
        Assert.Equal("float*", parameter.CudaType);
    }

    [Fact]
    public void Row2OnlyMarkedPointerParameterGetsRestrict()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict] float* a, float* b)
            {
                a[0] = b[0];
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(float* __restrict__ a, float* b)"));
    }

    [Fact]
    public void Row3RestrictCombinedWithReadOnlyEmitsConstAndRestrict()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict][CudaReadOnly] float* a)
            {
                _ = a[0];
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(const float* __restrict__ a)"));
    }

    [Fact]
    public void Row4RestrictOnPointerToPointerStandsAfterLastStar()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict] float** a)
            {
                a[0][0] = 1.0f;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(float** __restrict__ a)"));
        Assert.DoesNotContain("float* __restrict__* a", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5RestrictOnNonPointerParameterReportsCS2CUDA065()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict] int n)
            {
                _ = n;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA065");
    }

    [Fact]
    public void Row6UnmarkedPointerParameterHasNoRestrict()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K(float* a)
            {
                a[0] = 1.0f;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(float* a)"));
        Assert.DoesNotContain("__restrict__", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row7DeviceFunctionPointerParameterEmitsRestrictTwice()
    {
        var result = TranspileModule("""
            [CudaDevice]
            private static void F([CudaRestrict] int* p)
            {
                p[0] = 1;
            }

            [CudaGlobal(Name = "k")]
            public static void K(int* a)
            {
                F(a);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ void F(int* __restrict__ p)"));
    }

    [Fact]
    public void Row8RestrictOnVoidPointerEmitsRestrictAfterStar()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaRestrict] void* a)
            {
                _ = a;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(void* __restrict__ a)"));
    }
}
