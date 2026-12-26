using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaKernelQualifierTests
{
    private const string ClusterDimsStub = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [System.AttributeUsage(System.AttributeTargets.Method)]
            public sealed class ClusterDimsAttribute : System.Attribute
            {
                public ClusterDimsAttribute() { }
                public ClusterDimsAttribute(uint x, uint y = 1, uint z = 1)
                {
                    _ = x;
                    _ = y;
                    _ = z;
                }
            }
        }
        """;

    private static CudaTranspilationResult TranspileKernel(string attributes, string extraMembers = "") =>
        CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{ClusterDimsStub}}

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{extraMembers}}
                {{attributes}}
                [CudaGlobal(Name = "k")]
                public static void K(float* a)
                {
                    a[0] = 1.0f;
                }
            }
            """);

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Fact]
    public void Row1LaunchBoundsOneArgEmitsSingleArgTwice()
    {
        var result = TranspileKernel("[CudaLaunchBounds(128)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __launch_bounds__(128) k(float* a)"));
    }

    [Fact]
    public void Row2LaunchBoundsTwoArgsEmitsTwoArgs()
    {
        var result = TranspileKernel("[CudaLaunchBounds(128, 2)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __launch_bounds__(128, 2) k(float* a)"));
    }

    [Fact]
    public void Row3LaunchBoundsThreeArgsEmitsThreeArgs()
    {
        var result = TranspileKernel("[CudaLaunchBounds(128, 2, 4)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __launch_bounds__(128, 2, 4) k(float* a)"));
    }

    [Fact]
    public void Row4MaxRegistersEmitsMaxnreg()
    {
        var result = TranspileKernel("[CudaMaxRegisters(32)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __maxnreg__(32) k("));
    }

    [Fact]
    public void Row5LaunchBoundsAndMaxRegistersTogetherReportsCS2CUDA067()
    {
        var result = TranspileKernel("[CudaLaunchBounds(128), CudaMaxRegisters(32)]");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row6LaunchBoundsWithZeroReportsCS2CUDA067()
    {
        var result = TranspileKernel("[CudaLaunchBounds(0)]");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row7LaunchBoundsOnDeviceMethodReportsCS2CUDA067()
    {
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{ClusterDimsStub}}

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaDevice, CudaLaunchBounds(128)]
                private static void Helper(float* a)
                {
                    a[0] = 1.0f;
                }

                [CudaGlobal(Name = "k")]
                public static void K(float* a)
                {
                    Helper(a);
                }
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row8ClusterDimsThreeArgsEmitsThreeValues()
    {
        var result = TranspileKernel("[ClusterDims(2, 1, 1)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __cluster_dims__(2, 1, 1) k("));
    }

    [Fact]
    public void Row9ClusterDimsParameterlessEmitsEmptyParens()
    {
        var result = TranspileKernel("[ClusterDims]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __cluster_dims__() k("));
    }

    [Fact]
    public void Row10ClusterDimsAndLaunchBoundsEmitInCanonicalOrder()
    {
        var result = TranspileKernel("[ClusterDims(2)][CudaLaunchBounds(64)]");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "void __launch_bounds__(64) __cluster_dims__(2, 1, 1) k("));
    }

    [Fact]
    public void Row11LaunchBoundsWithConstExpressionEmitsFoldedValue()
    {
        var result = TranspileKernel("[CudaLaunchBounds(T * 2)]", "private const int T = 64;");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__launch_bounds__(128)"));
        Assert.DoesNotContain("T * 2", result.Source, StringComparison.Ordinal);
    }
}
