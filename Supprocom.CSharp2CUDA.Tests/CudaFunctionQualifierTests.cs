using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionQualifierTests
{
    private static readonly CudaTranspilationOptions NoLineDirectives = new()
    {
        EmitLineDirectives = false,
        NewLine = "\n"
    };

    private static CudaTranspilationResult TranspileModule(string members, CudaTranspilationOptions? options = null) =>
        CudaTestCompiler.Transpile(
            $$"""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """,
            options);

    private static string[] NonEmptyTrimmedLines(string source) =>
        source.Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n')
            .Select(static line => line.Trim())
            .Where(static line => line.Length > 0)
            .ToArray();

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Fact]
    public void Row1NvPureOnDeviceMethodEmitsAfterDevice()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaNvPure]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ __nv_pure__ int F(int x)"));
    }

    [Fact]
    public void Row2AggressiveInliningAndNvPureEmitInOrder()
    {
        var result = TranspileModule("""
            [CudaDevice, MethodImpl(MethodImplOptions.AggressiveInlining), CudaNvPure]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ __forceinline__ __nv_pure__ int F("));
    }

    [Fact]
    public void Row3InlineHintEmitsInlineHintKeyword()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaInlineHint]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ __inline_hint__ int F("));
    }

    [Fact]
    public void Row4NvAbiWithPreserveDataOnlyOmitsPreserveControl()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaNvAbi(PreserveData = 16)]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "#pragma nv_abi preserve_n_data(16)\n__device__ int F("));
        Assert.DoesNotContain("preserve_n_control", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5NvAbiWithBothValuesEmitsSingleLineAbovePrototypeAndDefinition()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaNvAbi(PreserveData = 16, PreserveControl = 8)]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "#pragma nv_abi preserve_n_data(16) preserve_n_control(8)\n__device__ int F("));
    }

    [Fact]
    public void Row6NvAbiWithNeitherValueSetReportsCS2CUDA067()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaNvAbi]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row7NvAbiOnKernelReportsCS2CUDA067()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k"), CudaNvAbi(PreserveData = 16)]
            public static void K(int* o)
            {
                o[0] = 1;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row8MmaThroughputOnKernelEmitsPragmaDirectlyAboveExternCGlobal()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k"), CudaMmaThroughput]
            public static void K(int* o)
            {
                o[0] = 1;
            }
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var lines = NonEmptyTrimmedLines(result.Source);
        var hits = 0;
        for (var i = 0; i < lines.Length - 1; i++)
        {
            if (string.Equals(lines[i], "#pragma nv_mma_throughput", StringComparison.Ordinal) &&
                lines[i + 1].StartsWith("extern \"C\" __global__", StringComparison.Ordinal))
            {
                hits++;
            }
        }
        Assert.Equal(2, hits);
    }

    [Fact]
    public void Row9MmaThroughputOnDeviceMethodReportsCS2CUDA067()
    {
        var result = TranspileModule("""
            [CudaDevice, CudaMmaThroughput]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row10NoInliningAndAggressiveInliningEmitExpectedKeywords()
    {
        var result = TranspileModule("""
            [CudaDevice, MethodImpl(MethodImplOptions.NoInlining)]
            private static int A(int x) => x + 1;

            [CudaDevice, MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int B(int x) => x + 2;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = A(1) + B(2);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ __noinline__ int A("));
        Assert.Equal(2, Count(result.Source, "__device__ __forceinline__ int B("));
    }

    [Theory]
    [InlineData("AggressiveOptimization")]
    [InlineData("NoOptimization")]
    public void MethodImplOptimizationOptionsEmitNoInlineKeywordAndSucceed(string option)
    {
        var result = TranspileModule($$"""
            [CudaDevice, MethodImpl(MethodImplOptions.{{option}})]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var fDeclLines = 0;
        foreach (var line in NonEmptyTrimmedLines(result.Source))
        {
            if (!line.Contains("int F(", StringComparison.Ordinal))
                continue;
            fDeclLines++;
            Assert.Contains("__device__ int F(", line, StringComparison.Ordinal);
            Assert.DoesNotContain("__noinline__", line, StringComparison.Ordinal);
            Assert.DoesNotContain("__forceinline__", line, StringComparison.Ordinal);
            Assert.DoesNotContain("__inline_hint__", line, StringComparison.Ordinal);
        }
        Assert.Equal(2, fDeclLines);
    }

    [Theory]
    [InlineData("Synchronized")]
    [InlineData("InternalCall")]
    [InlineData("Unmanaged")]
    public void MethodImplUnsupportedOptionsReportCS2CUDA005(string option)
    {
        var result = TranspileModule($$"""
            [CudaDevice, MethodImpl(MethodImplOptions.{{option}})]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("NoInlining")]
    [InlineData("AggressiveInlining")]
    public void CudaInlineHintCombinedWithMethodImplInliningReportsCS2CUDA067(string option)
    {
        var result = TranspileModule($$"""
            [CudaDevice, CudaInlineHint, MethodImpl(MethodImplOptions.{{option}})]
            private static int F(int x) => x + 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = F(1);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void CudaInlineHintOnKernelReportsCS2CUDA067()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k"), CudaInlineHint]
            public static void K(int* o)
            {
                o[0] = 1;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }
}
