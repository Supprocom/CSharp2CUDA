using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaGridConstantTests
{
    private static CudaTranspilationResult TranspileModule(string members, string extraTypes = "") =>
        CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            public struct S
            {
                public int n;
                public int m;
            }

            {{extraTypes}}

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """);

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Fact]
    public void Row1GridConstantStructEmitsByValueTwiceAndKeepsManifestType()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in S s, int* a)
            {
                a[0] = s.n;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(const __grid_constant__ S s, int* a)"));
        Assert.True(result.Manifest.Kernels.Length == 1);
        var kernel = result.Manifest.Kernels[0];
        Assert.Equal("S", kernel.Parameters[0].CudaType);
    }

    [Fact]
    public void Row2GridConstantMemberReadUsesValueNotDereference()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in S s, int* a)
            {
                a[0] = s.n;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("(s).n", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("(*(s))", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("s->", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3GridConstantScalarEmitsByValue()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in int v, int* a)
            {
                a[0] = v;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "const __grid_constant__ int v"));
    }

    [Fact]
    public void Row4GridConstantByValueParameterReportsCS2CUDA068()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] S s)
            {
                _ = s.n;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA068");
    }

    [Fact]
    public void Row5GridConstantRefParameterReportsCS2CUDA068()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] ref S s)
            {
                _ = s.n;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA068");
    }

    [Fact]
    public void Row6GridConstantOnDeviceParameterReportsCS2CUDA068()
    {
        var result = TranspileModule("""
            [CudaDevice]
            private static int F([CudaGridConstant] in S s) => s.n;

            [CudaGlobal(Name = "k")]
            public static void K(int* a)
            {
                S s = default;
                a[0] = F(in s);
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA068");
    }

    [Fact]
    public void Row7InParameterWithoutGridConstantRemainsCS2CUDA028()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K(in S s)
            {
                _ = s.n;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA028");
    }

    [Fact]
    public void Row8PassingGridConstantAsInToDeviceFunctionTakesAddress()
    {
        var result = TranspileModule("""
            [CudaDevice]
            private static int F(in S s) => s.n;

            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in S s, int* a)
            {
                a[0] = F(in s);
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "__device__ int F(const S* s)"));
        Assert.Contains("F(&(s))", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row9TwoGridConstantsAndPointerKeepOrderAndQualifiers()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in S a, int* o, [CudaGridConstant] in int b)
            {
                o[0] = a.n + b;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(const __grid_constant__ S a, int* o, const __grid_constant__ int b)"));
    }

    [Fact]
    public void Row10GridConstantWithFunctionsStructStubUsesCudaName()
    {
        const string functionsStub = """
            namespace Supprocom.CSharp2CUDA.Functions
            {
                [System.AttributeUsage(System.AttributeTargets.All)]
                public sealed class CudaNameAttribute(string name) : System.Attribute
                {
                    public string Name { get; } = name;
                }

                [CudaName("float4")]
                public struct Float4
                {
                    public float x;
                    public float y;
                    public float z;
                    public float w;
                }
            }
            """;
        var result = TranspileModule(
            """
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in Supprocom.CSharp2CUDA.Functions.Float4 s, float* a)
            {
                a[0] = s.x;
            }
            """,
            functionsStub);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "const __grid_constant__ float4 s"));
    }

    [Fact]
    public void GridConstantPointerPlacesQualifiersAfterStarAndAllowsPointeeWrite()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in int* p)
            {
                p[0] = 42;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, "k(int* const __grid_constant__ p)"));
        Assert.DoesNotContain("const __grid_constant__ int* p", result.Source, StringComparison.Ordinal);
        var kernel = result.Manifest.Kernels[0];
        Assert.Equal("int*", kernel.Parameters[0].CudaType);
    }

    [Fact]
    public void GridConstantPointerWithRestrictAndReadOnlyAndDoublePointer()
    {
        var restrictResult = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant][CudaRestrict] in int* p)
            {
                p[0] = 42;
            }
            """);
        Assert.True(restrictResult.Succeeded, string.Join(Environment.NewLine, restrictResult.Diagnostics));
        Assert.Equal(2, Count(restrictResult.Source, "k(int* const __grid_constant__ __restrict__ p)"));

        var readOnlyResult = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant][CudaReadOnly] in int* p, int* o)
            {
                o[0] = p[0];
            }
            """);
        Assert.True(readOnlyResult.Succeeded, string.Join(Environment.NewLine, readOnlyResult.Diagnostics));
        Assert.Equal(2, Count(readOnlyResult.Source, "k(const int* const __grid_constant__ p, int* o)"));

        var doublePtrResult = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K([CudaGridConstant] in int** p)
            {
                p[0][0] = 42;
            }
            """);
        Assert.True(doublePtrResult.Succeeded, string.Join(Environment.NewLine, doublePtrResult.Diagnostics));
        Assert.Equal(2, Count(doublePtrResult.Source, "k(int** const __grid_constant__ p)"));
    }
}
