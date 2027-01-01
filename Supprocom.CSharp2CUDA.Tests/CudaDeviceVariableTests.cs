using Supprocom.CSharp2CUDA.Compilation;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaDeviceVariableTests
{
    private const string AtomicStub = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [System.AttributeUsage(System.AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : System.Attribute
            {
                public string Name { get; } = name;
            }

            public static class CudaCalls
            {
                [CudaName("atomicAdd")]
                public static int atomicAdd(ref int a, int v)
                {
                    int old = a;
                    a = old + v;
                    return old;
                }
            }
        }
        """;

    private static CudaTranspilationResult TranspileModule(string members, string extra = "") =>
        CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            {{extra}}

            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """);

    [Fact]
    public void Row1DeviceMemoryScalarWithoutInitializerReadsNameNotZero()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory]
            private static int G;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__device__ int G;", result.Source, StringComparison.Ordinal);
        Assert.Contains("= G);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2DeviceMemoryScalarWithConstantInitializer()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory]
            private static int G = 10;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__device__ int G = 10;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3DeviceMemoryScalarIsWritableInKernel()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory]
            private static int G;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                G = 5;
                o[0] = G;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("&(G)", result.Source, StringComparison.Ordinal);
        Assert.Contains("= 5);", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row4ManagedScalarEmitsDeviceAndManaged()
    {
        var result = TranspileModule("""
            [CudaManaged]
            private static int H = 10;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = H;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__device__ __managed__ int H = 10;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5ManagedArrayEmitsFixedSizeArray()
    {
        var result = TranspileModule("""
            [CudaManaged(Length = 16)]
            private static readonly int[] A = new int[16];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = A[0];
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__device__ __managed__ int A[16];", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("int* A", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6ConstantMemoryScalarEmitsConstantWithInitializer()
    {
        var result = TranspileModule("""
            [CudaConstant]
            private static float C = 1.5f;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = C > 0.0f ? 1 : 0;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__constant__ float C = 1.5f;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row7WritingConstantMemoryReportsCS2CUDA031()
    {
        var result = TranspileModule("""
            [CudaConstant]
            private static float C = 1.5f;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                C = 2.0f;
                _ = o;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void Row8ManagedReadOnlyScalarReportsCS2CUDA069()
    {
        var result = TranspileModule("""
            [CudaManaged]
            private static readonly int H = 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = H;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA069");
    }

    [Fact]
    public void Row9NonStaticDeviceMemoryFieldInStructReportsCS2CUDA069()
    {
        var result = TranspileModule("""
            public struct S
            {
                [CudaDeviceMemory]
                public int x;
            }

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                S s = default;
                o[0] = s.x;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA069");
    }

    [Fact]
    public void Row10AtomicAddOnDeviceVariablePassesDirectAddress()
    {
        var result = TranspileModule(
            """
            [CudaDeviceMemory]
            private static int G;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref G, 1);
            }
            """,
            AtomicStub);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var atomicLines = result.Source
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n')
            .Where(static line => line.Contains("atomicAdd(", StringComparison.Ordinal))
            .ToArray();
        Assert.True(atomicLines.Length == 1);
        var atomicLine = atomicLines[0];
        var atomicCall = atomicLine[atomicLine.IndexOf("atomicAdd(", StringComparison.Ordinal)..];
        Assert.Contains("&(G)", atomicCall, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_temp", atomicCall, StringComparison.Ordinal);
        Assert.DoesNotContain("= G;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row11DeviceMemoryReadOnlyScalarEmitsWithoutConst()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory]
            private static readonly int G = 10;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__device__ int G = 10;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("const int G", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row12ConstantMemoryReadOnlyScalarEmitsConstantDeclaration()
    {
        var result = TranspileModule("""
            [CudaConstant]
            private static readonly int G = 10;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__constant__ int G = 10;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row13DeviceMemoryNonReadOnlyArrayReportsCS2CUDA069()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory(Length = 2)]
            private static int[] A = new int[2];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = A[0];
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA069");
    }

    [Fact]
    public void Row14DeviceMemoryNonConstantInitializerReportsCS2CUDA069()
    {
        var result = TranspileModule("""
            private static int F() => 3;

            [CudaDeviceMemory]
            private static int G = F();

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA069");
    }

    [Fact]
    public void Row15DeviceMemoryMismatchedArrayLengthReportsCS2CUDA069()
    {
        var result = TranspileModule("""
            [CudaDeviceMemory(Length = 8)]
            private static readonly int[] A = new int[16];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = A[0];
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA069");
    }

    [Fact]
    public void ConstantMemoryStructFieldWriteReportsCS2CUDA031()
    {
        var result = TranspileModule("""
            public struct Outer { public int x; public Inner inner; }
            public struct Inner { public int y; }

            [CudaConstant]
            private static Outer C;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                C.x = 5;
                _ = o;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void ConstantMemoryNestedStructFieldWriteReportsCS2CUDA031()
    {
        var result = TranspileModule("""
            public struct Outer { public int x; public Inner inner; }
            public struct Inner { public int y; }

            [CudaConstant]
            private static Outer C;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                C.inner.y = 5;
                _ = o;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void ConstantMemoryArrayOfStructElementFieldWriteReportsCS2CUDA031()
    {
        var result = TranspileModule("""
            public struct Item { public int x; }

            [CudaConstant(Length = 4)]
            private static readonly Item[] Arr = new Item[4];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                Arr[0].x = 5;
                _ = o;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void ConstantMemoryStructFieldRefAndAtomicAddReportCS2CUDA031()
    {
        var byRefResult = TranspileModule("""
            public struct Item { public int x; }

            [CudaConstant]
            private static Item C;

            [CudaDevice]
            private static void Mutate(ref int target) => target = 1;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                Mutate(ref C.x);
                _ = o;
            }
            """);
        CudaTestCompiler.AssertRefused(byRefResult, "CS2CUDA031");

        var atomicScalarResult = TranspileModule(
            """
            public struct Item { public int x; }

            [CudaConstant]
            private static Item C;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref C.x, 1);
            }
            """,
            AtomicStub);
        CudaTestCompiler.AssertRefused(atomicScalarResult, "CS2CUDA031");

        var atomicArrayResult = TranspileModule(
            """
            public struct Item { public int x; }

            [CudaConstant(Length = 4)]
            private static readonly Item[] Arr = new Item[4];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref Arr[0].x, 1);
            }
            """,
            AtomicStub);
        CudaTestCompiler.AssertRefused(atomicArrayResult, "CS2CUDA031");
    }

    [Fact]
    public void ManagedAddressInNestedStructInitializerReportsCS2CUDA069()
    {
        var compilation = CudaTestCompiler.CreateCompilation("""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaManaged]
                private static int H = 10;

                public struct Holder
                {
                    public static int* Ptr = &H;
                }

                [CudaGlobal(Name = "k")]
                public static void K(int* o)
                {
                    o[0] = *Holder.Ptr;
                }
            }
            """);
        var unit = compilation.SyntaxTrees[0].GetRoot()
            .DescendantNodes()
            .OfType<Microsoft.CodeAnalysis.CSharp.Syntax.ClassDeclarationSyntax>()
            .First();
        var diagnostics = System.Collections.Immutable.ImmutableArray.CreateBuilder<Microsoft.CodeAnalysis.Diagnostic>();
        // C# itself emits CS0212 for &H in a field initializer, so invoke CudaEmissionPlan.Create directly.
        _ = CudaEmissionPlan.Create(CudaCompilationAnalysis.Read(compilation), [unit], [], new CudaTranspilationOptions(), diagnostics);
        Assert.Contains(diagnostics, static diagnostic =>
            string.Equals(diagnostic.Id, "CS2CUDA069", StringComparison.Ordinal));
    }

    [Fact]
    public void ConstantMemoryStructPointerFieldElementWriteIsAllowed()
    {
        var result = TranspileModule("""
            public struct Params
            {
                public int* Ptr;
            }

            [CudaConstant]
            private static readonly Params C;

            [CudaGlobal(Name = "k")]
            public static void K()
            {
                C.Ptr[0] = 5;
            }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA031", StringComparison.Ordinal));
    }
}
