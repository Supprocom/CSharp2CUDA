using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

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

    [Theory]
    // Row1DeviceMemoryScalarWithoutInitializerReadsNameNotZero
    [InlineData(
        """
        [CudaDeviceMemory]
        private static int G;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = G;
        }
        """,
        "",
        "__device__ int G;",
        "= G);")]
    // Row2DeviceMemoryScalarWithConstantInitializer
    [InlineData(
        """
        [CudaDeviceMemory]
        private static int G = 10;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = G;
        }
        """,
        "",
        "__device__ int G = 10;")]
    // Row3DeviceMemoryScalarIsWritableInKernel
    [InlineData(
        """
        [CudaDeviceMemory]
        private static int G;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            G = 5;
            o[0] = G;
        }
        """,
        "",
        "&(G)",
        "= 5);")]
    // Row4ManagedScalarEmitsDeviceAndManaged
    [InlineData(
        """
        [CudaManaged]
        private static int H = 10;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = H;
        }
        """,
        "",
        "__device__ __managed__ int H = 10;")]
    // Row6ConstantMemoryScalarEmitsConstantWithInitializer
    [InlineData(
        """
        [CudaConstant]
        private static float C = 1.5f;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = C > 0.0f ? 1 : 0;
        }
        """,
        "",
        "__constant__ float C = 1.5f;")]
    // Row12ConstantMemoryReadOnlyScalarEmitsConstantDeclaration
    [InlineData(
        """
        [CudaConstant]
        private static readonly int G = 10;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = G;
        }
        """,
        "",
        "__constant__ int G = 10;")]
    public void Translates(string members, string extra, params string[] expected) =>
        AssertContains(Translated(TranspileModule(members, extra)), expected);

    [Theory]
    // Row7WritingConstantMemoryReportsCS2CUDA031
    [InlineData(
        """
        [CudaConstant]
        private static float C = 1.5f;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            C = 2.0f;
            _ = o;
        }
        """,
        "",
        "CS2CUDA031")]
    // Row8ManagedReadOnlyScalarReportsCS2CUDA069
    [InlineData(
        """
        [CudaManaged]
        private static readonly int H = 1;

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = H;
        }
        """,
        "",
        "CS2CUDA069")]
    // Row9NonStaticDeviceMemoryFieldInStructReportsCS2CUDA069
    [InlineData(
        """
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
        """,
        "",
        "CS2CUDA069")]
    // Row13DeviceMemoryNonReadOnlyArrayReportsCS2CUDA069
    [InlineData(
        """
        [CudaDeviceMemory(Length = 2)]
        private static int[] A = new int[2];

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = A[0];
        }
        """,
        "",
        "CS2CUDA069")]
    // Row14DeviceMemoryNonConstantInitializerReportsCS2CUDA069
    [InlineData(
        """
        private static int F() => 3;

        [CudaDeviceMemory]
        private static int G = F();

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = G;
        }
        """,
        "",
        "CS2CUDA069")]
    // Row15DeviceMemoryMismatchedArrayLengthReportsCS2CUDA069
    [InlineData(
        """
        [CudaDeviceMemory(Length = 8)]
        private static readonly int[] A = new int[16];

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            o[0] = A[0];
        }
        """,
        "",
        "CS2CUDA069")]
    // ConstantMemoryStructFieldWriteReportsCS2CUDA031
    [InlineData(
        """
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
        """,
        "",
        "CS2CUDA031")]
    // ConstantMemoryNestedStructFieldWriteReportsCS2CUDA031
    [InlineData(
        """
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
        """,
        "",
        "CS2CUDA031")]
    // ConstantMemoryArrayOfStructElementFieldWriteReportsCS2CUDA031
    [InlineData(
        """
        public struct Item { public int x; }

        [CudaConstant(Length = 4)]
        private static readonly Item[] Arr = new Item[4];

        [CudaGlobal(Name = "k")]
        public static void K(int* o)
        {
            Arr[0].x = 5;
            _ = o;
        }
        """,
        "",
        "CS2CUDA031")]
    public void Refuses(string members, string extra, string id) =>
        AssertRefused(TranspileModule(members, extra), id);

    [Fact]
    public void Row5ManagedArrayEmitsFixedSizeArray()
    {
        var cuda = Translated(TranspileModule("""
            [CudaManaged(Length = 16)]
            private static readonly int[] A = new int[16];

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = A[0];
            }
            """));
        Assert.Contains("__device__ __managed__ int A[16];", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("int* A", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row10AtomicAddOnDeviceVariablePassesDirectAddress()
    {
        var cuda = Translated(TranspileModule(
            """
            [CudaDeviceMemory]
            private static int G;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref G, 1);
            }
            """,
            AtomicStub));
        var atomicLines = cuda
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Split('\n')
            .Where(static line => line.Contains("atomicAdd(", StringComparison.Ordinal))
            .ToArray();
        Assert.True(atomicLines.Length == 1);
        var atomicLine = atomicLines[0];
        var atomicCall = atomicLine[atomicLine.IndexOf("atomicAdd(", StringComparison.Ordinal)..];
        Assert.Contains("&(G)", atomicCall, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_temp", atomicCall, StringComparison.Ordinal);
        Assert.DoesNotContain("= G;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Row11DeviceMemoryReadOnlyScalarEmitsWithoutConst()
    {
        var cuda = Translated(TranspileModule("""
            [CudaDeviceMemory]
            private static readonly int G = 10;

            [CudaGlobal(Name = "k")]
            public static void K(int* o)
            {
                o[0] = G;
            }
            """));
        Assert.Contains("__device__ int G = 10;", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("const int G", cuda, StringComparison.Ordinal);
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
        AssertRefused(byRefResult, "CS2CUDA031");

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
        AssertRefused(atomicScalarResult, "CS2CUDA031");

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
        AssertRefused(atomicArrayResult, "CS2CUDA031");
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
        _ = CudaEmissionPlan.Create(compilation, [unit], [], new CudaTranspilationOptions(), diagnostics);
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
