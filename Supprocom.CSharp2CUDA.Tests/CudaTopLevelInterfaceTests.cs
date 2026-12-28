using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaTopLevelInterfaceTests
{
    private const string StaticAbstractGlobalTopLevel = """
        using Supprocom.CSharp2CUDA;

        internal interface IOp
        {
            static abstract int Do(int a);
        }

        internal struct Twice : IOp
        {
            public static int Do(int a) => a * 2;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaDevice]
            private static int G<T>(int a) where T : struct, IOp => T.Do(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = G<Twice>(output[1]);
            }
        }
        """;

    private const string StaticAbstractGlobalNested = """
        using Supprocom.CSharp2CUDA;

        internal struct Twice : Module.IOp
        {
            public static int Do(int a) => a * 2;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            internal interface IOp
            {
                static abstract int Do(int a);
            }

            [CudaDevice]
            private static int G<T>(int a) where T : struct, IOp => T.Do(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = G<Twice>(output[1]);
            }
        }
        """;

    private const string StaticAbstractNamespaceTopLevel = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal interface IOp
            {
                static abstract int Do(int a);
            }

            internal struct Twice : IOp
            {
                public static int Do(int a) => a * 2;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                [CudaDevice]
                private static int G<T>(int a) where T : struct, IOp => T.Do(a);

                [CudaGlobal]
                private static void Run(int* output)
                {
                    output[0] = G<Twice>(output[1]);
                }
            }
        }
        """;

    private const string StaticAbstractNamespaceFileScoped = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        internal interface IOp
        {
            static abstract int Do(int a);
        }

        internal struct Twice : IOp
        {
            public static int Do(int a) => a * 2;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaDevice]
            private static int G<T>(int a) where T : struct, IOp => T.Do(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = G<Twice>(output[1]);
            }
        }
        """;

    private const string StaticAbstractNamespaceNested = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal struct Twice : Module.IOp
            {
                public static int Do(int a) => a * 2;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                internal interface IOp
                {
                    static abstract int Do(int a);
                }

                [CudaDevice]
                private static int G<T>(int a) where T : struct, IOp => T.Do(a);

                [CudaGlobal]
                private static void Run(int* output)
                {
                    output[0] = G<Twice>(output[1]);
                }
            }
        }
        """;

    private const string InstanceGlobalTopLevel = """
        using Supprocom.CSharp2CUDA;

        internal interface IBump
        {
            int Up(int a);
        }

        internal struct One : IBump
        {
            public int Up(int a) => a + 1;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaDevice]
            private static int Apply<T>(T b, int a) where T : struct, IBump => b.Up(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = Apply(new One(), output[1]);
            }
        }
        """;

    private const string InstanceGlobalNested = """
        using Supprocom.CSharp2CUDA;

        internal struct One : Module.IBump
        {
            public int Up(int a) => a + 1;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            internal interface IBump
            {
                int Up(int a);
            }

            [CudaDevice]
            private static int Apply<T>(T b, int a) where T : struct, IBump => b.Up(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = Apply(new One(), output[1]);
            }
        }
        """;

    private const string InstanceNamespaceTopLevel = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal interface IBump
            {
                int Up(int a);
            }

            internal struct One : IBump
            {
                public int Up(int a) => a + 1;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                [CudaDevice]
                private static int Apply<T>(T b, int a) where T : struct, IBump => b.Up(a);

                [CudaGlobal]
                private static void Run(int* output)
                {
                    output[0] = Apply(new One(), output[1]);
                }
            }
        }
        """;

    private const string InstanceNamespaceNested = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal struct One : Module.IBump
            {
                public int Up(int a) => a + 1;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                internal interface IBump
                {
                    int Up(int a);
                }

                [CudaDevice]
                private static int Apply<T>(T b, int a) where T : struct, IBump => b.Up(a);

                [CudaGlobal]
                private static void Run(int* output)
                {
                    output[0] = Apply(new One(), output[1]);
                }
            }
        }
        """;

    private const string MarkerGlobalTopLevel = """
        using Supprocom.CSharp2CUDA;

        internal interface IMarker
        {
        }

        internal struct Tagged : IMarker
        {
            public int V;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaGlobal]
            private static void Run(Tagged* items, int* output)
            {
                output[0] = items[0].V;
            }
        }
        """;

    private const string MarkerGlobalNested = """
        using Supprocom.CSharp2CUDA;

        internal struct Tagged : Module.IMarker
        {
            public int V;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            internal interface IMarker
            {
            }

            [CudaGlobal]
            private static void Run(Tagged* items, int* output)
            {
                output[0] = items[0].V;
            }
        }
        """;

    private const string MarkerNamespaceTopLevel = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal interface IMarker
            {
            }

            internal struct Tagged : IMarker
            {
                public int V;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                [CudaGlobal]
                private static void Run(Tagged* items, int* output)
                {
                    output[0] = items[0].V;
                }
            }
        }
        """;

    private const string MarkerNamespaceNested = """
        using Supprocom.CSharp2CUDA;

        namespace Demo
        {
            internal struct Tagged : Module.IMarker
            {
                public int V;
            }

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                internal interface IMarker
                {
                }

                [CudaGlobal]
                private static void Run(Tagged* items, int* output)
                {
                    output[0] = items[0].V;
                }
            }
        }
        """;

    private const string InterfaceTypedLocalCall = """
        using Supprocom.CSharp2CUDA;

        internal interface IBump
        {
            int Up(int a);
        }

        internal struct One : IBump
        {
            public int Up(int a) => a + 1;
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaGlobal]
            private static void Run(int* output)
            {
                IBump b = new One();
                output[0] = b.Up(output[1]);
            }
        }
        """;

    private const string InterfaceTypedParameterCall = """
        using Supprocom.CSharp2CUDA;

        internal interface IBump
        {
            int Up(int a);
        }

        [TranspileToCUDA]
        internal static unsafe class Module
        {
            [CudaDevice]
            private static int Apply(IBump b, int a) => b.Up(a);

            [CudaGlobal]
            private static void Run(int* output)
            {
                output[0] = output[1];
            }
        }
        """;

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TopLevelStaticAbstractInterfaceProducesByteIdenticalCudaToNested(bool attributedClassesOnly)
    {
        var topLevel = Transpile(StaticAbstractGlobalTopLevel, attributedClassesOnly);
        var nested = Transpile(StaticAbstractGlobalNested, attributedClassesOnly);

        AssertSucceeded(topLevel);
        AssertSucceeded(nested);
        Assert.Equal(nested.Source, topLevel.Source);
        Assert.Contains("extern \"C\" __global__ void Run(int* output)", topLevel.Source, StringComparison.Ordinal);
        Assert.Contains("_Module_G_", topLevel.Source, StringComparison.Ordinal);
        Assert.Contains("_Twice_Do_", topLevel.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NamespaceScopedStaticAbstractInterfaceProducesByteIdenticalCudaToNested(bool attributedClassesOnly)
    {
        var blockScoped = Transpile(StaticAbstractNamespaceTopLevel, attributedClassesOnly);
        var fileScoped = Transpile(StaticAbstractNamespaceFileScoped, attributedClassesOnly);
        var nested = Transpile(StaticAbstractNamespaceNested, attributedClassesOnly);

        AssertSucceeded(blockScoped);
        AssertSucceeded(fileScoped);
        AssertSucceeded(nested);
        Assert.Equal(nested.Source, blockScoped.Source);
        Assert.Equal(nested.Source, fileScoped.Source);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void TopLevelInstanceInterfaceProducesByteIdenticalCudaToNested(bool attributedClassesOnly)
    {
        var topLevel = Transpile(InstanceGlobalTopLevel, attributedClassesOnly);
        var nested = Transpile(InstanceGlobalNested, attributedClassesOnly);

        AssertSucceeded(topLevel);
        AssertSucceeded(nested);
        Assert.Equal(nested.Source, topLevel.Source);
        Assert.Contains("extern \"C\" __global__ void Run(int* output)", topLevel.Source, StringComparison.Ordinal);
        Assert.Contains("_Module_Apply_", topLevel.Source, StringComparison.Ordinal);
        Assert.Contains("_One_Up_", topLevel.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void NamespaceScopedInstanceInterfaceProducesByteIdenticalCudaToNested(bool attributedClassesOnly)
    {
        var topLevel = Transpile(InstanceNamespaceTopLevel, attributedClassesOnly);
        var nested = Transpile(InstanceNamespaceNested, attributedClassesOnly);

        AssertSucceeded(topLevel);
        AssertSucceeded(nested);
        Assert.Equal(nested.Source, topLevel.Source);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void StructImplementingTopLevelMarkerInterfaceTranslatesCleanly(bool attributedClassesOnly)
    {
        var globalTopLevel = Transpile(MarkerGlobalTopLevel, attributedClassesOnly);
        var globalNested = Transpile(MarkerGlobalNested, attributedClassesOnly);
        var namespaceTopLevel = Transpile(MarkerNamespaceTopLevel, attributedClassesOnly);
        var namespaceNested = Transpile(MarkerNamespaceNested, attributedClassesOnly);

        AssertSucceeded(globalTopLevel);
        AssertSucceeded(globalNested);
        AssertSucceeded(namespaceTopLevel);
        AssertSucceeded(namespaceNested);
        Assert.Equal(globalNested.Source, globalTopLevel.Source);
        Assert.Equal(namespaceNested.Source, namespaceTopLevel.Source);
        Assert.Contains("struct Tagged", globalTopLevel.Source, StringComparison.Ordinal);
        Assert.Contains("int V;", globalTopLevel.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InterfaceTypedLocalVariableCallIsStillRefused(bool attributedClassesOnly)
    {
        var result = Transpile(InterfaceTypedLocalCall, attributedClassesOnly);

        CudaTestCompiler.AssertRefused(result);
        Assert.Empty(result.Source);
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => diagnostic.ToString().Contains("InterfaceDeclaration", StringComparison.Ordinal));
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA026", StringComparison.Ordinal));
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA030", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void InterfaceTypedParameterCallIsStillRefused(bool attributedClassesOnly)
    {
        var result = Transpile(InterfaceTypedParameterCall, attributedClassesOnly);

        CudaTestCompiler.AssertRefused(result);
        Assert.Empty(result.Source);
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => diagnostic.ToString().Contains("InterfaceDeclaration", StringComparison.Ordinal));
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA007", StringComparison.Ordinal));
        Assert.Contains(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA026", StringComparison.Ordinal));
    }

    private static CudaTranspilationResult Transpile(string source, bool attributedClassesOnly)
    {
        var options = new CudaTranspilationOptions { EmitLineDirectives = false };
        return attributedClassesOnly
            ? CudaTestCompiler.Transpile(source, options)
            : CudaTranspiler.Transpile(CudaTestCompiler.CreateCompilation(source), options);
    }

    private static void AssertSucceeded(CudaTranspilationResult result) =>
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
}
