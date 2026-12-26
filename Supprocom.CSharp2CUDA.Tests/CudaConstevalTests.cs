using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaConstevalTests
{
    private const string AttributeStub = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.Method | AttributeTargets.Constructor)]
            public sealed class CudaConstevalAttribute : Attribute;

            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;
        }
        """;

    [Fact]
    public void ExpressionBodyConstevalMethodEmitsLiteralDirectly()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstHelpers
            {
                [CudaConsteval]
                public static int Square(int x) => x * x;
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = ConstHelpers.Square(6);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("36", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Square", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void BlockBodyConstevalWithLoopBranchesAndNestedCallEmitsLiteral()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstHelpers
            {
                [CudaConsteval]
                public static int Double(int x) => x << 1;

                [CudaConsteval]
                public static int SumEven(int n)
                {
                    int acc = 0;
                    for (int i = 1; i <= n; i++)
                    {
                        if ((i & 1) == 0)
                            acc += Double(i);
                        else
                            acc += i > 2 ? 1 : 0;
                    }
                    return acc;
                }
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalLoopModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = ConstHelpers.SumEven(4);
                }
            }
            """;
        // i=1:0, i=2:4, i=3:1, i=4:8 => 13
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("= 13)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("SumEven", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Double", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalConstructorEmitsAggregateInitializer()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            public struct Pair
            {
                public int First;
                public int Second;

                [CudaConsteval]
                public Pair(int a, int b)
                {
                    First = a + b;
                    Second = a * b;
                }
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalCtorModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    Pair p = new Pair(3, 5);
                    output[0] = p.First + p.Second;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Pair{ 8, 15 }", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalNonConstantArgumentIsRefusedWithCs2Cuda072()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstHelpers
            {
                [CudaConsteval]
                public static int Square(int x) => x * x;
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalBadArgModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int n)
                {
                    output[0] = ConstHelpers.Square(n);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA072");
    }

    [Fact]
    public void ConstevalUnsupportedBodyIsRefusedWithCs2Cuda005()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstHelpers
            {
                public static int RuntimeOnly(int x) => x + 1;

                [CudaConsteval]
                public static int Bad(int x) => RuntimeOnly(x);
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalBadBodyModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = ConstHelpers.Bad(5);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void ConstevalTemplateArgumentEvaluatesAtCompileTime()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            namespace Supprocom.CSharp2CUDA.Functions
            {
                public static class CudaCalls
                {
                    [CudaName("my_kernel_op")]
                    public static int Op([CudaTemplateArgument] int n, int x) => x;
                }
            }

            internal static class ConstHelpers
            {
                [CudaConsteval]
                public static int Lanes() => 4 * 2;
            }

            [TranspileToCUDA]
            public static unsafe class ConstevalTemplateModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output, int x)
                {
                    output[0] = CudaCalls.Op(ConstHelpers.Lanes(), x);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("my_kernel_op<8>(", result.Source, StringComparison.Ordinal);
    }
}
