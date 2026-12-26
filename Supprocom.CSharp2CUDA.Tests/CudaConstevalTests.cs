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

    [Fact]
    public void ConstevalConstructorRunsFieldInitializersAndChainedThis()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            public struct S
            {
                public int X = 5;
                public int Y;

                [CudaConsteval]
                public S(int y)
                {
                    Y = y;
                }

                [CudaConsteval]
                public S(int y, int extra) : this(y + extra)
                {
                }
            }

            [TranspileToCUDA]
            public static unsafe class ChainedCtorModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    S a = new S(3);
                    S b = new S(3, 4);
                    output[0] = a.X + a.Y + b.X + b.Y;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("S{ 5, 3 }", result.Source, StringComparison.Ordinal);
        Assert.Contains("S{ 5, 7 }", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalMethodCallingConstevalConstructorPassesArguments()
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
                public Pair(int first, int second)
                {
                    First = first;
                    Second = second;
                }
            }

            internal static class ConstFactory
            {
                [CudaConsteval]
                public static Pair Make(int a) => new Pair(a, 2);
            }

            [TranspileToCUDA]
            public static unsafe class NestedCtorModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    Pair p = ConstFactory.Make(4);
                    output[0] = p.First + p.Second;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Pair{ 4, 2 }", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalDoubleToUInt64AboveInt64MaxPreservesValue()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstCast
            {
                [CudaConsteval]
                public static ulong Convert(double value) => unchecked((ulong)value);
            }

            [TranspileToCUDA]
            public static unsafe class ULongCastModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(ulong* output)
                {
                    output[0] = ConstCast.Convert(1.0e19);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("10000000000000000000ull", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalCheckedOverflowIsRefusedWithCs2Cuda005()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstChecked
            {
                [CudaConsteval]
                public static int AddOne(int value) => checked(value + 1);
            }

            [TranspileToCUDA]
            public static unsafe class CheckedOverflowModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    output[0] = ConstChecked.AddOne(int.MaxValue);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void ConstevalCheckedUInt32IncrementOverflowIsRefusedAndDecrementAboveInt32MaxSucceeds()
    {
        var overflowSource = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstUInt
            {
                [CudaConsteval]
                public static uint IncMax(uint u) => checked(++u);
            }

            [TranspileToCUDA]
            public static unsafe class UIntIncOverflowModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* output)
                {
                    output[0] = ConstUInt.IncMax(uint.MaxValue);
                }
            }
            """;
        var overflow = CudaTestCompiler.Transpile(overflowSource);
        CudaTestCompiler.AssertRefused(overflow, "CS2CUDA005");

        var okSource = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            internal static class ConstUInt
            {
                [CudaConsteval]
                public static uint DecHigh(uint u) => checked(--u);
            }

            [TranspileToCUDA]
            public static unsafe class UIntDecHighModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(uint* output)
                {
                    output[0] = ConstUInt.DecHigh(3_000_000_000u);
                }
            }
            """;
        var ok = CudaTestCompiler.Transpile(okSource, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(ok.Succeeded, string.Join(Environment.NewLine, ok.Diagnostics));
        Assert.Contains("2999999999u", ok.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalConstructorDefaultsNestedStruct()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            public struct Inner
            {
                public int Value;
            }

            public struct Outer
            {
                public Inner Nested;
                public int Tag;

                [CudaConsteval]
                public Outer(int tag)
                {
                    Tag = tag;
                }
            }

            [TranspileToCUDA]
            public static unsafe class NestedDefaultModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    Outer o = new Outer(9);
                    output[0] = o.Tag;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Outer{ Inner{ 0 }, 9 }", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalTemplateArgumentFormatsFloatSuffixAndRejectsNegativeZero()
    {
        var okSource = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            namespace Supprocom.CSharp2CUDA.Functions
            {
                public static class CudaCalls
                {
                    [CudaName("my_float_op")]
                    public static float Op([CudaTemplateArgument] float scale, float x) => x;
                }
            }

            internal static class ConstFloat
            {
                [CudaConsteval]
                public static float NegZero() => -0.0f;
            }

            [TranspileToCUDA]
            public static unsafe class FloatTemplateOkModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* output, float x)
                {
                    output[0] = CudaCalls.Op(1.5f, x);
                }
            }
            """;
        var ok = CudaTestCompiler.Transpile(okSource, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(ok.Succeeded, string.Join(Environment.NewLine, ok.Diagnostics));
        Assert.Contains("my_float_op<1.5f>(", ok.Source, StringComparison.Ordinal);

        var badSource = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            namespace Supprocom.CSharp2CUDA.Functions
            {
                public static class CudaCalls
                {
                    [CudaName("my_float_op")]
                    public static float Op([CudaTemplateArgument] float scale, float x) => x;
                }
            }

            internal static class ConstFloat
            {
                [CudaConsteval]
                public static float NegZero() => -0.0f;
            }

            [TranspileToCUDA]
            public static unsafe class FloatTemplateBadModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(float* output, float x)
                {
                    output[0] = CudaCalls.Op(ConstFloat.NegZero(), x);
                }
            }
            """;
        var bad = CudaTestCompiler.Transpile(badSource);
        CudaTestCompiler.AssertRefused(bad, "CS2CUDA072");
    }
}
