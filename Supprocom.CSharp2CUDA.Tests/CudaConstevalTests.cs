using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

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

    private static readonly CudaTranspilationOptions NoLines = new() { EmitLineDirectives = false };

    private static string Kernel(string types, string body, string parameters) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        {{AttributeStub}}

        {{types}}

        [TranspileToCUDA]
        public static unsafe class Module
        {
            [CudaGlobal(Name = "k")]
            public static void K({{parameters}})
            {
                {{body}}
            }
        }
        """;

    [Theory]
    // ConstevalConstructorEmitsAggregateInitializer
    [InlineData(
        """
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
        """,
        """
        Pair p = new Pair(3, 5);
        output[0] = p.First + p.Second;
        """,
        "int* output",
        "Pair{ 8, 15 }")]
    // ConstevalTemplateArgumentEvaluatesAtCompileTime
    [InlineData(
        """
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
        """,
        "output[0] = CudaCalls.Op(ConstHelpers.Lanes(), x);",
        "int* output, int x",
        "my_kernel_op<8>(")]
    // ConstevalConstructorRunsFieldInitializersAndChainedThis
    [InlineData(
        """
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
        """,
        """
        S a = new S(3);
        S b = new S(3, 4);
        output[0] = a.X + a.Y + b.X + b.Y;
        """,
        "int* output",
        "S{ 5, 3 }", "S{ 5, 7 }")]
    // ConstevalMethodCallingConstevalConstructorPassesArguments
    [InlineData(
        """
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
        """,
        """
        Pair p = ConstFactory.Make(4);
        output[0] = p.First + p.Second;
        """,
        "int* output",
        "Pair{ 4, 2 }")]
    // ConstevalDoubleToUInt64AboveInt64MaxPreservesValue
    [InlineData(
        """
        internal static class ConstCast
        {
            [CudaConsteval]
            public static ulong Convert(double value) => unchecked((ulong)value);
        }
        """,
        "output[0] = ConstCast.Convert(1.0e19);",
        "ulong* output",
        "10000000000000000000ull")]
    // ConstevalConstructorDefaultsNestedStruct
    [InlineData(
        """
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
        """,
        """
        Outer o = new Outer(9);
        output[0] = o.Tag;
        """,
        "int* output",
        "Outer{ Inner{ 0 }, 9 }")]
    public void Translates(
        string types, string body, string parameters, params string[] expected) =>
        AssertContains(Translate(Kernel(types, body, parameters), NoLines), expected);

    [Theory]
    // ConstevalNonConstantArgumentIsRefusedWithCs2Cuda072
    [InlineData(
        """
        internal static class ConstHelpers
        {
            [CudaConsteval]
            public static int Square(int x) => x * x;
        }
        """,
        "output[0] = ConstHelpers.Square(n);",
        "int* output, int n",
        "CS2CUDA072")]
    // ConstevalUnsupportedBodyIsRefusedWithCs2Cuda005
    [InlineData(
        """
        internal static class ConstHelpers
        {
            public static int RuntimeOnly(int x) => x + 1;

            [CudaConsteval]
            public static int Bad(int x) => RuntimeOnly(x);
        }
        """,
        "output[0] = ConstHelpers.Bad(5);",
        "int* output",
        "CS2CUDA005")]
    // ConstevalCheckedOverflowIsRefusedWithCs2Cuda005
    [InlineData(
        """
        internal static class ConstChecked
        {
            [CudaConsteval]
            public static int AddOne(int value) => checked(value + 1);
        }
        """,
        "output[0] = ConstChecked.AddOne(int.MaxValue);",
        "int* output",
        "CS2CUDA005")]
    public void Refuses(
        string types, string body, string parameters, string id) =>
        AssertRefused(CudaTestCompiler.Transpile(Kernel(types, body, parameters)), id);

    [Fact]
    public void ExpressionBodyConstevalMethodEmitsLiteralDirectly()
    {
        var cuda = Translate(Kernel(
            """
            internal static class ConstHelpers
            {
                [CudaConsteval]
                public static int Square(int x) => x * x;
            }
            """,
            "output[0] = ConstHelpers.Square(6);",
            "int* output"), NoLines);
        Assert.Contains("36", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Square", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void BlockBodyConstevalWithLoopBranchesAndNestedCallEmitsLiteral()
    {
        // i=1:0, i=2:4, i=3:1, i=4:8 => 13
        var cuda = Translate(Kernel(
            """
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
            """,
            "output[0] = ConstHelpers.SumEven(4);",
            "int* output"), NoLines);
        Assert.Contains("= 13)", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("SumEven", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("Double", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstevalCheckedUInt32IncrementOverflowIsRefusedAndDecrementAboveInt32MaxSucceeds()
    {
        var overflowSource = Kernel(
            """
            internal static class ConstUInt
            {
                [CudaConsteval]
                public static uint IncMax(uint u) => checked(++u);
            }
            """,
            "output[0] = ConstUInt.IncMax(uint.MaxValue);",
            "uint* output");
        AssertRefused(CudaTestCompiler.Transpile(overflowSource), "CS2CUDA005");

        var okSource = Kernel(
            """
            internal static class ConstUInt
            {
                [CudaConsteval]
                public static uint DecHigh(uint u) => checked(--u);
            }
            """,
            "output[0] = ConstUInt.DecHigh(3_000_000_000u);",
            "uint* output");
        var ok = Translate(okSource, NoLines);
        Assert.Contains("2999999999u", ok, StringComparison.Ordinal);
    }

    private static string BuildFloatTemplateSource(string callArgument) => Kernel(
        """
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
        """,
        $"output[0] = CudaCalls.Op({callArgument}, x);",
        "float* output, float x");

    [Fact]
    public void ConstevalTemplateArgumentFormatsFloatSuffixAndRejectsNegativeZero()
    {
        var ok = Translate(
            BuildFloatTemplateSource("1.5f"),
            NoLines);
        Assert.Contains("my_float_op<1.5f>(", ok, StringComparison.Ordinal);

        var bad = CudaTestCompiler.Transpile(
            BuildFloatTemplateSource("ConstFloat.NegZero()"));
        AssertRefused(bad, "CS2CUDA072");
    }
}
