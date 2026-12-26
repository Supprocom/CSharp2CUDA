using System.Globalization;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaConstevalAndWarningEdgeTests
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

            [CudaName("uint3")]
            public struct uint3 { public uint x; public uint y; public uint z; }

            public static unsafe class CudaCalls
            {
                [CudaName("threadIdx")] public static uint3 threadIdx => default;
            }
        }
        """;

    private static string BuildConstevalSource(string className, string helperBody, string paramType, string outType, string argument) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        {{AttributeStub}}

        internal static class ConstConv
        {
            [CudaConsteval]
            public static {{outType}} Convert({{paramType}} value)
            {
                {{helperBody}}
            }
        }

        [TranspileToCUDA]
        public static unsafe class {{className}}
        {
            [CudaGlobal(Name = "k")]
            public static void K({{outType}}* output)
            {
                output[0] = ConstConv.Convert({{argument}});
            }
        }
        """;

    [Theory]
    [InlineData("double_neg_half", "double", "-0.5", "0ull")]
    [InlineData("double_neg_just_above_minus_one", "double", "-0.9999999999999999", "0ull")]
    [InlineData("double_neg_zero", "double", "-0.0", "0ull")]
    [InlineData("float_neg_half", "float", "-0.5f", "0ull")]
    [InlineData("double_largest_below_2_pow_64", "double", "18446744073709549568.0", "18446744073709549568ull")]
    public void ConstevalCheckedFloatingToULongTruncatesTowardZero(string name, string paramType, string argument, string expectedLiteral)
    {
        _ = name;
        var source = BuildConstevalSource("CheckedULongOk", "return checked((ulong)value);", paramType, "ulong", argument);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(expectedLiteral, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Convert(", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("double_neg_one", "double", "-1.0")]
    [InlineData("float_neg_one", "float", "-1.0f")]
    [InlineData("double_2_pow_64", "double", "18446744073709551616.0")]
    [InlineData("double_nan", "double", "double.NaN")]
    [InlineData("double_pos_inf", "double", "double.PositiveInfinity")]
    [InlineData("double_neg_inf", "double", "double.NegativeInfinity")]
    public void ConstevalCheckedFloatingToULongRefusesOverflowAndNonFinite(string name, string paramType, string argument)
    {
        _ = name;
        var source = BuildConstevalSource("CheckedULongBad", "return checked((ulong)value);", paramType, "ulong", argument);
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("double_neg_half_to_long", "-0.5", "0LL")]
    [InlineData("double_long_min_exact", "-9223372036854775808.0", "(-9223372036854775807LL - 1LL)")]
    [InlineData("double_largest_below_2_pow_63", "9223372036854774784.0", "9223372036854774784LL")]
    public void ConstevalCheckedDoubleToLongBoundaryValuesSucceed(string name, string argument, string expectedLiteral)
    {
        _ = name;
        var source = BuildConstevalSource("CheckedLongOk", "return checked((long)value);", "double", "long", argument);
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(expectedLiteral, result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Convert(", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("double_below_long_min", "-9223372036854777856.0")]
    [InlineData("double_2_pow_63", "9223372036854775808.0")]
    public void ConstevalCheckedDoubleToLongOutOfRangeIsRefused(string name, string argument)
    {
        _ = name;
        var source = BuildConstevalSource("CheckedLongBad", "return checked((long)value);", "double", "long", argument);
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void ConstevalCheckedDoubleToNarrowUnsignedFollowsTruncationSemantics()
    {
        var okUInt = CudaTestCompiler.Transpile(
            BuildConstevalSource("CheckedUIntOk", "return checked((uint)value);", "double", "uint", "-0.5"),
            new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(okUInt.Succeeded, string.Join(Environment.NewLine, okUInt.Diagnostics));
        Assert.Contains("0u", okUInt.Source, StringComparison.Ordinal);

        var badUInt = CudaTestCompiler.Transpile(
            BuildConstevalSource("CheckedUIntBad", "return checked((uint)value);", "double", "uint", "-1.0"));
        CudaTestCompiler.AssertRefused(badUInt, "CS2CUDA005");

        var okByte = CudaTestCompiler.Transpile(
            BuildConstevalSource("CheckedByteOk", "return checked((byte)value);", "double", "byte", "-0.5"),
            new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(okByte.Succeeded, string.Join(Environment.NewLine, okByte.Diagnostics));
        Assert.DoesNotContain("Convert(", okByte.Source, StringComparison.Ordinal);

        var badByte = CudaTestCompiler.Transpile(
            BuildConstevalSource("CheckedByteBad", "return checked((byte)value);", "double", "byte", "-1.0"));
        CudaTestCompiler.AssertRefused(badByte, "CS2CUDA005");
    }

    [Fact]
    public void MultiKernelModuleEmitsDeterministicWarningsCS2CUDA055Through060()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MultiWarningModule
            {
                [CudaGlobal]
                public static void K055(int* result)
                {
                    int* lanes = Cuda.SharedArray<int>(16);
                    lanes[16] = 3;
                    result[Cuda.ThreadIdx.X] = lanes[0];
                }

                [CudaGlobal]
                public static void K056(int* result)
                {
                    int* scratch = Cuda.SharedArray<int>(8);
                    {
                        Span<int> clean = stackalloc int[2];
                        clean.Clear();
                        if (Cuda.ThreadIdx.X == 0)
                            result[0] = clean[0];
                    }
                    result[Cuda.ThreadIdx.X] = scratch[0];
                }

                [CudaGlobal]
                public static void K057(int* result)
                {
                    int* p = null;
                    {
                        int localA = 5;
                        int localB = 6;
                        p = (result[Cuda.ThreadIdx.X] > 0) ? &localA : &localB;
                    }
                    result[Cuda.ThreadIdx.X] = *p;
                }

                [CudaGlobal]
                public static void K058(int* result)
                {
                    int mode = (int)Cuda.ThreadIdx.X;
                    switch (mode)
                    {
                        case 0:
                            result[0] = 1;
                            break;
                        default:
                            break;
                    }
                    result[0] = mode;
                }

                [CudaGlobal]
                public static void K059(byte* bytes, int* result)
                {
                    int* p = (int*)(bytes + 1);
                    result[Cuda.ThreadIdx.X] = p[0];
                }

                [CudaGlobal]
                public static void K060(int* result)
                {
                    int* buf = stackalloc int[2048];
                    buf[0] = 1;
                    result[Cuda.ThreadIdx.X] = buf[0];
                }
            }
            """;

        var first = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        var second = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });

        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.True(second.Succeeded, string.Join(Environment.NewLine, second.Diagnostics));
        Assert.Equal(first.Source, second.Source);

        var firstWarnings = ExtractWarningSignatures(first);
        var secondWarnings = ExtractWarningSignatures(second);
        Assert.Equal(firstWarnings, secondWarnings);

        string[] expectedIds = ["CS2CUDA055", "CS2CUDA056", "CS2CUDA057", "CS2CUDA058", "CS2CUDA059", "CS2CUDA060"];
        for (var i = 0; i < expectedIds.Length; i++)
        {
            var id = expectedIds[i];
            var count = 0;
            for (var j = 0; j < firstWarnings.Count; j++)
            {
                if (string.Equals(firstWarnings[j].Id, id, StringComparison.Ordinal))
                    count++;
            }
            Assert.True(count == 1, $"Expected exactly one {id} warning, found {count}: {string.Join(Environment.NewLine, first.Diagnostics)}");
        }
    }

    [Fact]
    public void RaceSuggestionCacheResetsAcrossMultipleKernels()
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{AttributeStub}}

            [TranspileToCUDA]
            public static unsafe class MixedSyntaxWarningModule
            {
                [CudaGlobal]
                public static void CudaApiKernel(int* result)
                {
                    result[0] = (int)Cuda.ThreadIdx.X;
                }

                [CudaGlobal]
                public static void FunctionsApiKernel(int* result)
                {
                    result[0] = (int)CudaCalls.threadIdx.x;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        var messages = new List<string>();
        var diagnostics = result.Diagnostics;
        for (var i = 0; i < diagnostics.Length; i++)
        {
            var diag = diagnostics[i];
            if (string.Equals(diag.Id, "CS2CUDA058", StringComparison.Ordinal))
                messages.Add(diag.GetMessage(CultureInfo.InvariantCulture));
        }
        Assert.True(messages.Count == 2, $"Expected 2 CS2CUDA058 warnings, got {messages.Count}: {string.Join(Environment.NewLine, result.Diagnostics)}");
        Assert.Contains("result[Cuda.ThreadIdx.X]", messages[0], StringComparison.Ordinal);
        Assert.Contains("result[CudaCalls.threadIdx.x]", messages[1], StringComparison.Ordinal);
    }

    private static List<(string Id, DiagnosticSeverity Severity, string Message)> ExtractWarningSignatures(CudaTranspilationResult result)
    {
        var list = new List<(string Id, DiagnosticSeverity Severity, string Message)>();
        var diagnostics = result.Diagnostics;
        for (var i = 0; i < diagnostics.Length; i++)
        {
            var d = diagnostics[i];
            if (d.Severity == DiagnosticSeverity.Warning)
                list.Add((d.Id, d.Severity, d.GetMessage(CultureInfo.InvariantCulture)));
        }
        return list;
    }
}
