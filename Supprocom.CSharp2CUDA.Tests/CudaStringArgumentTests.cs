using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaStringArgumentTests
{
    private const string Stubs = """
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            public static unsafe class CudaCalls
            {
                [CudaName("printf")] public static int printf(string format, params object[] args) => 0;
                [CudaName("assert")] public static void assert(bool e) { }
                [CudaName("free")] public static void free(void* p) { }
            }
        }
        """;

    private static CudaTranspilationResult Transpile(string body, string extraMembers = "") =>
        CudaTestCompiler.Transpile(Stubs + "\n" + $$"""
            [TranspileToCUDA]
            public static unsafe class M
            {
                {{extraMembers}}
                [CudaGlobal(Name = "k")]
                public static void K(int* a)
                {
                    {{body}}
                }
            }
            """);

    [Fact]
    public void Row1PrintfFormatAndInclude()
    {
        var result = Transpile("CudaCalls.printf(\"v=%d\\n\", a[0]);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <stdio.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("printf(\"v=%d\\n\", ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2EscapesQuoteAndBackslash()
    {
        var result = Transpile("CudaCalls.printf(\"a\\\"b\\\\\");");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("printf(\"a\\\"b\\\\\")", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3PromotesFloatToDouble()
    {
        var result = Transpile("CudaCalls.printf(\"%f\", 1.5f);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("((double)(1.5f))", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row4EscapesUtf8BytesInOctal()
    {
        var result = Transpile("CudaCalls.printf(\"é\");");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("\"\\303\\251\"", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5EscapesControlCharWithThreeOctalDigits()
    {
        var result = Transpile("CudaCalls.printf(\"\\u00011\");");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("\"\\0011\"", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6NonConstantStringIsRefused()
    {
        var result = Transpile("CudaCalls.printf(S);", "private static string S = \"x\";");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA071");
    }

    [Fact]
    public void Row7ConstStringFieldIsAccepted()
    {
        var result = Transpile("CudaCalls.printf(F);", "private const string F = \"x\";");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("printf(\"x\")", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row8AssertIncludesAssertHeader()
    {
        var result = Transpile("CudaCalls.assert(a[0] > 0);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#include <assert.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("assert(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row9NoPrintfNoAssertOmitsHeaders()
    {
        var result = Transpile("a[0] = 1;");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("#include <stdio.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <assert.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row10TwoParamsArgsExpandInOrder()
    {
        var result = Transpile("CudaCalls.printf(\"%d %d\", a[0], a[1]);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var start = result.Source.IndexOf("printf(\"%d %d\", ", StringComparison.Ordinal);
        Assert.True(start >= 0, result.Source);
        var line = result.Source[start..result.Source.IndexOf(';', start)];
        Assert.Equal(2, line.Count(static ch => ch == ','));
    }

    [Fact]
    public void Row11FreeOnlyHasNoNewInclude()
    {
        var result = Transpile("CudaCalls.free(a);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain("#include <stdio.h>", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <assert.h>", result.Source, StringComparison.Ordinal);
        Assert.Contains("free(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NonLiteralParamsArrayRefused()
    {
        var result = Transpile("object[] extra = [a[0], a[1]]; CudaCalls.printf(\"%d %d\", extra);");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void DelControlCharEscapedAsOctal177()
    {
        var result = Transpile("CudaCalls.printf(\"\\u007f\");");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("\"\\177\"", result.Source, StringComparison.Ordinal);
    }
}
