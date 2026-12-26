using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaUnrollTests
{
    private static readonly CudaTranspilationOptions NoLineDirectives = new()
    {
        EmitLineDirectives = false,
        NewLine = "\n"
    };

    private static CudaTranspilationResult TranspileBody(string body, CudaTranspilationOptions? options = null) =>
        CudaTestCompiler.Transpile(
            $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* a, int n)
                {
                    {{body}}
                }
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
    public void Row1DefaultUnrollOnForSitsBetweenInitializerAndWhileTrue()
    {
        var result = TranspileBody("""
            Cuda.Unroll();
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var lines = NonEmptyTrimmedLines(result.Source);
        var pragmaIndex = Array.IndexOf(lines, "#pragma unroll");
        Assert.True(pragmaIndex > 0, result.Source);
        Assert.Equal("while (true)", lines[pragmaIndex + 1]);
        var codeLines = lines.Where(static line => !line.StartsWith("#line ", StringComparison.Ordinal)).ToArray();
        var codePragmaIndex = Array.IndexOf(codeLines, "#pragma unroll");
        Assert.Equal("int i = 0;", codeLines[codePragmaIndex - 1]);
        Assert.Equal("while (true)", codeLines[codePragmaIndex + 1]);
        Assert.DoesNotContain("Unroll(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2CountedUnrollOnForEmitsDecimalFactorAndNoCall()
    {
        var result = TranspileBody("""
            Cuda.Unroll(4);
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#pragma unroll 4\n", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("Unroll(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3UnrollOneOnWhileEmitsDirectlyAboveWhileTrue()
    {
        var result = TranspileBody("""
            Cuda.Unroll(1);
            while (n > 0) { n--; }
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var lines = NonEmptyTrimmedLines(result.Source);
        var pragmaIndex = Array.IndexOf(lines, "#pragma unroll 1");
        Assert.True(pragmaIndex >= 0, result.Source);
        Assert.Equal("while (true)", lines[pragmaIndex + 1]);
    }

    [Fact]
    public void Row4UnrollZeroOnDoWhileEmitsDirectlyAboveLoweredLoopHeader()
    {
        var result = TranspileBody("""
            Cuda.Unroll(0);
            do n--; while (n > 0);
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var lines = NonEmptyTrimmedLines(result.Source);
        var pragmaIndex = Array.IndexOf(lines, "#pragma unroll 0");
        Assert.True(pragmaIndex >= 0, result.Source);
        // CudaCppBodyEmitter lowers do-while to while (true) with a trailing break check.
        Assert.Equal("while (true)", lines[pragmaIndex + 1]);
    }

    [Fact]
    public void Row5UnrollWithConstantExpressionEvaluatesToDecimal()
    {
        var result = TranspileBody("""
            const int C = 3;
            Cuda.Unroll(C + 1);
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("#pragma unroll 4", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("C + 1", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6UnrollWithNonConstantParameterReportsCS2CUDA066()
    {
        var result = TranspileBody("""
            Cuda.Unroll(n);
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA066");
    }

    [Fact]
    public void Row7UnrollWithNegativeConstantReportsCS2CUDA066()
    {
        var result = TranspileBody("""
            Cuda.Unroll(-1);
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA066");
    }

    [Fact]
    public void Row8UnrollBeforeNonLoopReportsCS2CUDA066()
    {
        var result = TranspileBody("""
            Cuda.Unroll();
            a[0] = 1;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA066");
    }

    [Fact]
    public void Row9UnrollBeforeNestedLoopsAppliesOnlyToOuterLoop()
    {
        var result = TranspileBody("""
            Cuda.Unroll(2);
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    a[i * 4 + j] = 0;
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(1, Count(result.Source, "#pragma unroll 2"));
        var lines = NonEmptyTrimmedLines(result.Source);
        var pragmaIndex = Array.IndexOf(lines, "#pragma unroll 2");
        Assert.Equal("int i = 0;", lines[pragmaIndex - 1]);
        Assert.Equal("while (true)", lines[pragmaIndex + 1]);
    }

    [Fact]
    public void Row10UnrollInsideOuterLoopAppliesOnlyToInnerLoop()
    {
        var result = TranspileBody("""
            for (int i = 0; i < 4; i++)
            {
                Cuda.Unroll(2);
                for (int j = 0; j < 4; j++)
                    a[i * 4 + j] = 0;
            }
            """, NoLineDirectives);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(1, Count(result.Source, "#pragma unroll 2"));
        var lines = NonEmptyTrimmedLines(result.Source);
        var pragmaIndex = Array.IndexOf(lines, "#pragma unroll 2");
        Assert.Equal("int j = 0;", lines[pragmaIndex - 1]);
        Assert.Equal("while (true)", lines[pragmaIndex + 1]);
    }

    [Fact]
    public void Row11ConsecutiveUnrollCallsBeforeOneLoopReportsCS2CUDA066()
    {
        var result = TranspileBody("""
            Cuda.Unroll();
            Cuda.Unroll(2);
            for (int i = 0; i < 8; i++)
                a[i] = i;
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA066");
    }
}
