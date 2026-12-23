using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// new Span<T>(pointer, length): C# takes the pointer as void*, which must not lose that it may only be read.
public sealed class CudaSpanPointerTests
{
    [Theory]
    [InlineData("var s = new Span<int>(input, 2);")]
    [InlineData("var s = new Span<int>(input + 1, 1);")]
    [InlineData("var s = new Span<int>((void*)input, 2);")]
    [InlineData("var s = new Span<byte>((byte*)input, 8);")]
    [InlineData("int* q = input; var s = new Span<int>(q, 2);")]
    [InlineData("var s = new Span<int>(result[0] == 0 ? input : input + 1, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { 0 => input, _ => input + 1 }, 1);")]
    [InlineData("var s = new Span<int>(result[0] switch { < 1 => input, _ => input + 1 }, 1);")]
    public void TranspileRefusesAWritableSpanOverAReadOnlyPointer(string declaration)
    {
        var result = CudaTestCompiler.Transpile(Source(declaration + " result[0] = s.Length;"));

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA031", StringComparison.Ordinal));
    }

    [CudaTheory]
    [InlineData("var s = new ReadOnlySpan<int>(input, 2); result[0] = s[0] * 10 + s[1];", 57)]
    [InlineData("var s = new ReadOnlySpan<int>((void*)(input + 1), 1); result[0] = s[0];", 7)]
    [InlineData("var s = new ReadOnlySpan<int>(result[0] == 0 ? input : input + 1, 1); result[0] = s[0];", 5)]
    [InlineData("var s = new ReadOnlySpan<int>(result[0] switch { 0 => input, _ => input + 1 }, 1); result[0] = s[0];", 5)]
    [InlineData("var s = new ReadOnlySpan<int>(result[0] switch { < 1 => input + 1, _ => input }, 1); result[0] = s[0];", 7)]
    [InlineData("byte* bytes = (byte*)result; var s = new Span<int>(bytes, 1); s[0] = input[0] + 1;", 6)]
    public void CudaReadsAndWritesThroughASpanOverAPointer(string body, int expected)
    {
        var result = CudaTestCompiler.Transpile(Source(body));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var input = runtime.Allocate<int>([5, 7]);
        var output = runtime.Allocate<int>([0]);
        try
        {
            runtime.Launch("k", 1, 1, 0, input, output);

            Assert.Equal(expected, runtime.Read<int>(output, 1)[0]);
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(input);
        }
    }

    private static string Source(string body) => Template.Replace("{{body}}", body, StringComparison.Ordinal);

    private const string Template = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class SpanModule
        {
            [CudaGlobal(Name = "k")]
            private static void K([CudaReadOnly] int* input, int* result)
            {
                {{body}}
            }
        }
        """;
}
