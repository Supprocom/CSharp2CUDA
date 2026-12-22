using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// One module per form, so that one form cannot hide another: F is run as C# and on the GPU and the values are compared.
public sealed class CudaFormComparisonTests
{
    private static readonly int[] Inputs = [0, 1, 2, 3, 5];

    private const string Table = "[CudaConstant] static readonly int[] T = [10, 20, 30, 40];";

    [CudaTheory]
    [InlineData("int[] a = [1, 2, 3]; return a[p0 & 1];")]
    [InlineData("int[] a = new int[4]; a[1] = p0; return a[1];")]
    [InlineData("int[] a = new int[] { 1, 2, 3 }; return a[p0 & 1];")]
    [InlineData("int[] a = new[] { 1, 2, 3 }; return a[p0 & 1];")]
    [InlineData("int[] a = new int[4]; return a.Length + p0;")]
    [InlineData("int[] a = [1, 2, 3]; int s = 0; for (int i = 0; i < a.Length; i++) s += a[i]; return s + p0;")]
    [InlineData("double[] a = [1.5, 2.5]; return (int)a[p0 & 1];")]
    [InlineData("float[] a = [1.5f, 2.5f]; return (int)a[p0 & 1];")]
    [InlineData("byte[] a = [1, 2, 3]; return a[p0 & 1];")]
    [InlineData("long[] a = [1, 2, 3]; return (int)a[p0 & 1];")]
    [InlineData("bool[] a = [true, false]; return a[p0 & 1] ? 1 : 0;")]
    [InlineData("char[] a = [(char)65, (char)66]; return a[p0 & 1];")]
    [InlineData("int[] a = [1, 2, 3]; return a[^1] + p0;")]
    [InlineData("int s = 0; for (int k = 0; k < 3; k++) { int[] a = new int[2]; a[0] = k; s += a[0]; } return s + p0;")]
    [InlineData("int[] a = [1, 2]; int[] b = [3, 4]; return a[p0 & 1] + b[p0 & 1];")]
    [InlineData("int[] a = new int[3]; return (a[0] = p0) + a[0];")]
    public void CudaArrayFormsMatchCSharp(string body) => AssertMatches(Source(body));

    [CudaTheory]
    [InlineData("Z[] a = new Z[2]; a[1].X = p0; return a[1].X;")]
    [InlineData("System.Span<Z> s = new Z[2]; s[1].X = p0; return s[1].X;")]
    public void CudaStructArrayFormsMatchCSharp(string body) => AssertMatches(Source(body, top: "public struct Z { public int X; }"));

    [CudaTheory]
    [InlineData("return T[p0 & 3];")]
    [InlineData("return T.Length + p0;")]
    [InlineData("int s = 0; foreach (int v in T) s += v; return s + p0;")]
    [InlineData("int s = 0; for (int i = 0; i < T.Length; i++) s += T[i]; return s + p0;")]
    [InlineData("ReadOnlySpan<int> s = T; return s[p0 & 3];")]
    [InlineData("return At(T, p0 & 3);")]
    [InlineData("return T[^1] + p0;")]
    [InlineData("ReadOnlySpan<int> s = T.AsSpan(1, 2); return s[p0 & 1];")]
    [InlineData("ReadOnlySpan<int> s = T[1..3]; return s[p0 & 1] + s.Length;")]
    public void CudaConstantArrayFormsMatchCSharp(string body) =>
        AssertMatches(Source(body, members: Table + " static int At(int[] a, int i) => a[i];"));

    [Theory]
    [InlineData("System.Span<int> s = T; s[0] = p0; return s[0];")]
    [InlineData("Write(T); return p0;")]
    public void TranspileRefusesWritesToAConstantArrayUsedAsAValue(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body, members: Table + " static void Write(int[] a) => a[0] = 1;"));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
    }

    [CudaTheory]
    [InlineData("int L(int x) { int* v = stackalloc int[4]; v[1] = x; return v[0] + v[1]; } return L(p0) + L(p0 + 1);")]
    [InlineData("int* w = stackalloc int[2]; w[0] = p0; int L(int x) { int* v = stackalloc int[2]; v[1] = x; return v[0] + v[1]; } return L(w[0]) + w[1];")]
    public void CudaStackAllocInLocalFunctionsMatchesCSharp(string body) => AssertMatches(Source(body));

    [CudaTheory]
    [InlineData("static int A(int x) { int L(int v) => v + 1; return L(x); } static int B(int x) { int L(int v) => v * 3; return L(x); }")]
    [InlineData("static int A(int x) { int L(int v) => v + x; int M(int w) => w * x; return L(x) + M(x); } static int B(int x) { int L(int v) { int M(int w) => w + 2; return M(v); } int Q(int w) => w - 7; return L(x) + Q(x); }")]
    [InlineData("static int A(int x) { int L(int v) => v + 1; return L(x); } static int B(int x) => A_L(x) + Other(x); static int A_L(int x) => x; static int Other(int x) { int L(int v) => v * 5; return L(x); }")]
    public void CudaLocalFunctionsWithTheSameNameMatchCSharp(string members) =>
        AssertMatches(Source("return A(p0) * 1000 + B(p0);", members: members));

    [Fact]
    public void TranspileKeepsTheNameOfALocalFunctionThatCollidesWithNothing()
    {
        var result = CudaTestCompiler.Transpile(Source("int L(int v) => v + 1; return L(p0);"));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.DoesNotContain("F_L", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("F_cs2cuda", result.Source, StringComparison.Ordinal);
    }

    private static string Source(string body, string members = "", string top = "") => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        {{top}}

        [TranspileToCUDA]
        public static unsafe class FormModule
        {
            {{members}}

            public static int F(int p0) { {{body}} }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* output, int n)
            {
                int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (i < n) output[i] = F(input[i]);
            }
        }
        """;

    private static void AssertMatches(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var image = new MemoryStream();
        var emit = compilation.Emit(image);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics));
        var method = System.Reflection.Assembly.Load(image.ToArray()).RequireType("FormModule").RequireMethod("F");
        var expected = Inputs.Select(value => Assert.IsType<int>(method.Invoke(null, [value]))).ToArray();
        var result = CudaTestCompiler.Transpile(compilation);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var input = runtime.Allocate<int>(Inputs);
        var output = runtime.Allocate<int>(new int[Inputs.Length]);
        try
        {
            runtime.Launch("k", 1, (uint)Inputs.Length, 0, input, output, (ulong)Inputs.Length);
            Assert.Equal(expected, runtime.Read<int>(output, Inputs.Length));
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(input);
        }
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));
}
