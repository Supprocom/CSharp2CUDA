using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// One module per form, so that one form cannot hide another. Translations/CudaFormComparisonTests.txt holds the C# of
// every translated case and the CUDA it must produce.
public sealed class CudaFormComparisonTests
{
    private const string Pairs = nameof(CudaFormComparisonTests);

    private const string Table = "[CudaConstant] static readonly int[] T = [10, 20, 30, 40];";

    public static TheoryData<string, string> ArrayCases() => new()
    {
        { "array_collection_expression", "int[] a = [1, 2, 3]; return a[p0 & 1];" },
        { "array_of_a_length_written_and_read", "int[] a = new int[4]; a[1] = p0; return a[1];" },
        { "array_initializer", "int[] a = new int[] { 1, 2, 3 }; return a[p0 & 1];" },
        { "implicitly_typed_array", "int[] a = new[] { 1, 2, 3 }; return a[p0 & 1];" },
        { "array_length", "int[] a = new int[4]; return a.Length + p0;" },
        { "loop_over_an_array", "int[] a = [1, 2, 3]; int s = 0; for (int i = 0; i < a.Length; i++) s += a[i]; return s + p0;" },
        { "double_array", "double[] a = [1.5, 2.5]; return (int)a[p0 & 1];" },
        { "float_array", "float[] a = [1.5f, 2.5f]; return (int)a[p0 & 1];" },
        { "byte_array", "byte[] a = [1, 2, 3]; return a[p0 & 1];" },
        { "long_array", "long[] a = [1, 2, 3]; return (int)a[p0 & 1];" },
        { "bool_array", "bool[] a = [true, false]; return a[p0 & 1] ? 1 : 0;" },
        { "char_array", "char[] a = [(char)65, (char)66]; return a[p0 & 1];" },
        { "array_index_from_end", "int[] a = [1, 2, 3]; return a[^1] + p0;" },
        { "array_created_in_a_loop", "int s = 0; for (int k = 0; k < 3; k++) { int[] a = new int[2]; a[0] = k; s += a[0]; } return s + p0;" },
        { "two_arrays", "int[] a = [1, 2]; int[] b = [3, 4]; return a[p0 & 1] + b[p0 & 1];" },
        { "array_element_assigned_in_an_expression", "int[] a = new int[3]; return (a[0] = p0) + a[0];" },
    };

    [Theory]
    [MemberData(nameof(ArrayCases))]
    public void TranslatesAnArrayFormToTheExpectedCuda(string name, string body) =>
        AssertPair(name, body);

    public static TheoryData<string, string> StructArrayCases() => new()
    {
        { "struct_array", "Z[] a = new Z[2]; a[1].X = p0; return a[1].X;" },
        { "span_of_a_new_struct_array", "System.Span<Z> s = new Z[2]; s[1].X = p0; return s[1].X;" },
    };

    [Theory]
    [MemberData(nameof(StructArrayCases))]
    public void TranslatesAStructArrayFormToTheExpectedCuda(string name, string body) =>
        AssertPair(name, body, top: "public struct Z { public int X; }");

    public static TheoryData<string, string> ConstantArrayCases() => new()
    {
        { "constant_array_element", "return T[p0 & 3];" },
        { "constant_array_length", "return T.Length + p0;" },
        { "foreach_over_a_constant_array", "int s = 0; foreach (int v in T) s += v; return s + p0;" },
        { "loop_over_a_constant_array", "int s = 0; for (int i = 0; i < T.Length; i++) s += T[i]; return s + p0;" },
        { "read_only_span_of_a_constant_array", "ReadOnlySpan<int> s = T; return s[p0 & 3];" },
        { "constant_array_as_an_argument", "return At(T, p0 & 3);" },
        { "constant_array_index_from_end", "return T[^1] + p0;" },
        { "as_span_of_a_constant_array", "ReadOnlySpan<int> s = T.AsSpan(1, 2); return s[p0 & 1];" },
        { "range_of_a_constant_array", "ReadOnlySpan<int> s = T[1..3]; return s[p0 & 1] + s.Length;" },
    };

    [Theory]
    [MemberData(nameof(ConstantArrayCases))]
    public void TranslatesAConstantArrayFormToTheExpectedCuda(string name, string body) =>
        AssertPair(name, body, members: Table + " static int At(int[] a, int i) => a[i];");

    [Theory]
    [InlineData("System.Span<int> s = T; s[0] = p0; return s[0];")]
    [InlineData("Write(T); return p0;")]
    public void TranspileRefusesWritesToAConstantArrayUsedAsAValue(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body, members: Table + " static void Write(int[] a) => a[0] = 1;"));

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
    }

    public static TheoryData<string, string> StackAllocCases() => new()
    {
        { "stackalloc_in_a_local_function_called_twice", "int L(int x) { int* v = stackalloc int[4]; v[1] = x; return v[0] + v[1]; } return L(p0) + L(p0 + 1);" },
        { "stackalloc_beside_a_local_function_with_stackalloc", "int* w = stackalloc int[2]; w[0] = p0; int L(int x) { int* v = stackalloc int[2]; v[1] = x; return v[0] + v[1]; } return L(w[0]) + w[1];" },
    };

    [Theory]
    [MemberData(nameof(StackAllocCases))]
    public void TranslatesStackAllocInALocalFunctionToTheExpectedCuda(string name, string body) =>
        AssertPair(name, body);

    public static TheoryData<string, string> SameNameCases() => new()
    {
        { "local_functions_of_one_name_in_two_methods", "static int A(int x) { int L(int v) => v + 1; return L(x); } static int B(int x) { int L(int v) => v * 3; return L(x); }" },
        { "local_functions_of_one_name_that_capture_and_nest", "static int A(int x) { int L(int v) => v + x; int M(int w) => w * x; return L(x) + M(x); } static int B(int x) { int L(int v) { int M(int w) => w + 2; return M(v); } int Q(int w) => w - 7; return L(x) + Q(x); }" },
        { "local_function_name_that_collides_with_a_method", "static int A(int x) { int L(int v) => v + 1; return L(x); } static int B(int x) => A_L(x) + Other(x); static int A_L(int x) => x; static int Other(int x) { int L(int v) => v * 5; return L(x); }" },
    };

    [Theory]
    [MemberData(nameof(SameNameCases))]
    public void TranslatesLocalFunctionsWithTheSameNameToTheExpectedCuda(string name, string members) =>
        AssertPair(name, "return A(p0) * 1000 + B(p0);", members: members);

    [Fact]
    public void TranspileKeepsTheNameOfALocalFunctionThatCollidesWithNothing()
    {
        var result = CudaTestCompiler.Transpile(Source("int L(int v) => v + 1; return L(p0);"));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.DoesNotContain("F_L", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("F_cs2cuda", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, Frame);
        CudaTranslationPairs.AssertEveryPairIsUsed(
            Pairs,
            ArrayCases()
                .Concat(StructArrayCases())
                .Concat(ConstantArrayCases())
                .Concat(StackAllocCases())
                .Concat(SameNameCases())
                .Select(static row => (string)row[0]));
    }

    // The C# of a case is what it puts into the frame: the declarations, the members and the body of F.
    private static void AssertPair(string name, string body, string members = "", string top = "") =>
        CudaTranslationPairs.AssertPair(
            Pairs,
            name,
            string.Join('\n', new[] { top, members, body }.Where(static part => part.Length > 0)),
            CudaTestCompiler.Transpile(Source(body, members, top)));

    private static string Source(string body, string members = "", string top = "") =>
        Frame
            .Replace("{{top}}", top, StringComparison.Ordinal)
            .Replace("{{members}}", members, StringComparison.Ordinal)
            .Replace("{{body}}", body, StringComparison.Ordinal);

    private const string Frame = """
        using System;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        {{top}}

        [TranspileToCUDA]
        public static unsafe class FormModule
        {
            {{members}}

            public static int F(int p0) { {{body}} }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* output, int n)
            {
                int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
                if (i < n) output[i] = F(input[i]);
            }
        }
        """;

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));
}
