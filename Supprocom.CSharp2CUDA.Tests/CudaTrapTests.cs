using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where a supported operation throws in C#, the CUDA holds a check that traps.
// Translations/CudaTrapTests.txt holds the C# of every kernel and the CUDA it must produce.
public sealed class CudaTrapTests
{
    private const string Pairs = nameof(CudaTrapTests);

    private const string Cells =
        "values[0] = 10; values[1] = 11; values[2] = 12; values[3] = 13; ";

    private const string SpanCells = "Span<int> values = stackalloc int[4]; " + Cells;

    private const string ArrayCells = "int[] values = new int[4]; " + Cells;

    private const string ReadOnly =
        "Span<int> cells = stackalloc int[4]; cells[0] = 10; cells[1] = 11; cells[2] = 12; cells[3] = 13; " +
        "ReadOnlySpan<int> values = cells; ";

    private const string Read = "result[0] = values[left[0]];";
    private const string Write = "values[left[0]] = 5; result[0] = values[0] + values[3];";
    private const string Compound = "values[left[0]] += 5; result[0] = values[0] + values[3];";
    private const string FromEnd = "result[0] = values[^left[0]];";

    private const string Divide = "result[0] = left[0] / right[0];";

    // Name of the kernel, the C# type behind its three pointers, and its body.
    private static readonly Dictionary<string, (string Type, string Body)> Kernels = new(StringComparer.Ordinal)
    {
        ["span_read"] = ("int", SpanCells + Read),
        ["span_write"] = ("int", SpanCells + Write),
        ["span_compound"] = ("int", SpanCells + Compound),
        ["span_from_end"] = ("int", SpanCells + FromEnd),
        ["readonly_span_read"] = ("int", ReadOnly + Read),
        ["readonly_span_from_end"] = ("int", ReadOnly + FromEnd),
        ["array_read"] = ("int", ArrayCells + Read),
        ["array_write"] = ("int", ArrayCells + Write),
        ["array_compound"] = ("int", ArrayCells + Compound),
        ["array_from_end"] = ("int", ArrayCells + FromEnd),
        ["index_evaluated_once"] = ("int", SpanCells + "int i = left[0]; values[i++] += 5; result[0] = values[left[0]] * 100 + i;"),
        ["index_before_value"] = ("int", SpanCells + "int i = left[0]; values[i++] = i * 10; result[0] = values[left[0]] * 100 + i;"),
        ["int_divide"] = ("int", Divide),
        ["uint_divide"] = ("uint", Divide),
        ["long_divide"] = ("long", Divide),
        ["ulong_divide"] = ("ulong", Divide),
        ["byte_divide"] = ("int", "byte a = (byte)left[0]; byte b = (byte)right[0]; result[0] = a / b;"),
        ["short_divide"] = ("int", "short a = (short)left[0]; short b = (short)right[0]; result[0] = a / b;"),
        ["int_divide_assign"] = ("int", "int a = left[0]; a /= right[0]; result[0] = a;"),
        ["uint_divide_assign"] = ("uint", "uint a = left[0]; a /= right[0]; result[0] = a;"),
        ["long_divide_assign"] = ("long", "long a = left[0]; a /= right[0]; result[0] = a;"),
        ["ulong_divide_assign"] = ("ulong", "ulong a = left[0]; a /= right[0]; result[0] = a;"),
        ["short_divide_assign"] = ("int", "short a = (short)left[0]; short b = (short)right[0]; a /= b; result[0] = a;"),
        ["divisor_evaluated_once"] = ("int", "int n = right[0]; int q = left[0] / n++; result[0] = q * 1000 + n;"),
        ["slice_start"] = ("int", SpanCells + "Span<int> part = values.Slice(left[0]); result[0] = part.Length;"),
        ["slice_start_count"] = ("int", SpanCells + "Span<int> part = values.Slice(left[0], right[0]); result[0] = part.Length;"),
        ["readonly_slice"] = ("int", ReadOnly + "ReadOnlySpan<int> part = values.Slice(left[0], right[0]); result[0] = part.Length;"),
        ["as_span_start"] = ("int", ArrayCells + "Span<int> part = values.AsSpan(left[0]); result[0] = part.Length;"),
        ["as_span_start_count"] = ("int", ArrayCells + "Span<int> part = values.AsSpan(left[0], right[0]); result[0] = part.Length;"),
        ["span_range"] = ("int", SpanCells + "Span<int> part = values[left[0]..right[0]]; result[0] = part.Length;"),
        ["array_range"] = ("int", ArrayCells + "int[] part = values[left[0]..right[0]]; result[0] = part.Length;"),
        ["copy_to"] = ("int", SpanCells + "Span<int> source = values.Slice(0, left[0]); Span<int> target = values.Slice(0, right[0]); source.CopyTo(target); result[0] = target.Length;"),
        ["null_array_read"] = ("int", "int[] cells = new int[4]; cells[1] = 7; int[] values = null; if (left[0] != 0) values = cells; result[0] = values[1];"),
        ["null_array_length"] = ("int", "int[] cells = new int[4]; int[] values = null; if (left[0] != 0) values = cells; result[0] = values.Length;"),
        ["span_from_pointer"] = ("int", "int* cells = stackalloc int[4]; Span<int> values = new Span<int>(cells, left[0]); result[0] = values.Length;"),
        ["readonly_span_from_pointer"] = ("int", "int* cells = stackalloc int[4]; ReadOnlySpan<int> values = new ReadOnlySpan<int>(cells, left[0]); result[0] = values.Length;"),
        ["sbyte_abs"] = ("int", "result[0] = Math.Abs((sbyte)left[0]);"),
        ["short_abs"] = ("int", "result[0] = Math.Abs((short)left[0]);"),
        ["int_abs"] = ("int", "result[0] = Math.Abs(left[0]);"),
        ["long_abs"] = ("long", "result[0] = Math.Abs(left[0]);"),
        ["int_clamp"] = ("int", "result[0] = Math.Clamp(2, left[0], right[0]);"),
        ["uint_clamp"] = ("uint", "result[0] = Math.Clamp(2u, left[0], right[0]);"),
        ["long_clamp"] = ("long", "result[0] = Math.Clamp(2L, left[0], right[0]);"),
        ["double_clamp"] = ("int", "result[0] = (int)Math.Clamp(2.0, (double)left[0], (double)right[0]);"),
        ["float_clamp"] = ("int", "result[0] = (int)Math.Clamp(2.0f, (float)left[0], (float)right[0]);"),
        ["double_sign"] = ("int", "double value = left[0] == 0 ? double.NaN : left[0]; result[0] = Math.Sign(value);"),
        ["float_sign"] = ("int", "float value = left[0] == 0 ? float.NaN : left[0]; result[0] = Math.Sign(value);"),
        ["mathf_sign"] = ("int", "float value = left[0] == 0 ? float.NaN : left[0]; result[0] = MathF.Sign(value);"),
        ["switch_expression"] = ("int", "result[0] = left[0] switch { 1 => 10, 2 => 20 };"),
    };

    public static TheoryData<string> KernelNames() => new(Kernels.Keys);

    [Theory]
    [MemberData(nameof(KernelNames))]
    public void TranslatesAThrowingOperationToTheExpectedCheckedCuda(string name)
    {
        var (type, body) = Kernels[name];

        CudaTranslationPairs.AssertPair(
            Pairs, name, Kernel(type, body), CudaTestCompiler.Transpile(Module(string.Empty, type, body)));
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, ModuleTemplate);
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Kernels.Keys);
    }

    // Forms that could throw and that have no translation, so no kernel can give a value for them.
    [Theory]
    [InlineData("", "int quotient = Math.DivRem(left[0], right[0], out int rest); result[0] = quotient + rest;")]
    [InlineData("[System.Runtime.CompilerServices.InlineArray(4)] public struct Four { private int first; }",
        "Four cells = default; result[0] = cells[left[0]];")]
    [InlineData("", "result[0] = checked(left[0] + right[0]);")]
    [InlineData("", "result[0] = checked((short)left[0]);")]
    [InlineData("", "int[] values = new int[left[0]]; result[0] = values.Length;")]
    [InlineData("", "Span<int> values = stackalloc int[left[0]]; result[0] = values.Length;")]
    public void TranspileRefusesAThrowingFormWithoutATranslation(string declaration, string body)
    {
        var result = CudaTestCompiler.Transpile(Module(declaration, "int", body));

        CudaTestCompiler.AssertRefused(result);
    }

    private static string Module(string declaration, string type, string body) =>
        ModuleTemplate
            .Replace("{{declaration}}", declaration, StringComparison.Ordinal)
            .Replace("{{kernel}}", Kernel(type, body), StringComparison.Ordinal);

    private static string Kernel(string type, string body) =>
        $$"""
        [CudaGlobal(Name = "k")]
        public static void K({{type}}* left, {{type}}* right, {{type}}* result)
        {
            {{body}}
        }
        """;

    private const string ModuleTemplate = """
        using System;
        using Supprocom.CSharp2CUDA;

        {{declaration}}

        [TranspileToCUDA]
        public static unsafe class TrapModule
        {
        {{kernel}}
        }
        """;
}
