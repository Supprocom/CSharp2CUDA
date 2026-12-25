using System.Globalization;
using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where a supported operation throws in C#, the kernel stops. Each case runs the same kernel as
// managed code first, and each kernel also has a valid input for which the device gives the value
// that managed code gives.
public sealed class CudaTrapTests
{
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
        ["null_array_read"] = ("int", "int[] values = null; if (left[0] != 0) { values = new int[4]; values[1] = 7; } result[0] = values[1];"),
        ["null_array_length"] = ("int", "int[] values = null; if (left[0] != 0) values = new int[4]; result[0] = values.Length;"),
        ["new_array_length"] = ("int", "int[] values = new int[left[0]]; result[0] = values.Length;"),
        ["stackalloc_length"] = ("int", "Span<int> values = stackalloc int[left[0]]; result[0] = values.Length;"),
        ["span_from_pointer"] = ("int", "int* cells = stackalloc int[4]; Span<int> values = new Span<int>(cells, left[0]); result[0] = values.Length;"),
        ["sbyte_abs"] = ("int", "result[0] = Math.Abs((sbyte)left[0]);"),
        ["short_abs"] = ("int", "result[0] = Math.Abs((short)left[0]);"),
        ["int_abs"] = ("int", "result[0] = Math.Abs(left[0]);"),
        ["long_abs"] = ("long", "result[0] = Math.Abs(left[0]);"),
        ["int_clamp"] = ("int", "result[0] = Math.Clamp(2, left[0], right[0]);"),
        ["uint_clamp"] = ("uint", "result[0] = Math.Clamp(2u, left[0], right[0]);"),
        ["long_clamp"] = ("long", "result[0] = Math.Clamp(2L, left[0], right[0]);"),
        ["double_clamp"] = ("int", "result[0] = (int)Math.Clamp(2.0, (double)left[0], (double)right[0]);"),
        ["float_clamp"] = ("int", "result[0] = (int)Math.Clamp(2.0f, (float)left[0], (float)right[0]);"),
        ["mathf_clamp"] = ("int", "result[0] = (int)MathF.Clamp(2.0f, (float)left[0], (float)right[0]);"),
        ["double_sign"] = ("int", "double value = left[0] == 0 ? double.NaN : left[0]; result[0] = Math.Sign(value);"),
        ["float_sign"] = ("int", "float value = left[0] == 0 ? float.NaN : left[0]; result[0] = Math.Sign(value);"),
        ["mathf_sign"] = ("int", "float value = left[0] == 0 ? float.NaN : left[0]; result[0] = MathF.Sign(value);"),
        ["switch_expression"] = ("int", "result[0] = left[0] switch { 1 => 10, 2 => 20 };"),
    };

    [CudaTheory]
    [InlineData("span_read", -1)]
    [InlineData("span_read", 4)]
    [InlineData("span_read", int.MinValue)]
    [InlineData("span_write", -1)]
    [InlineData("span_write", 4)]
    [InlineData("span_write", int.MinValue)]
    [InlineData("span_compound", -1)]
    [InlineData("span_compound", 4)]
    [InlineData("span_compound", int.MinValue)]
    [InlineData("span_from_end", 0)]
    [InlineData("span_from_end", 5)]
    [InlineData("span_from_end", -1)]
    [InlineData("readonly_span_read", -1)]
    [InlineData("readonly_span_read", 4)]
    [InlineData("readonly_span_read", int.MinValue)]
    [InlineData("readonly_span_from_end", 5)]
    public Task CudaSpanIndexOutOfRangeTrapsTheLaunch(string kernel, int index) => TrappedAsync(kernel, index, 0);

    [CudaTheory]
    [InlineData("array_read", -1)]
    [InlineData("array_read", 4)]
    [InlineData("array_read", int.MinValue)]
    [InlineData("array_write", -1)]
    [InlineData("array_write", 4)]
    [InlineData("array_write", int.MinValue)]
    [InlineData("array_compound", -1)]
    [InlineData("array_compound", 4)]
    [InlineData("array_compound", int.MinValue)]
    [InlineData("array_from_end", 0)]
    [InlineData("array_from_end", 5)]
    [InlineData("array_from_end", -1)]
    public Task CudaArrayIndexOutOfRangeTrapsTheLaunch(string kernel, int index) => TrappedAsync(kernel, index, 0);

    [CudaTheory]
    [InlineData("int_divide", 5, 0)]
    [InlineData("int_divide", int.MinValue, -1)]
    [InlineData("uint_divide", 5, 0)]
    [InlineData("long_divide", 5, 0)]
    [InlineData("long_divide", long.MinValue, -1)]
    [InlineData("ulong_divide", 5, 0)]
    [InlineData("byte_divide", 5, 0)]
    [InlineData("short_divide", 5, 0)]
    [InlineData("int_divide_assign", 5, 0)]
    [InlineData("int_divide_assign", int.MinValue, -1)]
    [InlineData("uint_divide_assign", 5, 0)]
    [InlineData("long_divide_assign", 5, 0)]
    [InlineData("long_divide_assign", long.MinValue, -1)]
    [InlineData("ulong_divide_assign", 5, 0)]
    [InlineData("short_divide_assign", 5, 0)]
    [InlineData("divisor_evaluated_once", 5, 0)]
    public Task CudaIntegerDivisionByZeroTrapsTheLaunch(string kernel, long left, long right) =>
        TrappedAsync(kernel, left, right);

    [CudaTheory]
    [InlineData("slice_start", -1, 0)]
    [InlineData("slice_start", 5, 0)]
    [InlineData("slice_start_count", -1, 1)]
    [InlineData("slice_start_count", 3, 2)]
    [InlineData("slice_start_count", 1, -1)]
    [InlineData("slice_start_count", 1, int.MaxValue)]
    [InlineData("readonly_slice", 3, 2)]
    [InlineData("as_span_start", -1, 0)]
    [InlineData("as_span_start", 5, 0)]
    [InlineData("as_span_start_count", 3, 2)]
    [InlineData("span_range", 3, 1)]
    [InlineData("span_range", 0, 5)]
    [InlineData("span_range", -1, 2)]
    [InlineData("array_range", 3, 1)]
    [InlineData("array_range", 0, 5)]
    public Task CudaSliceOutOfRangeTrapsTheLaunch(string kernel, int start, int end) => TrappedAsync(kernel, start, end);

    [CudaTheory]
    [InlineData("copy_to", 3, 2)]
    public Task CudaCopyToAShortDestinationTrapsTheLaunch(string kernel, int source, int target) =>
        TrappedAsync(kernel, source, target);

    [CudaTheory]
    [InlineData("null_array_read")]
    [InlineData("null_array_length")]
    public Task CudaNullArrayAccessTrapsTheLaunch(string kernel) => TrappedAsync(kernel, 0, 0);

    [CudaTheory]
    [InlineData("new_array_length")]
    [InlineData("stackalloc_length")]
    [InlineData("span_from_pointer")]
    public Task CudaNegativeLengthTrapsTheLaunch(string kernel) => TrappedAsync(kernel, -1, 0);

    [CudaTheory]
    [InlineData("sbyte_abs", sbyte.MinValue, 0)]
    [InlineData("short_abs", short.MinValue, 0)]
    [InlineData("int_abs", int.MinValue, 0)]
    [InlineData("long_abs", long.MinValue, 0)]
    [InlineData("int_clamp", 3, 1)]
    [InlineData("uint_clamp", 3, 1)]
    [InlineData("long_clamp", 3, 1)]
    [InlineData("double_clamp", 3, 1)]
    [InlineData("float_clamp", 3, 1)]
    [InlineData("mathf_clamp", 3, 1)]
    [InlineData("double_sign", 0, 0)]
    [InlineData("float_sign", 0, 0)]
    [InlineData("mathf_sign", 0, 0)]
    public Task CudaMathThatThrowsTrapsTheLaunch(string kernel, long left, long right) => TrappedAsync(kernel, left, right);

    [CudaTheory]
    [InlineData("switch_expression")]
    public Task CudaNonexhaustiveSwitchTrapsTheLaunch(string kernel) => TrappedAsync(kernel, 3, 0);

    [CudaTheory]
    [InlineData("span_read", 3, 0)]
    [InlineData("span_write", 3, 0)]
    [InlineData("span_compound", 0, 0)]
    [InlineData("span_from_end", 4, 0)]
    [InlineData("readonly_span_read", 0, 0)]
    [InlineData("readonly_span_from_end", 1, 0)]
    [InlineData("array_read", 3, 0)]
    [InlineData("array_write", 3, 0)]
    [InlineData("array_compound", 0, 0)]
    [InlineData("array_from_end", 4, 0)]
    [InlineData("index_evaluated_once", 2, 0)]
    [InlineData("index_before_value", 1, 0)]
    public Task CudaIndexedKernelGivesTheManagedValue(string kernel, int index, int unused) =>
        SameValueAsync(kernel, index, unused);

    [CudaTheory]
    [InlineData("int_divide", -7, 2)]
    [InlineData("uint_divide", 7, 2)]
    [InlineData("long_divide", -7, 2)]
    [InlineData("ulong_divide", 7, 2)]
    [InlineData("byte_divide", 200, 3)]
    [InlineData("short_divide", short.MinValue, -1)]
    [InlineData("int_divide_assign", -7, 2)]
    [InlineData("uint_divide_assign", 7, 2)]
    [InlineData("long_divide_assign", -7, 2)]
    [InlineData("ulong_divide_assign", 7, 2)]
    [InlineData("short_divide_assign", short.MinValue, -1)]
    [InlineData("divisor_evaluated_once", 17, 5)]
    public Task CudaDividingKernelGivesTheManagedValue(string kernel, long left, long right) =>
        SameValueAsync(kernel, left, right);

    [CudaTheory]
    [InlineData("slice_start", 4, 0)]
    [InlineData("slice_start_count", 1, 3)]
    [InlineData("readonly_slice", 4, 0)]
    [InlineData("as_span_start", 1, 0)]
    [InlineData("as_span_start_count", 1, 2)]
    [InlineData("span_range", 1, 3)]
    [InlineData("array_range", 1, 3)]
    [InlineData("copy_to", 2, 3)]
    [InlineData("null_array_read", 1, 0)]
    [InlineData("null_array_length", 1, 0)]
    [InlineData("new_array_length", 3, 0)]
    [InlineData("stackalloc_length", 3, 0)]
    [InlineData("span_from_pointer", 3, 0)]
    public Task CudaViewKernelGivesTheManagedValue(string kernel, int left, int right) =>
        SameValueAsync(kernel, left, right);

    [CudaTheory]
    [InlineData("sbyte_abs", -5, 0)]
    [InlineData("short_abs", -5, 0)]
    [InlineData("int_abs", -5, 0)]
    [InlineData("long_abs", -5, 0)]
    [InlineData("int_clamp", 3, 5)]
    [InlineData("uint_clamp", 3, 5)]
    [InlineData("long_clamp", 3, 5)]
    [InlineData("double_clamp", 3, 5)]
    [InlineData("float_clamp", 3, 5)]
    [InlineData("mathf_clamp", 3, 5)]
    [InlineData("double_sign", -4, 0)]
    [InlineData("float_sign", -4, 0)]
    [InlineData("mathf_sign", -4, 0)]
    [InlineData("switch_expression", 2, 0)]
    public Task CudaValueKernelGivesTheManagedValue(string kernel, long left, long right) =>
        SameValueAsync(kernel, left, right);

    // Forms that could throw and that have no translation, so no kernel can give a value for them.
    [Theory]
    [InlineData("", "int quotient = Math.DivRem(left[0], right[0], out int rest); result[0] = quotient + rest;")]
    [InlineData("[System.Runtime.CompilerServices.InlineArray(4)] public struct Four { private int first; }",
        "Four cells = default; result[0] = cells[left[0]];")]
    [InlineData("", "result[0] = checked(left[0] + right[0]);")]
    [InlineData("", "result[0] = checked((short)left[0]);")]
    public void TranspileRefusesAThrowingFormWithoutATranslation(string declaration, string body)
    {
        var result = CudaTestCompiler.Transpile(Module(declaration, "int", body));

        CudaTestCompiler.AssertRefused(result);
    }

    private static async Task TrappedAsync(string name, long left, long right)
    {
        Assert.ThrowsAny<Exception>(() => Managed(name, left, right));

        var line = await DeviceAsync(name, left, right).ConfigureAwait(false);

        CudaTrapChild.AssertTrapped(line);
    }

    private static async Task SameValueAsync(string name, long left, long right)
    {
        var expected = Managed(name, left, right);

        var line = await DeviceAsync(name, left, right).ConfigureAwait(false);

        Assert.Equal(string.Create(CultureInfo.InvariantCulture, $"ok {expected}"), line);
    }

    private static string Source(string name)
    {
        var (type, body) = Kernels[name];
        return Module(string.Empty, type, body);
    }

    private static string Module(string declaration, string type, string body)
    {
        return $$"""
            using System;
            using Supprocom.CSharp2CUDA;

            {{declaration}}

            [TranspileToCUDA]
            public static unsafe class TrapModule
            {
                [CudaGlobal(Name = "k")]
                public static void K({{type}}* left, {{type}}* right, {{type}}* result)
                {
                    {{body}}
                }
            }
            """;
    }

    private static bool Wide(string name) => Kernels[name].Type is "long" or "ulong";

    private static Task<string> DeviceAsync(string name, long left, long right)
    {
        var result = CudaTestCompiler.Transpile(Source(name));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        return CudaTrapChild.RunAsync(
            result.Source, "k", Wide(name) ? "64" : "32", left, right, TimeSpan.FromSeconds(300));
    }

    // The kernel itself, run as managed code. The result is read with the width the child reads.
    private static unsafe long Managed(string name, long left, long right)
    {
        using var image = new MemoryStream();
        var emit = CudaTestCompiler.CreateCompilation(Source(name)).Emit(image);
        Assert.True(emit.Success, string.Join(Environment.NewLine, emit.Diagnostics));
        var kernel = Assembly.Load(image.ToArray()).GetType("TrapModule")!.GetMethod("K")!;
        var parameters = kernel.GetParameters();
        long first = left;
        long second = right;
        long output = -1;
        kernel.Invoke(
            null,
            BindingFlags.DoNotWrapExceptions,
            null,
            [
                Pointer.Box(&first, parameters[0].ParameterType),
                Pointer.Box(&second, parameters[1].ParameterType),
                Pointer.Box(&output, parameters[2].ParameterType),
            ],
            CultureInfo.InvariantCulture);
        return Wide(name) ? output : (int)output;
    }
}
