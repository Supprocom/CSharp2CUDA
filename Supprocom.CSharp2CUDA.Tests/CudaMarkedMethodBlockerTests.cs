using System.Globalization;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodBlockerTests
{
    [Fact]
    public void Blocker1CompoundFloatPercentIntWrappingDivGuardShiftAndFloatToIntCast()
    {
        const string source = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;

            public static class Arith
            {
                private static int Counter;

                [TranspileToCUDA]
                public static int Compute(double d, float f, int a, int b, uint u, long l)
                {
                    d += 1.5;
                    d %= 2.0;
                    f *= 2.0f;
                    f %= 3.0f;
                    int x = a + b;
                    x -= a * b;
                    x++;
                    x = -x;
                    x = x / b;
                    x = x % b;
                    int s = (a << 35) + (a >> 35) + (a >>> 35);
                    uint us = (u << 35) + (u >> 35);
                    long ls = (l << 65) + (l >> 65) + (l >>> 65);
                    int c = (int)d + (int)f;
                    int inc = Interlocked.Increment(ref Counter);
                    int add = Interlocked.Add(ref Counter, 3);
                    return x + s + (int)us + (int)ls + c + inc + add;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("d += ", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("f *= ", result.Source, StringComparison.Ordinal);
        Assert.Contains("fmod(", result.Source, StringComparison.Ordinal);
        Assert.Contains("fmodf(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_sub(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_neg(", result.Source, StringComparison.Ordinal);
        Assert.Contains("DivideByZeroException", result.Source, StringComparison.Ordinal);
        Assert.Contains("OverflowException", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_shl(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_shr(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_ushr(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_u32_shl(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_u32_shr(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_shl(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_shr(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_ushr(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_to_i32(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_to_i32(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(">>>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker1CheckedExpressionIsRefused()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class CheckedSample
            {
                [TranspileToCUDA]
                public static int Add(int a, int b) => checked(a + b);
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA012");
    }

    [Fact]
    public void Blocker2ThrowIfFloatUsesExactNegativeEqualsAndCompareToSemantics()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            public static class RangeChecks
            {
                [TranspileToCUDA]
                public static void Check(double a, double b, float fa, float fb)
                {
                    ArgumentOutOfRangeException.ThrowIfNegative(a);
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(a);
                    ArgumentOutOfRangeException.ThrowIfZero(a);
                    ArgumentOutOfRangeException.ThrowIfEqual(a, b);
                    ArgumentOutOfRangeException.ThrowIfNotEqual(a, b);
                    ArgumentOutOfRangeException.ThrowIfGreaterThan(a, b);
                    ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(a, b);
                    ArgumentOutOfRangeException.ThrowIfLessThan(a, b);
                    ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(a, b);
                    ArgumentOutOfRangeException.ThrowIfNegative(fa);
                    ArgumentOutOfRangeException.ThrowIfEqual(fa, fb);
                    ArgumentOutOfRangeException.ThrowIfLessThan(fa, fb);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_f64_is_negative(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_equals(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_compare_to(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_is_negative(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_equals(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f32_compare_to(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker2ThrowIfFloatEdgeValuesPreserveExactBits()
    {
        const string edgeValues = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class RangeEdges
            {
                private const double NegZero = -0.0;
                private const double PosZero = +0.0;
                private const double PosNaN = double.NaN;
                private const double NegNaN = -double.NaN;
                private const double PosInf = double.PositiveInfinity;
                private const double NegInf = double.NegativeInfinity;

                [TranspileToCUDA]
                public static void CheckEdges()
                {
                    ArgumentOutOfRangeException.ThrowIfNegative(NegZero);
                    ArgumentOutOfRangeException.ThrowIfNegative(PosZero);
                    ArgumentOutOfRangeException.ThrowIfNegative(PosNaN);
                    ArgumentOutOfRangeException.ThrowIfNegative(NegNaN);
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NegZero);
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(PosZero);
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(NegNaN);
                    ArgumentOutOfRangeException.ThrowIfZero(NegZero);
                    ArgumentOutOfRangeException.ThrowIfZero(PosZero);
                    ArgumentOutOfRangeException.ThrowIfEqual(PosNaN, NegNaN);
                    ArgumentOutOfRangeException.ThrowIfEqual(NegZero, PosZero);
                    ArgumentOutOfRangeException.ThrowIfNotEqual(PosNaN, NegNaN);
                    ArgumentOutOfRangeException.ThrowIfNotEqual(NegZero, PosZero);
                    ArgumentOutOfRangeException.ThrowIfGreaterThan(PosZero, PosNaN);
                    ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(PosNaN, NegNaN);
                    ArgumentOutOfRangeException.ThrowIfLessThan(PosNaN, PosZero);
                    ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(NegInf, PosInf);
                }
            }
            """;
        var edges = CudaTestCompiler.Transpile(edgeValues);
        Assert.True(edges.Succeeded, Format(edges));
        Assert.Contains("0x8000000000000000ULL", edges.Source, StringComparison.Ordinal);
        Assert.Contains("0x7ff0000000000000ULL", edges.Source, StringComparison.Ordinal);
        Assert.Contains("0xfff0000000000000ULL", edges.Source, StringComparison.Ordinal);
        Assert.Contains("double c2c_a_0 = __longlong_as_double(0x8000000000000000ULL);", edges.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_is_negative(c2c_a_0)", edges.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_f64_equals(c2c_a_", edges.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker3And4NonVoidHelperReturnsValueAndFixpointPropagatesErrorAndFinalStaticKind()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            public static class Chain
            {
                private static readonly int[] Table = [1, 2, 3];

                private static int Leaf(int[,] grid, int r, int c, int? maybe)
                {
                    Table[0] = 9;
                    return grid[r, c] + maybe.Value;
                }

                private static int Mid(int[,] grid, int r, int c, int? maybe)
                    => Leaf(grid, r, c, maybe) + Table[0];

                [TranspileToCUDA]
                public static int Entry(int[,] grid, int r, int c, int? maybe)
                    => Mid(grid, r, c, maybe) + Table[1];
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("__device__ const int Table", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* Table, int Table_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("return {};", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_throw(error, 1); return;", result.Source[..result.Source.IndexOf("extern \"C\"", StringComparison.Ordinal)], StringComparison.Ordinal);
        Assert.Contains("Chain_Mid(grid, grid_rows, grid_columns, r, c, maybe, Table, Table_length, error)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker5NonEntrySequenceHelperIsRefusedAndEntryChecksNegativeLength()
    {
        const string helperSource = """
            using Supprocom.CSharp2CUDA;
            public static class SeqHelper
            {
                private static int[] Make(int n) => new int[n];

                [TranspileToCUDA]
                public static int Run(int n) => Make(n)[0];
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(helperSource), "CS2CUDA061");

        const string entrySource = """
            using Supprocom.CSharp2CUDA;
            public static class SeqEntry
            {
                [TranspileToCUDA]
                public static int[] Make(int n)
                {
                    var output = new int[n];
                    return output;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(entrySource);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("< 0 || result_length <", result.Source, StringComparison.Ordinal);

        const string wrongReturnSource = """
            using Supprocom.CSharp2CUDA;
            public static class WrongReturn
            {
                [TranspileToCUDA]
                public static int[] Make(int[] other, int n)
                {
                    var output = new int[n];
                    return other;
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(wrongReturnSource), "CS2CUDA061");
    }

    [Fact]
    public void Blocker6ListAddRecursionAndUnsupportedObjectCreationAreRefused()
    {
        const string listAdd = """
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class ListSample
            {
                [TranspileToCUDA]
                public static void Push(List<int> items, int value) => items.Add(value);
            }
            """;
        var pushed = CudaTestCompiler.Transpile(listAdd);
        Assert.True(pushed.Succeeded, Format(pushed));
        Assert.Contains("csharp2cuda_param_list_add(items, items_length, items_count, value,", pushed.Source, StringComparison.Ordinal);

        const string directRec = """
            using Supprocom.CSharp2CUDA;
            public static class RecSample
            {
                [TranspileToCUDA]
                public static int Fact(int n) => n <= 1 ? 1 : n * Fact(n - 1);
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(directRec), "CS2CUDA027");

        const string mutualRec = """
            using Supprocom.CSharp2CUDA;
            public static class MutualSample
            {
                private static int B(int n) => n <= 0 ? 0 : A(n - 1);
                [TranspileToCUDA]
                public static int A(int n) => n <= 0 ? 1 : B(n - 1);
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(mutualRec), "CS2CUDA027");

        const string newObj = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class NewObjSample
            {
                [TranspileToCUDA]
                public static int Run()
                {
                    var rng = new Random();
                    return rng.Next();
                }
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(newObj), "CS2CUDA030");
    }

    [Fact]
    public void Blocker7ComputedScalarStaticAndTransitiveWrittenParameterWork()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class Mutability
            {
                private static readonly int Factor = MakeFactor();
                private static readonly int[] ConstData = [1, 2, 3];

                private static int MakeFactor() => 42;
                private static void WriteFirst(int[] arr) { arr[0] = 7; }

                [TranspileToCUDA]
                public static int Run(int[] values)
                {
                    ConstData[1] = 5;
                    WriteFirst(values);
                    return values[0] + Factor + ConstData[1];
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("int* values, int values_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int Factor", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ const int ConstData", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* ConstData, int ConstData_length", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker8LiteralsFormatAsValidExactCpp()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class Literals
            {
                private const bool Flag = true;
                private const char Letter = 'a';
                private const double DInf = double.PositiveInfinity;
                private const double DNaN = double.NaN;
                private const float Five = 5f;
                private const float FNegZero = -0.0f;
                private const int MinI32 = int.MinValue;
                private const long MinI64 = long.MinValue;

                [TranspileToCUDA]
                public static double Sample()
                {
                    bool b = Flag;
                    char c = Letter;
                    int big = 1_000;
                    int m32 = MinI32;
                    long m64 = MinI64;
                    float f = Five + FNegZero;
                    double d = DInf + DNaN;
                    return (b ? 1.0 : 0.0) + c + big + m32 + m64 + f + d;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("True", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("5f", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("NaNf", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("1_000", result.Source, StringComparison.Ordinal);
        Assert.Contains("5.0f", result.Source, StringComparison.Ordinal);
        Assert.Contains("1000", result.Source, StringComparison.Ordinal);
        Assert.Contains("(-2147483647 - 1)", result.Source, StringComparison.Ordinal);
        Assert.Contains("(-9223372036854775807LL - 1LL)", result.Source, StringComparison.Ordinal);
        Assert.Contains("__int_as_float(0x80000000)", result.Source, StringComparison.Ordinal);
        Assert.Contains("__longlong_as_double(0x7ff0000000000000ULL)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker9LocalResultAndMultipleEntryNamesAndOverloadsDoNotCollide()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            namespace Ns1
            {
                public struct Pair { public int A; }
                public static class Util
                {
                    public static int H(int x) => x + 1;
                    public static int H(double x) => (int)x;
                }
                public static class A
                {
                    [TranspileToCUDA]
                    public static int Run(int v, Pair p)
                    {
                        int result = Util.H(v) + Util.H(1.5) + p.A;
                        return result;
                    }
                }
            }

            namespace Ns2
            {
                public struct Pair { public int B; }
                public static class Util
                {
                    public static int H(int x) => x + 2;
                }
                public static class B
                {
                    [TranspileToCUDA]
                    public static int Run(int v, Pair p)
                    {
                        int result = Util.H(v) + p.B;
                        return result;
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain("int result = ", result.Source, StringComparison.Ordinal);
        Assert.True(result.EntryPoints.Length == 2);
        Assert.NotEqual(result.EntryPoints[0].CudaName, result.EntryPoints[1].CudaName, StringComparer.Ordinal);
        Assert.Contains("Ns1_Pair", result.Source, StringComparison.Ordinal);
        Assert.Contains("Ns2_Pair", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("for (int i = 1; i < n; i++) { a[i] = 1; a[i - 1] = a[i]; }")]
    [InlineData("for (int i = 0; i < n; i++) { a[0] = a[0] + x[i]; }")]
    [InlineData("for (int i = 0; i < n; i++) { a[0]++; }")]
    [InlineData("for (int i = 1; i < n; i++) { int p = i - 1; a[i] = a[p]; }")]
    [InlineData("for (int i = 1; i < n; i++) { a[-1 + i] = a[i]; }")]
    [InlineData("for (int i = 1; i < n; i++) { var b = a; b[i - 1] = a[i]; }")]
    [InlineData("for (int i = 0; i < n; i++) { a[idx[i]] += x[i]; }")]
    public void Blocker10LoopOrderAnyRefusesSoundlyOnCarriedOrUnprovenIndexDependencies(string loopBody)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;
            public static class LoopSoundness
            {
                [TranspileToCUDA]
                [CudaLoop("i", CudaLoopOrder.Any)]
                public static void Kernel(int[] a, int[] x, int[] idx, int n)
                {
                    {{loopBody}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA054");
    }

    [Fact]
    public void NonBlockersCoverMemberLengthEmptyPatternNullableEqArrayNullMultiForHeaderAndValidation()
    {
        const string okSource = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct Box { public int Length; public int Count; }
            public static class NonBlockers
            {
                [TranspileToCUDA]
                public static int Pure(Box box, int? a, int? b)
                {
                    int total = box.Length + box.Count;
                    if (box is { }) total += 1;
                    if (a == b || a == 5) total += 2;
                    for (int i = 0, j = 1; i < 2; i++, j++) total += i + j;
                    return total;
                }
            }
            """;
        var ok = CudaTestCompiler.Transpile(okSource);
        Assert.True(ok.Succeeded, Format(ok));
        Assert.Contains("box.Length", ok.Source, StringComparison.Ordinal);
        Assert.Contains("box.Count", ok.Source, StringComparison.Ordinal);
        Assert.Contains("if (true)", ok.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_nullable_equals(", ok.Source, StringComparison.Ordinal);
        Assert.Contains("for (int i = 0, j = 1;", ok.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("valid if error stays zero", ok.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NonBlockersValidateArrayNullObjectAsyncInParamsGenericAndOutputPaths()
    {
        const string arrayNullSource = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ArrayNullCheck
            {
                [TranspileToCUDA]
                public static void Wipe(int[] a) => Array.Clear(a);
            }
            """;
        var wipe = CudaTestCompiler.Transpile(arrayNullSource);
        Assert.True(wipe.Succeeded, Format(wipe));
        Assert.Contains("if (a == nullptr)", wipe.Source, StringComparison.Ordinal);

        const string objParam = """
            using Supprocom.CSharp2CUDA;
            public static class ObjBad
            {
                [TranspileToCUDA]
                public static int Run(object x) => 1;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(objParam), "CS2CUDA007");
    }

    [Fact]
    public void NonBlockersRejectAsyncInParamsGenericContainerAndConflictingOutputPaths()
    {
        const string asyncBad = """
            using System.Threading.Tasks;
            using Supprocom.CSharp2CUDA;
            public static class AsyncBad
            {
                [TranspileToCUDA]
                public static async Task Run() => await Task.CompletedTask;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(asyncBad), "CS2CUDA002");

        const string inParamBad = """
            using Supprocom.CSharp2CUDA;
            public static class InBad
            {
                [TranspileToCUDA]
                public static int Run(in int x) => x;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(inParamBad), "CS2CUDA002");

        const string paramsBad = """
            using Supprocom.CSharp2CUDA;
            public static class ParamsBad
            {
                [TranspileToCUDA]
                public static int Run(params int[] x) => x[0];
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(paramsBad), "CS2CUDA002");

        const string genericContainerBad = """
            using Supprocom.CSharp2CUDA;
            public static class GenContainer<T>
            {
                [TranspileToCUDA]
                public static int Run(int x) => x;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(genericContainerBad), "CS2CUDA002");

        const string conflictingPaths = """
            using Supprocom.CSharp2CUDA;
            public static class PathsBad
            {
                [TranspileToCUDA("a.cu")]
                public static int A() => 1;
                [TranspileToCUDA("b.cu")]
                public static int B() => 2;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(conflictingPaths), "CS2CUDA022");
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture)));
}
