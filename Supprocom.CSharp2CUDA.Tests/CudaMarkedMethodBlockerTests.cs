using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodBlockerTests
{
    [Fact]
    public void Blocker1CompoundFloatPercentIntWrappingDivGuardShiftAndFloatToIntCast()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        Assert.DoesNotContain("d += ", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("f *= ", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda,
            "fmod(",
            "fmodf(",
            "csharp2cuda_i32_add(",
            "csharp2cuda_i32_sub(",
            "csharp2cuda_i32_mul(",
            "csharp2cuda_i32_neg(",
            "DivideByZeroException",
            "OverflowException",
            "csharp2cuda_i32_shl(",
            "csharp2cuda_i32_shr(",
            "csharp2cuda_i32_ushr(",
            "csharp2cuda_u32_shl(",
            "csharp2cuda_u32_shr(",
            "csharp2cuda_i64_shl(",
            "csharp2cuda_i64_shr(",
            "csharp2cuda_i64_ushr(",
            "csharp2cuda_f64_to_i32(",
            "csharp2cuda_f32_to_i32(");
        Assert.DoesNotContain(">>>", cuda, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("public static int Add(int a, int b) => checked(a + b);", "CS2CUDA012")]
    [InlineData("public static int Fact(int n) => n <= 1 ? 1 : n * Fact(n - 1);", "CS2CUDA027")]
    [InlineData("public static int Run(object x) => 1;", "CS2CUDA007")]
    [InlineData("public static async Task Run() => await Task.CompletedTask;", "CS2CUDA002")]
    [InlineData("public static int Run(in int x) => x;", "CS2CUDA002")]
    [InlineData("public static int Run(params int[] x) => x[0];", "CS2CUDA002")]
    public void UnsupportedMarkedMethodIsRefused(string method, string id) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(CudaTestCompiler.Methods(
            "[TranspileToCUDA]\n    " + method,
            usings: "using System.Threading.Tasks;")), id);

    [Fact]
    public void Blocker2ThrowIfFloatUsesExactNegativeEqualsAndCompareToSemantics()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda,
            "csharp2cuda_f64_is_negative(",
            "csharp2cuda_f64_equals(",
            "csharp2cuda_f64_compare_to(",
            "csharp2cuda_f32_is_negative(",
            "csharp2cuda_f32_equals(",
            "csharp2cuda_f32_compare_to(");
    }

    [Fact]
    public void Blocker2ThrowIfFloatEdgeValuesPreserveExactBits()
    {
        var edges = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(edges,
            "0x8000000000000000ULL",
            "0x7ff0000000000000ULL",
            "0xfff0000000000000ULL",
            "double c2c_a_0 = __longlong_as_double(0x8000000000000000ULL);",
            "csharp2cuda_f64_is_negative(c2c_a_0)",
            "csharp2cuda_f64_equals(c2c_a_");
    }

    [Fact]
    public void Blocker3And4NonVoidHelperReturnsValueAndFixpointPropagatesErrorAndFinalStaticKind()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        Assert.DoesNotContain("__device__ const int Table", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "int* Table, int Table_length", "return {};");
        Assert.DoesNotContain("csharp2cuda_throw(error, 1); return;", cuda[..cuda.IndexOf("extern \"C\"", StringComparison.Ordinal)], StringComparison.Ordinal);
        Assert.Contains("Chain_Mid(grid, grid_rows, grid_columns, r, c, maybe, Table, Table_length, error)", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker5NonEntrySequenceHelperIsRefusedAndEntryChecksNegativeLength()
    {
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class SeqHelper
            {
                private static int[] Make(int n) => new int[n];

                [TranspileToCUDA]
                public static int Run(int n) => Make(n)[0];
            }
            """), "CS2CUDA061");

        var cuda = CudaTestCompiler.Translate("""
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
            """);
        Assert.Contains("< 0 || result_length <", cuda, StringComparison.Ordinal);

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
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
            """), "CS2CUDA061");
    }

    [Fact]
    public void Blocker6ListAddWorksMutualRecursionAndUnsupportedObjectCreationAreRefused()
    {
        var pushed = CudaTestCompiler.Translate("""
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class ListSample
            {
                [TranspileToCUDA]
                public static void Push(List<int> items, int value) => items.Add(value);
            }
            """);
        Assert.Contains("csharp2cuda_param_list_add(items, items_length, items_count, value,", pushed, StringComparison.Ordinal);

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class MutualSample
            {
                private static int B(int n) => n <= 0 ? 0 : A(n - 1);
                [TranspileToCUDA]
                public static int A(int n) => n <= 0 ? 1 : B(n - 1);
            }
            """), "CS2CUDA027");

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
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
            """), "CS2CUDA030");
    }

    [Fact]
    public void Blocker7ComputedScalarStaticAndTransitiveWrittenParameterWork()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(cuda, "int* values, int values_length", "const int Factor");
        Assert.DoesNotContain("__device__ const int ConstData", cuda, StringComparison.Ordinal);
        Assert.Contains("int* ConstData, int ConstData_length", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void Blocker8LiteralsFormatAsValidExactCpp()
    {
        var cuda = CudaTestCompiler.Translate("""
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
            """);
        Assert.DoesNotContain("True", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("5f", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("NaNf", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("1_000", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda,
            "5.0f",
            "1000",
            "(-2147483647 - 1)",
            "(-9223372036854775807LL - 1LL)",
            "__int_as_float(0x80000000)",
            "__longlong_as_double(0x7ff0000000000000ULL)");
    }

    [Fact]
    public void Blocker9LocalResultAndMultipleEntryNamesAndOverloadsDoNotCollide()
    {
        var result = CudaTestCompiler.Transpile("""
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
            """);
        CudaTestCompiler.Translated(result);
        Assert.DoesNotContain("int result = ", result.Source, StringComparison.Ordinal);
        Assert.True(result.EntryPoints.Length == 2);
        Assert.NotEqual(result.EntryPoints[0].CudaName, result.EntryPoints[1].CudaName, StringComparer.Ordinal);
        CudaTestCompiler.AssertContains(result.Source, "Ns1_Pair", "Ns2_Pair");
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
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;
            public static class LoopSoundness
            {
                [TranspileToCUDA]
                public static void Kernel(int[] a, int[] x, int[] idx, int n)
                {
                    Cuda.AnyOrder();
                    {{loopBody}}
                }
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA054");
    }

    [Fact]
    public void NonBlockersCoverMemberLengthEmptyPatternNullableEqArrayNullMultiForHeaderAndValidation()
    {
        var ok = CudaTestCompiler.Translate("""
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
            """);
        CudaTestCompiler.AssertContains(ok,
            "box.Length",
            "box.Count",
            "if (true)",
            "csharp2cuda_nullable_equals(",
            "for (int i = 0, j = 1;");
        Assert.DoesNotContain("valid if error stays zero", ok, StringComparison.Ordinal);
    }

    [Fact]
    public void NonBlockersValidateArrayNullAndOutputPaths()
    {
        var wipe = CudaTestCompiler.Translate("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ArrayNullCheck
            {
                [TranspileToCUDA]
                public static void Wipe(int[] a) => Array.Clear(a);
            }
            """);
        Assert.Contains("if (a == nullptr)", wipe, StringComparison.Ordinal);
    }

    [Fact]
    public void NonBlockersRejectGenericContainerAndConflictingOutputPaths()
    {
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class GenContainer<T>
            {
                [TranspileToCUDA]
                public static int Run(int x) => x;
            }
            """), "CS2CUDA002");

        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class PathsBad
            {
                [TranspileToCUDA("a.cu")]
                public static int A() => 1;
                [TranspileToCUDA("b.cu")]
                public static int B() => 2;
            }
            """), "CS2CUDA022");
    }
}
