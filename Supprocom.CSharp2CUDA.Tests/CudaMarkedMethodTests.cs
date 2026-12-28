using System.Globalization;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodTests
{
    private const string Pairs = nameof(CudaMarkedMethodTests);

    [Fact]
    public void PublicApiExposesCudaAnyOrderAndRemovesCudaLoopAttributeAndOrder()
    {
        var assembly = typeof(Cuda).Assembly;
        Assert.Null(assembly.GetType("Supprocom.CSharp2CUDA.CudaLoopAttribute"));
        Assert.Null(assembly.GetType("Supprocom.CSharp2CUDA.CudaLoopOrder"));
        var anyOrder = typeof(Cuda).GetMethod(nameof(Cuda.AnyOrder), Type.EmptyTypes);
        Assert.NotNull(anyOrder);
        Assert.True(anyOrder.IsStatic);
        Assert.Equal(typeof(void), anyOrder.ReturnType);

        var transpileUsage = Assert.IsType<AttributeUsageAttribute>(Attribute.GetCustomAttribute(typeof(TranspileToCUDAAttribute), typeof(AttributeUsageAttribute)));
        Assert.Equal(AttributeTargets.Class | AttributeTargets.Method, transpileUsage.ValidOn);
    }

    [Fact]
    public void Diagnostics52To54HaveExpectedDefaultSeverities()
    {
        var d52 = GetDescriptor("CS2CUDA052");
        var d53 = GetDescriptor("CS2CUDA053");
        var d54 = GetDescriptor("CS2CUDA054");
        Assert.Equal(DiagnosticSeverity.Info, d52.DefaultSeverity);
        Assert.Equal(DiagnosticSeverity.Info, d53.DefaultSeverity);
        Assert.Equal(DiagnosticSeverity.Error, d54.DefaultSeverity);
        Assert.True(d52.IsEnabledByDefault);
        Assert.True(d53.IsEnabledByDefault);
        Assert.True(d54.IsEnabledByDefault);
        Assert.Contains("Cuda.AnyOrder()", d52.MessageFormat.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        Assert.DoesNotContain("CudaLoop", d52.MessageFormat.ToString(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        Assert.Equal(
            "'{0}' needs its value from the step before (line {1}), so the loop over '{2}' can't run in any order. Remove Cuda.AnyOrder().",
            d54.MessageFormat.ToString(CultureInfo.InvariantCulture));
    }

    [Fact]
    public void CrossFileCallAndSequenceReturnAbiEmitCleanKernel()
    {
        var compilation = CudaTestCompiler.AddSource(
            CudaTestCompiler.CreateCompilation("""
                public static class MathHelper
                {
                    public static double Scale(double x, double factor) => x * factor;
                }
                """, "MathHelper.cs"),
            """
                using Supprocom.CSharp2CUDA;
                public static class Entry
                {
                    [TranspileToCUDA]
                    public static double[] ScaleAll(double[] values, double factor)
                    {
                        var outValues = new double[values.Length];
                        for (int i = 0; i < values.Length; i++)
                            outValues[i] = MathHelper.Scale(values[i], factor);
                        return outValues;
                    }
                }
                """,
            "Entry.cs");
        var result = CudaTranspiler.Transpile(compilation);

        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain(result.Diagnostics, static d => d.Id is "CS2CUDA052" or "CS2CUDA053" or "CS2CUDA054");
        Assert.Contains("// ScaleAll, Entry.cs line 4", result.Source, StringComparison.Ordinal);
        Assert.Contains("const double* values, int values_length, double factor, double* result, int result_length, int* result_count, csharp2cuda_error* error", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(x, factor)", result.Source, StringComparison.Ordinal);
        Assert.Contains("MathHelper_Scale(values[i], factor)", result.Source, StringComparison.Ordinal);
        Assert.True(result.EntryPoints.Length == 1);
        Assert.Equal("ScaleAll", result.EntryPoints[0].CudaName);
    }

    [Fact]
    public void ParameterAbiCoversReadOnlyWrittenListTupleRefOutAnd2D()
    {
        const string source = """
            using System;
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;

            public static class AbiSamples
            {
                [TranspileToCUDA]
                public static (int Min, int Max) Inspect(
                    ReadOnlySpan<int> ro,
                    IReadOnlyList<int> roList,
                    IList<int> iList,
                    IEnumerable<int> seq,
                    int[] written,
                    List<int> growing,
                    int[,] grid,
                    ref int counter,
                    out int flag)
                {
                    written[0] = ro[0] + roList[0] + iList[0] + grid[1, 2] + grid.GetLength(0) + grid.GetLength(1) + grid.Length;
                    counter += 1;
                    flag = 1;
                    return (written[0], counter);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("const int* ro, int ro_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* roList, int roList_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* iList, int iList_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* seq, int seq_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* written, int written_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* growing, int growing_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* grid, int grid_rows, int grid_columns", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* counter, int* flag", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* result_Min, int* result_Max", result.Source, StringComparison.Ordinal);
        Assert.Contains("grid[(long long)(1) * grid_columns + (2)]", result.Source, StringComparison.Ordinal);
        Assert.Contains("grid_rows", result.Source, StringComparison.Ordinal);
        Assert.Contains("grid_columns", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticDataCoversLiteralComputedAndWrittenMembers()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            public static class Tables
            {
                private static ReadOnlySpan<double> Gradients => [5, 2, -5, 2];
                private static readonly int[] Fixed = [1, 2, 3];
                private static readonly int[] Primes = CreatePrimes();
                private static int Calls;

                private static int[] CreatePrimes() => [2, 3, 5];

                [TranspileToCUDA]
                public static double Lookup(int i)
                {
                    Calls++;
                    return Gradients[i] + Fixed[i] + Primes[i] + Calls;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__device__ const double Gradients[4] = { 5.0, 2.0, -5.0, 2.0 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ const int Fixed[3] = { 1, 2, 3 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("const int* Primes, int Primes_length", result.Source, StringComparison.Ordinal);
        Assert.Contains("int* Calls", result.Source, StringComparison.Ordinal);
        Assert.Contains("//   Primes: contents of Tables.Primes", result.Source, StringComparison.Ordinal);
        Assert.Contains("//   Calls: contents of Tables.Calls", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void LoopDiagnosticsReport052AndRespectPragmaDisable()
    {
        const string scatterSource = """
            using Supprocom.CSharp2CUDA;
            public static class Loops
            {
                [TranspileToCUDA]
                public static void Scatter(double[] target, int[] index, double[] values, int n)
                {
                    for (int i = 0; i < n; i++)
                        target[index[i]] = values[i];
                }
            }
            """;
        var scatter = CudaTestCompiler.Transpile(scatterSource);
        Assert.True(scatter.Succeeded, Format(scatter));
        Assert.Contains(scatter.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA052", StringComparison.Ordinal) && d.Severity == DiagnosticSeverity.Info);

        const string suppressedSource = """
            using Supprocom.CSharp2CUDA;
            public static class Loops
            {
                [TranspileToCUDA]
                public static void Scatter(double[] target, int[] index, double[] values, int n)
                {
            #pragma warning disable CS2CUDA052
                    for (int i = 0; i < n; i++)
                        target[index[i]] = values[i];
            #pragma warning restore CS2CUDA052
                }
            }
            """;
        var suppressed = CudaTestCompiler.Transpile(suppressedSource);
        Assert.True(suppressed.Succeeded, Format(suppressed));
        Assert.DoesNotContain(suppressed.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA052", StringComparison.Ordinal));
    }

    [Fact]
    public void LoopDiagnosticsReport053And054()
    {
        const string carriedSource = """
            using Supprocom.CSharp2CUDA;
            public static class Loops
            {
                [TranspileToCUDA]
                public static double Decay(double[] values, int n)
                {
                    double state = 0;
                    for (int i = 0; i < n; i++)
                        state = state * 0.9 + values[i];
                    return state;
                }
            }
            """;
        var carried = CudaTestCompiler.Transpile(carriedSource);
        Assert.True(carried.Succeeded, Format(carried));
        Assert.Contains(carried.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA053", StringComparison.Ordinal) && d.Severity == DiagnosticSeverity.Info);

        const string conflictSource = """
            using Supprocom.CSharp2CUDA;
            public static class Loops
            {
                [TranspileToCUDA]
                public static double Decay(double[] values, int n)
                {
                    double state = 0;
                    Cuda.AnyOrder();
                    for (int i = 0; i < n; i++)
                        state = state * 0.9 + values[i];
                    return state;
                }
            }
            """;
        var conflict = CudaTestCompiler.Transpile(conflictSource);
        CudaTestCompiler.AssertRefused(conflict, "CS2CUDA054");
    }

    [Fact]
    public void AnyOrderBeforeIndirectScatterRunsInParallelWithoutCs2Cuda052()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class ScatterAnyOrder
            {
                [TranspileToCUDA]
                public static void Scatter(int[] a, int[] n, int count)
                {
                    Cuda.AnyOrder();
                    for (int i = 0; i < count; i++)
                        a[n[i]] = i;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA052", StringComparison.Ordinal));
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnyOrderAppliesOnlyToImmediatelyFollowingLoopWhenTwoLoopsShareNameI()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class TwoLoopsSameVar
            {
                [TranspileToCUDA]
                public static void Run(int[] a, int[] b, int[] idx, int count)
                {
                    for (int i = 0; i < count; i++)
                        a[idx[i]] = i;
                    Cuda.AnyOrder();
                    for (int i = 0; i < count; i++)
                        b[idx[i]] = i;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        var d52Matches = result.Diagnostics.Where(static d => string.Equals(d.Id, "CS2CUDA052", StringComparison.Ordinal)).ToArray();
        Assert.True(d52Matches.Length == 1, $"Expected 1 CS2CUDA052 diagnostic, got {d52Matches.Length}: {Format(result)}");
        var d52 = d52Matches[0];
        Assert.Equal(DiagnosticSeverity.Info, d52.Severity);
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_threads()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AnyOrderBeforeCarriedArrayRecurrenceReportsCs2Cuda054Verbatim()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class CarriedAnyOrder
            {
                [TranspileToCUDA]
                public static void Recurrence(int[] b, int count)
                {
                    Cuda.AnyOrder();
                    for (int i = 1; i < count; i++)
                        b[i] = b[i - 1] + 1;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA054");
        var d54Matches = result.Diagnostics.Where(static d => string.Equals(d.Id, "CS2CUDA054", StringComparison.Ordinal)).ToArray();
        Assert.True(d54Matches.Length == 1, $"Expected 1 CS2CUDA054 diagnostic, got {d54Matches.Length}: {Format(result)}");
        var diag = d54Matches[0];
        Assert.Equal(
            "'b' needs its value from the step before (line 9), so the loop over 'i' can't run in any order. Remove Cuda.AnyOrder().",
            diag.GetMessage(CultureInfo.InvariantCulture));
    }

    [Fact]
    public void AnyOrderAndUnrollDirectlyBeforeLoopWorkInEitherOrder()
    {
        const string anyThenUnroll = """
            using Supprocom.CSharp2CUDA;
            public static class AnyThenUnrollSample
            {
                [TranspileToCUDA]
                public static void Scatter(int[] a, int[] n, int count)
                {
                    Cuda.AnyOrder();
                    Cuda.Unroll(4);
                    for (int i = 0; i < count; i++)
                        a[n[i]] = i;
                }
            }
            """;

        const string unrollThenAny = """
            using Supprocom.CSharp2CUDA;
            public static class UnrollThenAnySample
            {
                [TranspileToCUDA]
                public static void Scatter(int[] a, int[] n, int count)
                {
                    Cuda.Unroll(4);
                    Cuda.AnyOrder();
                    for (int i = 0; i < count; i++)
                        a[n[i]] = i;
                }
            }
            """;

        AssertAnyOrderWithUnroll(CudaTestCompiler.Transpile(anyThenUnroll));
        AssertAnyOrderWithUnroll(CudaTestCompiler.Transpile(unrollThenAny));
    }

    [Fact]
    public void AnyOrderNotBeforeLoopOrDuplicatedReportsCs2Cuda066Verbatim()
    {
        const string misplaced = """
            using Supprocom.CSharp2CUDA;
            public static class MisplacedAnyOrder
            {
                [TranspileToCUDA]
                public static int Run(int[] a, int count)
                {
                    Cuda.AnyOrder();
                    int total = 0;
                    for (int i = 0; i < count; i++)
                        total += a[i];
                    return total;
                }
            }
            """;

        const string duplicated = """
            using Supprocom.CSharp2CUDA;
            public static class DuplicatedAnyOrder
            {
                [TranspileToCUDA]
                public static void Scatter(int[] a, int[] n, int count)
                {
                    Cuda.AnyOrder();
                    Cuda.AnyOrder();
                    for (int i = 0; i < count; i++)
                        a[n[i]] = i;
                }
            }
            """;

        AssertInvalidAnyOrder(CudaTestCompiler.Transpile(misplaced));
        AssertInvalidAnyOrder(CudaTestCompiler.Transpile(duplicated));
    }

    private static void AssertAnyOrderWithUnroll(CudaTranspilationResult result)
    {
        Assert.True(result.Succeeded, Format(result));
        Assert.DoesNotContain(result.Diagnostics, static d => d.Id is "CS2CUDA052" or "CS2CUDA066");
        Assert.Contains("#pragma unroll 4", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", result.Source, StringComparison.Ordinal);
    }

    private static void AssertInvalidAnyOrder(CudaTranspilationResult result)
    {
        CudaTestCompiler.AssertRefused(result, "CS2CUDA066");
        Assert.Contains(
            result.Diagnostics,
            static d => string.Equals(d.Id, "CS2CUDA066", StringComparison.Ordinal) &&
                string.Equals(d.GetMessage(CultureInfo.InvariantCulture), "Cuda.AnyOrder must stand directly before a loop, once", StringComparison.Ordinal));
    }

    [Fact]
    public void SmallThingsSupportInlineOutNullablePropertyPatternLockAndInterlocked()
    {
        const string source = """
            using System.Threading;
            using Supprocom.CSharp2CUDA;

            public struct Point { public int X; public int Y; }

            public static class SmallThings
            {
                private static int Total;

                private static bool TryDouble(int x, out int doubled)
                {
                    doubled = x * 2;
                    return x > 0;
                }

                [TranspileToCUDA]
                public static int Run(int v, Point p, int? maybe)
                {
                    int result = 0;
                    if (TryDouble(v, out int y))
                        result += y;
                    if (p is { X: > 0, Y: >= 1 })
                        result += 10;
                    if (maybe != null && maybe.HasValue)
                        result += maybe.Value + maybe.GetValueOrDefault(5);
                    object gate = default!;
                    lock (gate)
                    {
                        result += Interlocked.Increment(ref Total);
                        result += Interlocked.Decrement(ref Total);
                        result += Interlocked.Add(ref Total, 3);
                    }
                    return result;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("struct csharp2cuda_nullable", result.Source, StringComparison.Ordinal);
        Assert.Contains("int y = {};", result.Source, StringComparison.Ordinal);
        Assert.Contains("SmallThings_TryDouble(v, &(y))", result.Source, StringComparison.Ordinal);
        Assert.Contains("(((p).X) > (0)) && (((p).Y) >= (1))", result.Source, StringComparison.Ordinal);
        Assert.Contains("/* lock elided: single-thread marked method */", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_pre_inc((*Total))", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_pre_dec((*Total))", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_assign((*Total), 3)", result.Source, StringComparison.Ordinal);
        Assert.Contains("int local_result = 0;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("int result = ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void IeeePredicatesThrowIfAndArrayFillClearEmitExactCuda()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            public static class LibraryChecks
            {
                [TranspileToCUDA]
                public static int Check(double d, float f, int[] data, int n)
                {
                    ArgumentNullException.ThrowIfNull(data);
                    ArgumentOutOfRangeException.ThrowIfNegative(n);
                    ArgumentOutOfRangeException.ThrowIfNegativeOrZero(n);
                    ArgumentOutOfRangeException.ThrowIfZero(n);
                    ArgumentOutOfRangeException.ThrowIfEqual(n, 99);
                    ArgumentOutOfRangeException.ThrowIfNotEqual(n, 1);
                    ArgumentOutOfRangeException.ThrowIfGreaterThan(n, 10);
                    ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(n, 10);
                    ArgumentOutOfRangeException.ThrowIfLessThan(n, 1);
                    ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(n, 0);
                    Array.Clear(data);
                    Array.Fill(data, 7);
                    bool b = double.IsPositiveInfinity(d) || double.IsNegativeInfinity(d) ||
                        double.IsFinite(d) || double.IsNaN(d) || double.IsInfinity(d) ||
                        double.IsNegative(d) || double.IsNormal(d) || double.IsSubnormal(d) ||
                        float.IsPositiveInfinity(f) || float.IsNegativeInfinity(f) ||
                        float.IsFinite(f) || float.IsNaN(f) || float.IsInfinity(f) ||
                        float.IsNegative(f) || float.IsNormal(f) || float.IsSubnormal(f);
                    return b ? 1 : 0;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("0x7FF0000000000000ull", result.Source, StringComparison.Ordinal);
        Assert.Contains("0xFFF0000000000000ull", result.Source, StringComparison.Ordinal);
        Assert.Contains("0x7F800000u", result.Source, StringComparison.Ordinal);
        Assert.Contains("0xFF800000u", result.Source, StringComparison.Ordinal);
        Assert.Contains("((__double_as_longlong(d)) < 0ll)", result.Source, StringComparison.Ordinal);
        Assert.Contains("((__float_as_int(f)) < 0)", result.Source, StringComparison.Ordinal);
        Assert.Contains("0x0010000000000000ull", result.Source, StringComparison.Ordinal);
        Assert.Contains("0x00800000u", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error,", result.Source, StringComparison.Ordinal);
        Assert.Contains("data[c2c_i_", result.Source, StringComparison.Ordinal);
        Assert.Contains("= 7;", result.Source, StringComparison.Ordinal);
        Assert.Contains("= {};", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("System.Math.Exp(x)", "Math.Exp")]
    [InlineData("System.Math.Pow(x, 2.0)", "Math.Pow")]
    [InlineData("System.MathF.Sin((float)x)", "MathF.Sin")]
    public void NonExactMathMethodsRemainRefusedInMarkedMethods(string call, string expectedName)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;
            public static class Refused
            {
                [TranspileToCUDA]
                public static double Eval(double x) => {{call}};
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.Contains(expectedName, string.Join('\n', result.Diagnostics.Select(static d => d.GetMessage(CultureInfo.InvariantCulture))), StringComparison.Ordinal);
    }

    [Fact]
    public void PinnedPairMatchesScaleAll()
    {
        const string code = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class PairSample
            {
                [TranspileToCUDA]
                public static double SqrtAdd(double a, double b) => Math.Sqrt(a + b);
            }
            """;
        CudaTranslationPairs.AssertPair(Pairs, "sqrt_add", code, CudaTestCompiler.Transpile(code));
    }

    [Fact]
    public void NonStaticMarkedMethodIsRefused()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public sealed class Bad
            {
                [TranspileToCUDA]
                public int Instance(int x) => x + 1;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA002");
    }

    [Fact]
    public void MixingMarkedClassAndMarkedMethodIsRefused()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
            [TranspileToCUDA]
            public static class ClassUnit
            {
                [CudaGlobal]
                public static unsafe void K(int* r) { r[(int)threadIdx.x] = 1; }
            }
            public static class MethodUnit
            {
                [TranspileToCUDA]
                public static int F(int x) => x + 1;
            }
            """;
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA002");
    }

    private static DiagnosticDescriptor GetDescriptor(string id) =>
        CudaDiagnostics.All.First(d => string.Equals(d.Id, id, StringComparison.Ordinal));

    private static string Format(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static d => d.ToString()));
}
