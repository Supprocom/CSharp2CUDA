using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaLoopAnalysisTests
{
    private const string VariantsSource = """
        using System;
        using System.Collections.Generic;

        namespace Sample;

        public static class Variants
        {
            public static void ForVariants(double[] dst, int n)
            {
                for (long i = 0; i < n; i += 2)
                    dst[i] = i;
                for (int j = n - 1; j >= 0; j--)
                    dst[j] = j;
                for (int k = 0; n > k; k = k + 1)
                    dst[k] = k;
            }

            public static void ForEachVariants(
                int[] arr,
                Span<int> span,
                ReadOnlySpan<int> roSpan,
                List<int> list,
                IReadOnlyList<int> roList,
                string text,
                int[] sink)
            {
                int idx = 0;
                foreach (var x in arr) sink[0] = x;
                foreach (var x in span) sink[0] = x;
                foreach (var x in roSpan) sink[0] = x;
                foreach (var x in list) sink[0] = x;
                foreach (var x in roList) sink[0] = x;
                foreach (var c in text) sink[0] = c + idx;
            }
        }
        """;

    private const string HazardsSource = """
        using System;
        using System.Collections.Generic;

        namespace Sample;

        public static class Hazards
        {
            public static void SharedRng(int[] dst, Random rng)
            {
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = rng.Next(6);
            }

            public static void LocalRng(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    var rng = new Random(i);
                    dst[i] = rng.Next(6);
                }
            }

            public static void MutatesLimit(int[] dst, int n)
            {
                for (int i = 0; i < n; i++)
                {
                    dst[i] = i;
                    n--;
                }
            }

            public static void MutatesInduction(int[] dst, int n)
            {
                for (int i = 0; i < n; i++)
                {
                    dst[i] = i;
                    i++;
                }
            }

            public static void MutatesForEachList(List<int> list)
            {
                foreach (var x in list)
                {
                    if (x > 0)
                        list.Add(x);
                }
            }

            public static void UnanalyzedCall(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                    Console.WriteLine(dst[i]);
            }

            public static void PureMathCall(double[] dst, double[] src)
            {
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = Math.Sqrt(src[i]);
            }

            public static void EffectfulHelper(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                    Touch(dst, i);
            }

            private static void Touch(int[] a, int i)
            {
                a[i] = 1;
            }

            public static void DuplicateVars(int[] a, int[] b)
            {
                for (int i = 0; i < a.Length; i++)
                    a[i] = i;
                for (int i = 0; i < b.Length; i++)
                    b[i] = i;
            }

            public static void InconsistentDirection(int[] dst, int n)
            {
                for (int i = 0; i < n; i--)
                    dst[0] = i;
            }
        }
        """;

    private const string ControlFlowSource = """
        using System;

        namespace Sample;

        public static class ControlFlow
        {
            public static void ContinueOnly(double[] dst, double[] src)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    if (src[i] == 0) continue;
                    dst[i] = src[i] * 2;
                }
            }

            public static void InnerSwitchBreak(double[] dst, int[] kind)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    switch (kind[i])
                    {
                        case 1:
                            dst[i] = 10;
                            break;
                        default:
                            dst[i] = 20;
                            break;
                    }
                }
            }

            public static void OuterGoto(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    if (i == 3) goto Done;
                    dst[i] = i;
                }
            Done:
                return;
            }

            public static void InnerLoopBreak(double[] dst, int n)
            {
                for (int i = 0; i < n; i++)
                {
                    double acc = 0;
                    for (int j = 0; j < n; j++)
                    {
                        if (j == 2) break;
                        acc += j;
                    }
                    dst[i] = acc;
                }
            }

            public static void NestedLambdaReturn(double[] dst, double[] src)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    Func<double, double> f = x =>
                    {
                        return x * 2;
                    };
                    dst[i] = src[i] + f(i);
                }
            }
        }
        """;

    private const string StencilSource = """
        namespace Sample;

        public static class Stencil
        {
            public static double[] RunTupleSwap(int n, int steps)
            {
                var now = new double[n];
                var next = new double[n];
                for (int t = 0; t < steps; t++)
                {
                    for (int i = 1; i < n - 1; i++)
                        next[i] = (now[i - 1] + now[i + 1]) / 2;
                    (now, next) = (next, now);
                }
                return now;
            }

            public static double[] RunTempSwap(int n, int steps)
            {
                var now = new double[n];
                var next = new double[n];
                for (int t = 0; t < steps; t++)
                {
                    for (int i = 1; i < n - 1; i++)
                        next[i] = (now[i - 1] + now[i + 1]) / 2;
                    var old = now;
                    now = next;
                    next = old;
                }
                return now;
            }

            public static void Interchangeable(double[] a, int steps)
            {
                for (int t = 0; t < steps; t++)
                    for (int i = 0; i < a.Length; i++)
                        a[i] = a[i] * 2 + t;
            }
        }
        """;

    private const string ExceptionsSource = """
        using System;

        namespace Sample;

        public static class Exceptions
        {
            public static double[] NoneCase(double[] values, double factor)
            {
                var r = new double[values.Length];
                for (int i = 0; i < values.Length; i++)
                    r[i] = values[i] * factor;
                return r;
            }

            public static void LimitComputableCase(double[] dst, double[] part, int n)
            {
                for (int i = 0; i < n; i++)
                    dst[i] = part[i];
            }

            public static int[] OneRoundCase(int[] vals)
            {
                var map = new int[vals.Length];
                for (int i = 0; i < vals.Length; i++)
                    map[i] = 100 / vals[i];
                return map;
            }

            public static void TwoRoundCase(int[] dst, int[] vals)
            {
                for (int i = 0; i < vals.Length; i++)
                    dst[i] = 100 / vals[i];
            }

            public static int[] EscapesInCatchCase(int[] vals)
            {
                var map = new int[vals.Length];
                try
                {
                    for (int i = 0; i < vals.Length; i++)
                        map[i] = 100 / vals[i];
                }
                catch
                {
                    map[0] = -1;
                }
                return map;
            }

            public static void SequentialRequiredCase(int[] dst, int[] vals)
            {
                int acc = 0;
                for (int i = 0; i < vals.Length; i++)
                {
                    acc += vals[i];
                    if (acc > 10)
                        throw new InvalidOperationException();
                    dst[i] = acc;
                }
            }
        }
        """;

    private const string PatternsSource = """
        using System;
        using System.Collections.Generic;

        namespace Sample;

        public static class Patterns
        {
            public static int CountMatches(int[] values)
            {
                int count = 0;
                for (int i = 0; i < values.Length; i++)
                    if (values[i] > 3)
                        count++;
                return count;
            }

            public static int CheckedSum(int[] values)
            {
                int total = 0;
                for (int i = 0; i < values.Length; i++)
                    total = checked(total + values[i]);
                return total;
            }

            public static double MaxValue(double[] values)
            {
                double max = double.NegativeInfinity;
                for (int i = 0; i < values.Length; i++)
                {
                    double v = values[i];
                    if (v > max) max = v;
                }
                return max;
            }

            public static double NotMinMax(double[] values, double other)
            {
                double max = 0;
                for (int i = 0; i < values.Length; i++)
                {
                    double v = values[i];
                    if (v > max) max = other;
                }
                return max;
            }

            public static double FpSum(double[] values)
            {
                double sum = 0;
                for (int i = 0; i < values.Length; i++)
                    sum += values[i];
                return sum;
            }

            public static double FpDot(double[] a, double[] b)
            {
                double sum = 0;
                for (int i = 0; i < a.Length; i++)
                    sum += a[i] * b[i];
                return sum;
            }

            public static double[] FpRunningTotal(double[] values)
            {
                double total = 0;
                var result = new double[values.Length];
                for (int i = 0; i < values.Length; i++)
                {
                    total += values[i];
                    result[i] = total;
                }
                return result;
            }

            public static double FpProduct(double[] values)
            {
                double prod = 1;
                for (int i = 0; i < values.Length; i++)
                    prod *= values[i];
                return prod;
            }

            public static int[] IntPrefixSum(int[] values)
            {
                int total = 0;
                var result = new int[values.Length];
                for (int i = 0; i < values.Length; i++)
                {
                    total += values[i];
                    result[i] = total;
                }
                return result;
            }

            public static void Histogram(int[] table, int[] key)
            {
                for (int i = 0; i < key.Length; i++)
                    table[key[i]]++;
            }

            public static void DirectIncrementNotHistogram(int[] table)
            {
                for (int i = 0; i < table.Length; i++)
                    table[i]++;
            }

            public static List<int> Filter(int[] values)
            {
                var list = new List<int>();
                for (int i = 0; i < values.Length; i++)
                    if (values[i] > 0)
                        list.Add(values[i]);
                return list;
            }

            public static void NotFilter(List<int> list, int[] values)
            {
                for (int i = 0; i < values.Length; i++)
                    list[i] = values[i];
            }

            public static int FirstMatch(int[] values, int target)
            {
                for (int i = 0; i < values.Length; i++)
                    if (values[i] == target)
                        return i;
                return -1;
            }

            public static int NotPureFirstMatch(int[] dst, int[] values, int target)
            {
                for (int i = 0; i < values.Length; i++)
                {
                    dst[i] = values[i];
                    if (values[i] == target)
                        return i;
                }
                return -1;
            }

            public static void EarlyBreakWrites(int[] dst, int[] values)
            {
                for (int i = 0; i < values.Length; i++)
                {
                    if (values[i] < 0) break;
                    dst[i] = values[i];
                }
            }

            public static void EarlyBreakNoWrites(int[] values)
            {
                for (int i = 0; i < values.Length; i++)
                    if (values[i] < 0) break;
            }
        }
        """;

    private const string RewritesSource = """
        using System.Linq;
        using System.Threading.Tasks;

        namespace Sample;

        public static class Rewrites
        {
            public static int FissionPositive(int[] a, int n)
            {
                int s = 0;
                for (int i = 0; i < n; i++)
                {
                    a[i] = i * 2;
                    s += a[i];
                }
                return s;
            }

            public static int FissionNegative(int[] a, int n)
            {
                int s = 0;
                for (int i = 0; i < n; i++)
                {
                    s += i;
                    a[i] = s;
                }
                return s;
            }

            public static void FusionPositive(int n)
            {
                var a = new int[n];
                var b = new int[n];
                for (int i = 0; i < n; i++)
                    a[i] = i * 2;
                for (int i = 0; i < n; i++)
                    b[i] = a[i] + 1;
            }

            public static void FusionNegativeForwardRead(int[] a, int[] b, int n)
            {
                for (int i = 0; i < n; i++)
                    a[i] = i * 2;
                for (int i = 0; i < n - 1; i++)
                    b[i] = a[i + 1] + 1;
            }

            public static void ScratchPositive(double[] dst, int n, int k)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < k; j++)
                        scratch[j] = i + j;
                    dst[i] = scratch[0];
                }
            }

            public static double[] ScratchNegativeReadAfter(double[] dst, int n, int k)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < k; j++)
                        scratch[j] = i + j;
                    dst[i] = scratch[0];
                }
                return scratch;
            }

            public static void ScratchNegativeReadBeforeRefill(double[] dst, int n, int k)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    dst[i] = scratch[0];
                    for (int j = 0; j < k; j++)
                        scratch[j] = i + j;
                }
            }

            public static void FusionNegativeMismatchedBounds(int[] a, int[] b, int n, int m)
            {
                for (int i = 0; i < n; i++)
                    a[i] = i * 2;
                for (int i = 0; i < m; i++)
                    b[i] = a[i] + 1;
            }

            private static int s_shared;

            public static void StaticFieldWrite(int[] values)
            {
                for (int i = 0; i < values.Length; i++)
                    s_shared = values[i];
            }

            public sealed class Holder
            {
                public int Value;

                public void InstanceFieldWrite(int[] values)
                {
                    for (int i = 0; i < values.Length; i++)
                        Value = values[i];
                }
            }

            public static void ConditionalWritePositive(double[] a, double t)
            {
                for (int i = 0; i < a.Length; i++)
                    a[i] = a[i] > t ? t : a[i];
            }

            public static void ConditionalWriteNegative(double[] a, double[] b, double t)
            {
                for (int i = 0; i < a.Length; i++)
                    a[i] = a[i] > t ? t : b[i];
            }

            public static int ParallelIntentMarkers(int[] values)
            {
                Parallel.For(0, values.Length, i => values[i] *= 2);
                return values.AsParallel().Sum();
            }

            public static void OuterTempNotLiveOut(double[] dst, double[] src)
            {
                double tmp;
                for (int i = 0; i < src.Length; i++)
                {
                    tmp = src[i] * 2;
                    dst[i] = tmp;
                }
            }

            public static double OuterTempLiveOut(double[] src)
            {
                double tmp = 0;
                for (int i = 0; i < src.Length; i++)
                    tmp = src[i] * 2;
                return tmp;
            }

            public static void RefParamWrite(double[] src, ref double last)
            {
                for (int i = 0; i < src.Length; i++)
                    last = src[i];
            }
        }
        """;

    private const string ReviewBlockersSource = """
        using System;
        using System.Threading;

        namespace Sample;

        public sealed class Box
        {
            public double[] Data = [];
        }

        public static class ReviewBlockers
        {
            private static double[]? s_leaked;
            private static int[] s_arr = new int[8];
            private static int[]? s_leakedInt;

            public static void ReassignLocalToParam(double[] dst, int n)
            {
                var a = new double[n];
                a = dst;
                for (int i = 1; i < n; i++)
                    a[i] = dst[i - 1];
            }

            public static void PreLoopStaticEscape(double[] dst, int n)
            {
                var map = new double[n];
                s_leaked = map;
                for (int i = 1; i < n; i++)
                    map[i] = dst[i - 1];
            }

            public static double[] ReassignBeforeTempSwap(int n, int steps)
            {
                var now = new double[n];
                var next = new double[n];
                now = next;
                for (int t = 0; t < steps; t++)
                {
                    for (int i = 1; i < n - 1; i++)
                        next[i] = now[i - 1];
                    var old = now;
                    now = next;
                    next = old;
                }
                return now;
            }

            public static double[] AliasBeforeTupleSwap(int n, int steps)
            {
                var now = new double[n];
                var next = new double[n];
                var alias = now;
                for (int t = 0; t < steps; t++)
                {
                    for (int i = 1; i < n - 1; i++)
                        next[i] = alias[i - 1];
                    (now, next) = (next, now);
                }
                return now;
            }

            public static void CrossTypeSpanAliasing(Span<byte> dst, ReadOnlySpan<double> src)
            {
                for (int i = 0; i < dst.Length; i++)
                    dst[i] = (byte)src[i];
            }

            public static void HelperWritesViaAlias(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                    WriteViaAlias(dst, i);
            }

            private static void WriteViaAlias(int[] a, int i)
            {
                var b = a;
                b[0] = i;
            }

            public static int HelperWritesRefParam(int[] vals)
            {
                int s = 0;
                for (int i = 0; i < vals.Length; i++)
                    Inc(ref s);
                return s;
            }

            private static void Inc(ref int s) => s++;

            public static int[] HelperSpanIndexerThrows(int[] vals)
            {
                var map = new int[vals.Length];
                ReadOnlySpan<int> view = vals;
                for (int i = 0; i < vals.Length; i++)
                    map[i] = ReadSpan(vals, i);
                return map;
            }

            private static int ReadSpan(ReadOnlySpan<int> s, int i) => s[i];

            public static void HelperWritesStaticArray(int[] vals)
            {
                for (int i = 0; i < vals.Length; i++)
                    WriteStaticArr(i);
            }

            private static void WriteStaticArr(int i) => s_arr[0] = i;

            public static void MathDivRemInLoop(int[] dst, int[] vals)
            {
                for (int i = 0; i < vals.Length; i++)
                    dst[i] = Math.DivRem(100, vals[i], out _);
            }

            public static void MemoryBarrierInLoop(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                {
                    Interlocked.MemoryBarrier();
                    dst[i] = i;
                }
            }

            public static void RefLocalToArray(double[] dst)
            {
                for (int i = 1; i < dst.Length; i++)
                {
                    ref double cur = ref dst[i];
                    cur = dst[i - 1] + 1;
                }
            }

            public static double RefLocalToScalar(double[] v)
            {
                double sum = 0;
                for (int i = 0; i < v.Length; i++)
                {
                    ref double s = ref sum;
                    s += v[i];
                }
                return sum;
            }

            public static unsafe void PointerWriteInLoop(double* p, double[] a)
            {
                for (int i = 0; i < a.Length; i++)
                    *p += a[i];
            }

            public static void FieldHostedArrayWrite(Box box)
            {
                for (int i = 1; i < box.Data.Length; i++)
                    box.Data[i] = box.Data[i - 1];
            }

            public static void JaggedArrayWrite(int[][] a, int j)
            {
                for (int i = 0; i < a.Length; i++)
                    a[i][j] = 1;
            }

            public static void SpanSliceLengthNotCopied(int[] arr)
            {
                var s = arr.AsSpan(1);
                for (int i = 0; i < arr.Length; i++)
                    s[i] = 1;
            }

            public static void MutatedArrayLocalInBounds(int[] a, int[] shortArr, int[] dst)
            {
                for (int i = 0; i < a.Length; i++)
                {
                    a = shortArr;
                    dst[i] = a[i];
                }
            }

            public static void HugeStepOverflowNotInBounds(int[] arr)
            {
                for (int i = 0; i < arr.Length; i += 1_500_000_000)
                    arr[i] = 1;
            }

            public static void NonConstantStepNotAscending(int[] dst, int n, int step)
            {
                for (int i = 0; i < n; i += step)
                    dst[i] = i;
            }

            public static void SameArrayDirectWriteIndirectRead(int[] a, int[] idx)
            {
                for (int i = 0; i < a.Length; i++)
                    a[i] = a[idx[i]] + 1;
            }

            public static double MixedSumAndProduct(double[] values)
            {
                double total = 0;
                for (int i = 0; i < values.Length; i++)
                {
                    total += values[i];
                    total *= 0.9;
                }
                return total;
            }

            public static void RowMajorInclusiveBound(int[] map, int size)
            {
                for (int y = 0; y < size; y++)
                    for (int x = 0; x <= size; x++)
                        map[y * size + x] = 1;
            }

            public static void RowMajorNegativeStart(int[] map, int size)
            {
                for (int y = 0; y < size; y++)
                    for (int x = -1; x < size; x++)
                        map[y * size + x] = 1;
            }

            public static void RowMajorNonSquareUnchecked(int[] map, int h, int w, int stride)
            {
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++)
                        map[y * stride + x] = 1;
            }

            public static void PreLoopStaticEscapeException(int[] vals)
            {
                var map = new int[vals.Length];
                s_leakedInt = map;
                for (int i = 0; i < vals.Length; i++)
                    map[i] = 100 / vals[i];
            }

            public static int[] CatchReadsSpanAlias(int[] vals)
            {
                var map = new int[vals.Length];
                var view = map.AsSpan();
                try
                {
                    for (int i = 0; i < vals.Length; i++)
                        map[i] = 100 / vals[i];
                }
                catch
                {
                    view[0] = -1;
                }
                return map;
            }

            public static void TupleEscapeInLoop(int[] vals)
            {
                var map = new int[vals.Length];
                int dummy;
                for (int i = 0; i < vals.Length; i++)
                {
                    (s_leakedInt, dummy) = (map, i);
                    map[i] = 100 / vals[i] + dummy;
                }
            }

            public static void FusionNegativeWar(int[] a, int[] b, int n)
            {
                for (int i = 1; i < n; i++)
                    b[i] = a[i - 1];
                for (int i = 1; i < n; i++)
                    a[i] = i;
            }

            public static void FusionNegativeScalarDep(int[] a, int[] b, int n)
            {
                int s = 0;
                for (int i = 0; i < n; i++)
                {
                    a[i] = i;
                    s += i;
                }
                for (int i = 0; i < n; i++)
                    b[i] = a[i] + s;
            }

            public static int FissionNegativeTaintedTemp(int[] a, int n)
            {
                int s = 0;
                for (int i = 0; i < n; i++)
                {
                    var t = s;
                    a[i] = t;
                    s += i;
                }
                return s;
            }

            public static void ScratchNegativeSameLineReadBeforeWrite(double[] dst, int n, int k)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    dst[i] = scratch[0]; scratch[0] = i;
                }
            }

            public static void ScratchNegativeReadOnlyInnerLoop(double[] dst, int n, int k)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < k; j++)
                        dst[i] += scratch[j];
                    scratch[0] = 1;
                }
            }

            public static void ScratchNegativeConditionalFill(double[] dst, int n, int k, bool cond)
            {
                var scratch = new double[k];
                for (int i = 0; i < n; i++)
                {
                    if (cond)
                    {
                        for (int j = 0; j < k; j++)
                            scratch[j] = i;
                    }
                    dst[i] = scratch[0];
                }
            }

            private static int NextIdx() => 0;

            public static void ConditionalWriteNegativeSideEffectIndex(double[] a, double t)
            {
                for (int i = 0; i < a.Length; i++)
                    a[NextIdx()] = a[NextIdx()] > t ? t : a[NextIdx()];
            }

            public static void TriangularBound(double[,] r, int n)
            {
                for (int i = 0; i < n; i++)
                    for (int j = 0; j < n - i; j++)
                        r[i, j] = 1;
            }

            public static void TriangularStart(double[,] r, int n)
            {
                for (int i = 0; i < n; i++)
                    for (int j = i; j < n; j++)
                        r[i, j] = 1;
            }

            public static void InterchangeNegativeExceptionRound(double[] a, int n, int steps)
            {
                for (int t = 0; t < steps; t++)
                    for (int i = 0; i < n; i++)
                        a[i] = a[i] * 2 + t;
            }

            public static void InterchangeNegativeScalarWrite(double[] a, int steps, ref int s)
            {
                for (int t = 0; t < steps; t++)
                    for (int i = 0; i < a.Length; i++)
                    {
                        a[i] = a[i] * 2 + t;
                        s += 1;
                    }
            }

            public static void InterchangeNegativeSharedRng(double[] a, int steps, Random rng)
            {
                for (int t = 0; t < steps; t++)
                    for (int i = 0; i < a.Length; i++)
                        a[i] = a[i] + rng.Next();
            }

            private static System.Collections.Generic.List<int[]>? s_leakedList;

            public static void ReassignLocalToLocal(int n)
            {
                var b = new double[n];
                var a = new double[n];
                a = b;
                for (int i = 1; i < n; i++)
                    b[i] = a[i - 1] + 1;
            }

            public static int[] CatchReadsTernaryAlias(int[] vals, bool flag)
            {
                var map = new int[vals.Length];
                var other = new int[vals.Length];
                var view = flag ? map : other;
                try
                {
                    for (int i = 0; i < vals.Length; i++)
                        map[i] = 100 / vals[i];
                }
                catch
                {
                    view[0] = -1;
                }
                return map;
            }

            public static void CollectionExpressionEscape(int[] vals)
            {
                var map = new int[vals.Length];
                s_leakedList = [map];
                for (int i = 0; i < vals.Length; i++)
                    map[i] = 100 / vals[i];
            }

            public static void AsMemorySpanEscape(int[] vals)
            {
                var map = new int[vals.Length];
                var span = map.AsMemory().Span;
                for (int i = 0; i < vals.Length; i++)
                    map[i] = 100 / vals[i];
                span[0] = 0;
            }

            public static void HelperWritesConstantIndex(int[] dst)
            {
                for (int i = 0; i < dst.Length; i++)
                    WriteZero(dst, i);
            }

            private static void WriteZero(int[] a, int i) => a[0] = i;

            public static double ChainedRefLocals(double[] v)
            {
                double sum = 0;
                for (int i = 0; i < v.Length; i++)
                {
                    ref double r1 = ref sum;
                    ref double r2 = ref r1;
                    r2 += v[i];
                }
                return sum;
            }

            public static void FusionNegativeBothCanThrow(int[] a, int[] b, int n)
            {
                for (int i = 0; i < n; i++)
                    a[i] = i * 2;
                for (int i = 0; i < n; i++)
                    b[i] = a[i] + 1;
            }

            public static void FusionNegativeWawOffset(int n)
            {
                var a = new int[n + 2];
                for (int i = 1; i < n; i++)
                    a[i] = i;
                for (int i = 1; i < n; i++)
                    a[i - 1] = i * 2;
            }

            public static void RefLocalMutatesLength(int n)
            {
                var arr = new int[n];
                ref int rn = ref n;
                rn = 100;
                for (int i = 0; i < n; i++)
                    arr[i] = i;
            }
        }
        """;

    private static readonly string[] SwapMethods = ["RunTupleSwap", "RunTempSwap"];

    [Fact]
    public void NoiseMapCollapsesYXAndUsesOneRoundNonEscapingWrites()
    {
        const string source = """
            namespace Sample;

            public static class OpenSimplexNoise
            {
                public static double Evaluate(byte[] perm, byte[] perm2D, double x, double y)
                {
                    int xi = (int)x & 255;
                    int yi = (int)y & 255;
                    return perm[xi] + perm2D[yi];
                }
            }

            public static class Noise
            {
                public static double[] NoiseMap(byte[] perm, byte[] perm2D, int size)
                {
                    var map = new double[size * size];
                    for (int y = 0; y < size; y++)
                        for (int x = 0; x < size; x++)
                            map[y * size + x] = OpenSimplexNoise.Evaluate(perm, perm2D, x * 0.01, y * 0.01);
                    return map;
                }
            }
            """;

        var result = Analyze(source, "NoiseMap");
        var outer = Only(result.TopLevelLoops);
        var inner = Only(outer.ChildLoops);

        Assert.Equal(CudaLoopVerdict.ProvenIndependent, outer.Verdict);
        Assert.Equal(CudaLoopExecutionMode.Parallel, outer.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.None, outer.DiagnosticKind);
        Assert.Equal(["y", "x"], outer.Nesting.CollapsibleChain.ToArray());
        Assert.Equal(CudaExceptionRoundKind.OneRoundNonEscapingWrites, outer.ExceptionRound);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, inner.Verdict);
        Assert.False(result.NeedsCooperativeKernel);
    }

    [Fact]
    public void ScaleValuesProvenIndependentNoExceptionRound()
    {
        const string source = """
            namespace Sample;

            public static class Ops
            {
                public static double[] Scale(double[] values, double factor)
                {
                    var result = new double[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        result[i] = values[i] * factor;
                    return result;
                }
            }
            """;

        var loop = Only(Analyze(source, "Scale").TopLevelLoops);

        Assert.True(loop.Induction.IsCanonical);
        Assert.True(loop.Induction.HasUnitStep);
        Assert.True(loop.Induction.HasInvariantBounds);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, loop.Verdict);
        Assert.Equal(CudaLoopExecutionMode.Parallel, loop.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.None, loop.DiagnosticKind);
        Assert.Equal(CudaExceptionRoundKind.None, loop.ExceptionRound);
    }

    [Fact]
    public void CanonicalInductionVariantsForAndForEachAreRecognized()
    {
        var forResult = Analyze(VariantsSource, "ForVariants");
        Assert.Equal(3, forResult.TopLevelLoops.Length);
        Assert.True(forResult.TopLevelLoops[0].Induction.IsCanonical);
        Assert.Equal(2, forResult.TopLevelLoops[0].Induction.StepConstant);
        Assert.False(forResult.TopLevelLoops[0].Induction.HasUnitStep);
        Assert.True(forResult.TopLevelLoops[1].Induction.IsCanonical);
        Assert.Equal(CudaLoopBoundKind.GreaterThanOrEqual, forResult.TopLevelLoops[1].Induction.BoundKind);
        Assert.Equal(CudaLoopStepDirection.Descending, forResult.TopLevelLoops[1].Induction.StepDirection);
        Assert.True(forResult.TopLevelLoops[2].Induction.IsCanonical);
        Assert.Equal(CudaLoopBoundKind.LessThan, forResult.TopLevelLoops[2].Induction.BoundKind);

        var feResult = Analyze(VariantsSource, "ForEachVariants");
        Assert.Equal(6, feResult.TopLevelLoops.Length);
        Assert.Equal(CudaLoopCollectionKind.Array, feResult.TopLevelLoops[0].Induction.CollectionKind);
        Assert.Equal(CudaLoopCollectionKind.Span, feResult.TopLevelLoops[1].Induction.CollectionKind);
        Assert.Equal(CudaLoopCollectionKind.ReadOnlySpan, feResult.TopLevelLoops[2].Induction.CollectionKind);
        Assert.Equal(CudaLoopCollectionKind.List, feResult.TopLevelLoops[3].Induction.CollectionKind);
        Assert.Equal(CudaLoopCollectionKind.ReadOnlyList, feResult.TopLevelLoops[4].Induction.CollectionKind);
        Assert.Equal(CudaLoopCollectionKind.String, feResult.TopLevelLoops[5].Induction.CollectionKind);
        Assert.All(feResult.TopLevelLoops, static l => Assert.True(l.Induction.IsCanonical));
    }

    [Fact]
    public void ArrayParametersSameIndexIsSafeDifferentIndexNamesBoth()
    {
        const string source = """
            namespace Sample;

            public static class Arrays
            {
                public static void SameIndex(double[] dst, double[] src, double k)
                {
                    for (int i = 0; i < dst.Length; i++)
                        dst[i] = src[i] * k;
                }

                public static void DifferentIndex(double[] dst, double[] src, double k)
                {
                    for (int i = 1; i < dst.Length; i++)
                        dst[i] = src[i - 1] * k;
                }

                public static void DistinctValueTypes(double[] dst, int[] src, double k)
                {
                    for (int i = 1; i < dst.Length; i++)
                        dst[i] = src[i - 1] * k;
                }
            }
            """;

        var same = Only(Analyze(source, "SameIndex").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, same.Verdict);

        var diff = Only(Analyze(source, "DifferentIndex").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, diff.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven, diff.DiagnosticKind);
        Assert.Contains(diff.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.ArrayAliasDifferentIndex &&
            r.SymbolNames.Contains("dst", StringComparer.Ordinal) &&
            r.SymbolNames.Contains("src", StringComparer.Ordinal));

        var distinct = Only(Analyze(source, "DistinctValueTypes").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, distinct.Verdict);
    }

    [Fact]
    public void SpanParametersMayOverlapLocalAllocationDoesNotAlias()
    {
        const string source = """
            using System;

            namespace Sample;

            public static class Spans
            {
                public static void OverlappingDiffIndex(Span<double> dst, ReadOnlySpan<double> src)
                {
                    for (int i = 1; i < dst.Length; i++)
                        dst[i] = src[i - 1] * 2.0;
                }

                public static void OverlappingSameIndex(Span<double> dst, ReadOnlySpan<double> src)
                {
                    for (int i = 0; i < dst.Length; i++)
                        dst[i] = src[i] * 2.0;
                }

                public static double[] LocalFromSpan(ReadOnlySpan<double> src)
                {
                    var local = new double[src.Length];
                    for (int i = 0; i < src.Length; i++)
                        local[i] = src[i] * 2.0;
                    return local;
                }
            }
            """;

        var diff = Only(Analyze(source, "OverlappingDiffIndex").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, diff.Verdict);
        Assert.Contains(diff.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.SpanMayOverlap &&
            r.SymbolNames.Contains("dst", StringComparer.Ordinal) &&
            r.SymbolNames.Contains("src", StringComparer.Ordinal));

        var same = Only(Analyze(source, "OverlappingSameIndex").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, same.Verdict);
        Assert.Contains(same.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.SpanMayOverlap &&
            r.SymbolNames.Contains("dst", StringComparer.Ordinal) &&
            r.SymbolNames.Contains("src", StringComparer.Ordinal));

        var local = Only(Analyze(source, "LocalFromSpan").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, local.Verdict);
    }

    [Fact]
    public void IndirectScatterRespectsDefaultAsWrittenAndAny()
    {
        const string source = """
            namespace Sample;

            public static class ScatterOps
            {
                public static void Scatter(double[] target, int[] index, double[] values, int n)
                {
                    for (int i = 0; i < n; i++)
                        target[index[i]] = values[i];
                }
            }
            """;

        var defaultLoop = Only(Analyze(source, "Scatter").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, defaultLoop.Verdict);
        Assert.Equal(CudaLoopExecutionMode.SequentialWithFinding, defaultLoop.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven, defaultLoop.DiagnosticKind);
        Assert.Contains(defaultLoop.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.IndirectWrite &&
            r.SymbolNames.Contains("target", StringComparer.Ordinal) &&
            r.SymbolNames.Contains("index", StringComparer.Ordinal));

        var asWritten = Only(Analyze(source, "Scatter", [new("i", CudaLoopOrderKind.AsWritten)]).TopLevelLoops);
        Assert.Equal(CudaLoopExecutionMode.SequentialQuiet, asWritten.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.None, asWritten.DiagnosticKind);

        var any = Only(Analyze(source, "Scatter", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopExecutionMode.ParallelAssumed, any.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.None, any.DiagnosticKind);
    }

    [Fact]
    public void FloydWarshallDefaultVsAnyOnIJKStaysSequentialWithWait()
    {
        const string source = """
            namespace Sample;

            public static class Paths
            {
                public static void FloydWarshall(double[,] d, int n)
                {
                    for (int k = 0; k < n; k++)
                        for (int i = 0; i < n; i++)
                            for (int j = 0; j < n; j++)
                                if (d[i, k] + d[k, j] < d[i, j])
                                    d[i, j] = d[i, k] + d[k, j];
                }
            }
            """;

        var defResult = Analyze(source, "FloydWarshall");
        var kDef = Only(defResult.TopLevelLoops);
        var iDef = Only(kDef.ChildLoops);
        var jDef = Only(iDef.ChildLoops);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, kDef.Verdict);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, iDef.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven, iDef.DiagnosticKind);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, jDef.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven, jDef.DiagnosticKind);
        Assert.False(kDef.Nesting.RequiresCooperativeWait);

        var anyResult = Analyze(source, "FloydWarshall", [new("i", CudaLoopOrderKind.Any), new("j", CudaLoopOrderKind.Any)]);
        var kAny = Only(anyResult.TopLevelLoops);
        var iAny = Only(kAny.ChildLoops);
        var jAny = Only(iAny.ChildLoops);
        Assert.Equal(CudaLoopExecutionMode.SequentialWithFinding, kAny.ExecutionMode);
        Assert.Equal(CudaLoopExecutionMode.ParallelAssumed, iAny.ExecutionMode);
        Assert.Equal(CudaLoopExecutionMode.ParallelAssumed, jAny.ExecutionMode);
        Assert.Equal(["i", "j"], iAny.Nesting.CollapsibleChain.ToArray());
        Assert.True(kAny.Nesting.RequiresCooperativeWait);
        Assert.True(anyResult.NeedsCooperativeKernel);
    }

    [Fact]
    public void CarriedRecurrenceNamesVariableAndExactLineAndRejectsAnyWithCs2Cuda054()
    {
        const string source = """
            namespace Sample;

            public static class Recurrence
            {
                public static double Run(double[] values)
                {
                    double state = 0;
                    for (int i = 1; i < values.Length; i++)
                        state = state * 0.9 + values[i];
                    return state;
                }
            }
            """;

        var defLoop = Only(Analyze(source, "Run").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, defLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency, defLoop.DiagnosticKind);
        Assert.Contains(defLoop.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.ScalarReadBeforeWrite &&
            r.SymbolNames.Contains("state", StringComparer.Ordinal) &&
            r.SourceLine == 9);
        Assert.Contains("state", defLoop.DiagnosticMessage, StringComparison.Ordinal);
        Assert.Contains("9", defLoop.DiagnosticMessage, StringComparison.Ordinal);

        var anyLoop = Only(Analyze(source, "Run", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopExecutionMode.SequentialWithFinding, anyLoop.ExecutionMode);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, anyLoop.DiagnosticKind);
        Assert.Contains("state", anyLoop.DiagnosticMessage, StringComparison.Ordinal);
        Assert.Contains("9", anyLoop.DiagnosticMessage, StringComparison.Ordinal);
    }

    [Fact]
    public void SharedRandomAndLimitOrInductionMutationAreCarried()
    {
        var sharedRng = Only(Analyze(HazardsSource, "SharedRng").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, sharedRng.Verdict);
        Assert.Contains(sharedRng.Reasons, static r => r.Kind == CudaLoopReasonKind.SharedRandom && r.SymbolNames.Contains("rng", StringComparer.Ordinal));
        var sharedRngAny = Only(Analyze(HazardsSource, "SharedRng", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, sharedRngAny.DiagnosticKind);

        var localRng = Only(Analyze(HazardsSource, "LocalRng").TopLevelLoops);
        Assert.DoesNotContain(localRng.Reasons, static r => r.Kind == CudaLoopReasonKind.SharedRandom);

        var mutLimit = Only(Analyze(HazardsSource, "MutatesLimit").TopLevelLoops);
        Assert.True(mutLimit.Induction.MutatesLimit);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, mutLimit.Verdict);

        var mutInd = Only(Analyze(HazardsSource, "MutatesInduction").TopLevelLoops);
        Assert.True(mutInd.Induction.IsInductionVariableMutated);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, mutInd.Verdict);

        var mutList = Only(Analyze(HazardsSource, "MutatesForEachList").TopLevelLoops);
        Assert.True(mutList.Induction.MutatesLimit);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, mutList.Verdict);

        var badDir = Only(Analyze(HazardsSource, "InconsistentDirection").TopLevelLoops);
        Assert.False(badDir.Induction.IsCanonical);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, badDir.Verdict);
    }

    [Fact]
    public void CallsAndDuplicateLoopVariablesReportExpectedDiagnostics()
    {
        var unanalyzed = Only(Analyze(HazardsSource, "UnanalyzedCall").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, unanalyzed.Verdict);
        Assert.Contains(unanalyzed.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.UnanalyzedCall &&
            r.SymbolNames.Any(static n => n.Contains("WriteLine", StringComparison.Ordinal)));

        var pure = Only(Analyze(HazardsSource, "PureMathCall").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, pure.Verdict);

        var helper = Only(Analyze(HazardsSource, "EffectfulHelper").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, helper.Verdict);
        Assert.Contains(helper.Reasons, static r =>
            r.Kind == CudaLoopReasonKind.UnanalyzedCall &&
            r.SymbolNames.Any(static n => n.Contains("Touch", StringComparison.Ordinal)));

        var dupNoReq = Analyze(HazardsSource, "DuplicateVars");
        Assert.All(dupNoReq.TopLevelLoops, static l =>
        {
            Assert.True(l.HasDuplicateVariableName);
            Assert.False(l.HasDuplicateVariableNameConflict);
        });
        Assert.Empty(dupNoReq.DuplicateVariableNameConflicts);

        var dupWithReq = Analyze(HazardsSource, "DuplicateVars", [new("i", CudaLoopOrderKind.Any)]);
        Only(dupWithReq.DuplicateVariableNameConflicts);
        Assert.All(dupWithReq.TopLevelLoops, static l =>
        {
            Assert.True(l.HasDuplicateVariableNameConflict);
            Assert.Equal(CudaLoopDiagnosticKind.DuplicateLoopVariableConflict, l.DiagnosticKind);
        });
    }

    [Fact]
    public void ControlFlowExitsBreakReturnGotoAreCarriedContinueAndInnerBreakAreSafe()
    {
        var cont = Only(Analyze(ControlFlowSource, "ContinueOnly").TopLevelLoops);
        Assert.True(cont.HasContinue);
        Assert.False(cont.HasBreak);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, cont.Verdict);

        var sw = Only(Analyze(ControlFlowSource, "InnerSwitchBreak").TopLevelLoops);
        Assert.False(sw.HasBreak);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, sw.Verdict);

        var gt = Only(Analyze(ControlFlowSource, "OuterGoto").TopLevelLoops);
        Assert.True(gt.HasGoto);
        Assert.True(gt.HasGotoOutOfLoop);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, gt.Verdict);

        var innerBreak = Only(Analyze(ControlFlowSource, "InnerLoopBreak").TopLevelLoops);
        Assert.False(innerBreak.HasBreak);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, innerBreak.Verdict);

        var lambdaRet = Only(Analyze(ControlFlowSource, "NestedLambdaReturn").TopLevelLoops);
        Assert.False(lambdaRet.HasReturn);
    }

    [Fact]
    public void MatmulCollapsesIJAndSuppressesCs2Cuda062OnInnerK()
    {
        const string source = """
            namespace Sample;

            public static class Matrix
            {
                public static double[,] Multiply(double[,] a, double[,] b, int n)
                {
                    var r = new double[n, n];
                    for (int i = 0; i < n; i++)
                        for (int j = 0; j < n; j++)
                        {
                            double sum = 0;
                            for (int k = 0; k < n; k++)
                                sum += a[i, k] * b[k, j];
                            r[i, j] = sum;
                        }
                    return r;
                }
            }
            """;

        var result = Analyze(source, "Multiply");
        var iLoop = Only(result.TopLevelLoops);
        var jLoop = Only(iLoop.ChildLoops);
        var kLoop = Only(jLoop.ChildLoops);

        Assert.Equal(CudaLoopVerdict.ProvenIndependent, iLoop.Verdict);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, jLoop.Verdict);
        Assert.Equal(["i", "j"], iLoop.Nesting.CollapsibleChain.ToArray());

        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, kLoop.Verdict);
        Assert.True(kLoop.Nesting.IsInsideParallelOuterLoop);
        Assert.Equal(CudaLoopDiagnosticKind.None, kLoop.DiagnosticKind);
        var dot = Only(kLoop.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FloatingPointDotProduct);
        Assert.False(dot.ShouldEmitCs2Cuda062);
    }

    [Fact]
    public void StencilSwapAndInterchangeHint()
    {
        foreach (var methodName in SwapMethods)
        {
            var result = Analyze(StencilSource, methodName);
            var tLoop = Only(result.TopLevelLoops);
            var iLoop = Only(tLoop.ChildLoops);
            Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, tLoop.Verdict);
            Assert.True(
                iLoop.Verdict == CudaLoopVerdict.ProvenIndependent,
                $"{methodName}: verdict={iLoop.Verdict}, reasons={string.Join(" | ", iLoop.Reasons.Select(static r => $"{r.Kind}:{r.Message}"))}");
            Assert.Equal(CudaLoopExecutionMode.Parallel, iLoop.ExecutionMode);
            Assert.True(tLoop.Nesting.RequiresCooperativeWait);
            Assert.True(result.NeedsCooperativeKernel);
            Assert.Null(tLoop.Nesting.InterchangeHint);
        }

        var inter = Analyze(StencilSource, "Interchangeable");
        var outer = Only(inter.TopLevelLoops);
        Assert.NotNull(outer.Nesting.InterchangeHint);
        Assert.True(outer.Nesting.InterchangeHint.CanInterchangeWithChild);
        Assert.True(outer.Nesting.InterchangeHint.InterchangeReducesWaits);
        Assert.Equal("i", outer.Nesting.InterchangeHint.SuggestedOuterVariable);
        Assert.Equal("t", outer.Nesting.InterchangeHint.SuggestedInnerVariable);
    }

    [Fact]
    public void ExceptionRoundClassificationsAllFiveCategories()
    {
        Assert.Equal(CudaExceptionRoundKind.None, Only(Analyze(ExceptionsSource, "NoneCase").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaExceptionRoundKind.LimitComputable, Only(Analyze(ExceptionsSource, "LimitComputableCase").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ExceptionsSource, "OneRoundCase").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaExceptionRoundKind.TwoRoundDataDependent, Only(Analyze(ExceptionsSource, "TwoRoundCase").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaExceptionRoundKind.TwoRoundDataDependent, Only(Analyze(ExceptionsSource, "EscapesInCatchCase").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaExceptionRoundKind.SequentialRequired, Only(Analyze(ExceptionsSource, "SequentialRequiredCase").TopLevelLoops).ExceptionRound);
    }

    [Fact]
    public void IntegerAndFloatingPointPatternsPositiveAndNegativePairs()
    {
        var count = Only(Analyze(PatternsSource, "CountMatches").TopLevelLoops);
        Assert.Contains(count.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CountOrUncheckedIntegerSum);
        Assert.DoesNotContain(count.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CheckedIntegerSum);

        var checkedSum = Only(Analyze(PatternsSource, "CheckedSum").TopLevelLoops);
        Assert.Contains(checkedSum.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CheckedIntegerSum);
        Assert.DoesNotContain(checkedSum.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CountOrUncheckedIntegerSum);

        var max = Only(Analyze(PatternsSource, "MaxValue").TopLevelLoops);
        Assert.Contains(max.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.MinMaxReduction);
        var notMax = Only(Analyze(PatternsSource, "NotMinMax").TopLevelLoops);
        Assert.DoesNotContain(notMax.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.MinMaxReduction);

        var fpSum = Only(Analyze(PatternsSource, "FpSum").TopLevelLoops);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda062FloatingPointSumOrder, fpSum.DiagnosticKind);
        Assert.Contains(fpSum.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FloatingPointSum && p.ShouldEmitCs2Cuda062);
        Assert.Equal(CudaLoopDiagnosticKind.None, Only(Analyze(PatternsSource, "FpSum", [new("i", CudaLoopOrderKind.AsWritten)]).TopLevelLoops).DiagnosticKind);
        var fpSumAny = Only(Analyze(PatternsSource, "FpSum", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.True(fpSumAny.AllowsFreeOrderFloatingPointSum);
        Assert.Equal(CudaLoopExecutionMode.ParallelAssumed, fpSumAny.ExecutionMode);

        Assert.Contains(Only(Analyze(PatternsSource, "FpDot").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FloatingPointDotProduct && p.ShouldEmitCs2Cuda062);
        Assert.Contains(Only(Analyze(PatternsSource, "FpRunningTotal").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FloatingPointRunningTotal && p.ShouldEmitCs2Cuda062);

        var fpProd = Only(Analyze(PatternsSource, "FpProduct").TopLevelLoops);
        Assert.Contains(fpProd.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FloatingPointProduct && !p.ShouldEmitCs2Cuda062);
        Assert.NotEqual(CudaLoopDiagnosticKind.Cs2Cuda062FloatingPointSumOrder, fpProd.DiagnosticKind);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, Only(Analyze(PatternsSource, "FpProduct", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops).DiagnosticKind);
    }

    [Fact]
    public void PrefixHistogramFilterSearchBreakPatternsPositiveAndNegativePairs()
    {
        var intPrefix = Only(Analyze(PatternsSource, "IntPrefixSum").TopLevelLoops);
        Assert.Contains(intPrefix.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.IntegerPrefixSum);
        Assert.DoesNotContain(intPrefix.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CountOrUncheckedIntegerSum);

        var hist = Only(Analyze(PatternsSource, "Histogram").TopLevelLoops);
        Assert.Contains(hist.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.Histogram);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, hist.Verdict);
        var notHist = Only(Analyze(PatternsSource, "DirectIncrementNotHistogram").TopLevelLoops);
        Assert.DoesNotContain(notHist.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.Histogram);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, notHist.Verdict);

        Assert.Contains(Only(Analyze(PatternsSource, "Filter").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FilterToList);
        Assert.DoesNotContain(Only(Analyze(PatternsSource, "NotFilter").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FilterToList);

        var search = Only(Analyze(PatternsSource, "FirstMatch").TopLevelLoops);
        Assert.Contains(search.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FirstMatchSearch);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, search.Verdict);
        Assert.DoesNotContain(Only(Analyze(PatternsSource, "NotPureFirstMatch").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.FirstMatchSearch);

        Assert.Contains(Only(Analyze(PatternsSource, "EarlyBreakWrites").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.EarlyExitBreakWithWrites);
        Assert.DoesNotContain(Only(Analyze(PatternsSource, "EarlyBreakNoWrites").TopLevelLoops).KnownPatterns, static p => p.Kind == CudaKnownPatternKind.EarlyExitBreakWithWrites);
    }

    [Fact]
    public void RewritesAndParallelIntentsPositiveAndNegativePairs()
    {
        Assert.Contains(Only(Analyze(RewritesSource, "FissionPositive").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFission);
        Assert.DoesNotContain(Only(Analyze(RewritesSource, "FissionNegative").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFission);

        Assert.Contains(Analyze(RewritesSource, "FusionPositive").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Analyze(RewritesSource, "FusionNegativeForwardRead").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Analyze(RewritesSource, "FusionNegativeMismatchedBounds").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);

        Assert.Contains(Only(Analyze(RewritesSource, "ScratchPositive").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);
        Assert.DoesNotContain(Only(Analyze(RewritesSource, "ScratchNegativeReadAfter").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);
        Assert.DoesNotContain(Only(Analyze(RewritesSource, "ScratchNegativeReadBeforeRefill").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);

        Assert.Contains(Only(Analyze(RewritesSource, "ConditionalWritePositive").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ConditionalWrite);
        Assert.DoesNotContain(Only(Analyze(RewritesSource, "ConditionalWriteNegative").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ConditionalWrite);

        var intents = Analyze(RewritesSource, "ParallelIntentMarkers").ParallelIntents;
        Assert.Contains(intents, static p => p.Kind == CudaParallelIntentKind.ParallelFor);
        Assert.Contains(intents, static p => p.Kind == CudaParallelIntentKind.Plinq);

        Assert.Equal(CudaLoopVerdict.ProvenIndependent, Only(Analyze(RewritesSource, "OuterTempNotLiveOut").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(RewritesSource, "OuterTempLiveOut").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(RewritesSource, "RefParamWrite").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(RewritesSource, "StaticFieldWrite").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(RewritesSource, "InstanceFieldWrite").TopLevelLoops).Verdict);
    }


    [Fact]
    public void Blocker1OriginTrackerCounterexamples()
    {
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "ReassignLocalToParam").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "PreLoopStaticEscape").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Only(Analyze(ReviewBlockersSource, "ReassignBeforeTempSwap").TopLevelLoops).ChildLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Only(Analyze(ReviewBlockersSource, "AliasBeforeTupleSwap").TopLevelLoops).ChildLoops).Verdict);
        var crossSpan = Only(Analyze(ReviewBlockersSource, "CrossTypeSpanAliasing").TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, crossSpan.Verdict);
        Assert.Contains(crossSpan.Reasons, static r => r.Kind == CudaLoopReasonKind.SpanMayOverlap);
    }

    [Fact]
    public void Blocker2HelperInspectorCounterexamples()
    {
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "HelperWritesViaAlias").TopLevelLoops).Verdict);
        var incAny = Only(Analyze(ReviewBlockersSource, "HelperWritesRefParam", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, incAny.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, incAny.DiagnosticKind);
        Assert.Equal(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "HelperSpanIndexerThrows").TopLevelLoops).ExceptionRound);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(ReviewBlockersSource, "HelperWritesStaticArray").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaExceptionRoundKind.None, Only(Analyze(ReviewBlockersSource, "MathDivRemInLoop").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "MemoryBarrierInLoop").TopLevelLoops).Verdict);
    }

    [Fact]
    public void Blocker3RefPointerJaggedBoundsCounterexamples()
    {
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "RefLocalToArray").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(ReviewBlockersSource, "RefLocalToScalar").TopLevelLoops).Verdict);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(ReviewBlockersSource, "PointerWriteInLoop").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "FieldHostedArrayWrite").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "JaggedArrayWrite").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaExceptionRoundKind.None, Only(Analyze(ReviewBlockersSource, "SpanSliceLengthNotCopied").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.None, Only(Analyze(ReviewBlockersSource, "MutatedArrayLocalInBounds").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.None, Only(Analyze(ReviewBlockersSource, "HugeStepOverflowNotInBounds").TopLevelLoops).ExceptionRound);
        Assert.False(Only(Analyze(ReviewBlockersSource, "NonConstantStepNotAscending").TopLevelLoops).Induction.IsCanonical);
    }

    [Fact]
    public void Blocker4DependenceAndRowMajorCounterexamples()
    {
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(ReviewBlockersSource, "SameArrayDirectWriteIndirectRead").TopLevelLoops).Verdict);
        var mixedAny = Only(Analyze(ReviewBlockersSource, "MixedSumAndProduct", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, mixedAny.DiagnosticKind);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "RowMajorInclusiveBound").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "RowMajorNegativeStart").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "RowMajorNonSquareUnchecked").TopLevelLoops).Verdict);
    }

    [Fact]
    public void Blocker5ExceptionEscapeCounterexamples()
    {
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "PreLoopStaticEscapeException").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "CatchReadsSpanAlias").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "TupleEscapeInLoop").TopLevelLoops).ExceptionRound);
    }

    [Fact]
    public void Blocker6PatternRewriteCounterexamples()
    {
        Assert.DoesNotContain(Analyze(ReviewBlockersSource, "FusionNegativeWar").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Analyze(ReviewBlockersSource, "FusionNegativeScalarDep").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Only(Analyze(ReviewBlockersSource, "FissionNegativeTaintedTemp").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFission);
        Assert.DoesNotContain(Only(Analyze(ReviewBlockersSource, "ScratchNegativeSameLineReadBeforeWrite").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);
        Assert.DoesNotContain(Only(Analyze(ReviewBlockersSource, "ScratchNegativeReadOnlyInnerLoop").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);
        Assert.DoesNotContain(Only(Analyze(ReviewBlockersSource, "ScratchNegativeConditionalFill").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ScratchPrivatization);
        Assert.DoesNotContain(Only(Analyze(ReviewBlockersSource, "ConditionalWriteNegativeSideEffectIndex").TopLevelLoops).Rewrites, static r => r.Kind == CudaLoopRewriteKind.ConditionalWrite);
    }

    [Fact]
    public void Blockers7And8NestingAndInterchangeCounterexamples()
    {
        Assert.DoesNotContain("j", Only(Analyze(ReviewBlockersSource, "TriangularBound").TopLevelLoops).Nesting.CollapsibleChain, StringComparer.Ordinal);
        Assert.DoesNotContain("j", Only(Analyze(ReviewBlockersSource, "TriangularStart").TopLevelLoops).Nesting.CollapsibleChain, StringComparer.Ordinal);
        Assert.Null(Only(Analyze(ReviewBlockersSource, "InterchangeNegativeExceptionRound").TopLevelLoops).Nesting.InterchangeHint);
        Assert.Null(Only(Analyze(ReviewBlockersSource, "InterchangeNegativeScalarWrite").TopLevelLoops).Nesting.InterchangeHint);
        Assert.Null(Only(Analyze(ReviewBlockersSource, "InterchangeNegativeSharedRng").TopLevelLoops).Nesting.InterchangeHint);
    }

    [Fact]
    public void ReReviewBlocker1OriginAndEscapeCounterexamples()
    {
        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, Only(Analyze(ReviewBlockersSource, "ReassignLocalToLocal").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "CatchReadsTernaryAlias").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "CollectionExpressionEscape").TopLevelLoops).ExceptionRound);
        Assert.NotEqual(CudaExceptionRoundKind.OneRoundNonEscapingWrites, Only(Analyze(ReviewBlockersSource, "AsMemorySpanEscape").TopLevelLoops).ExceptionRound);
    }

    [Fact]
    public void ReReviewBlocker2HelperNonInjectiveCounterexample()
    {
        var writeZeroAny = Only(Analyze(ReviewBlockersSource, "HelperWritesConstantIndex", [new("i", CudaLoopOrderKind.Any)]).TopLevelLoops);
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, writeZeroAny.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict, writeZeroAny.DiagnosticKind);
    }

    [Fact]
    public void ReReviewBlocker3ChainedRefLocalsCounterexample()
    {
        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, Only(Analyze(ReviewBlockersSource, "ChainedRefLocals").TopLevelLoops).Verdict);
        Assert.NotEqual(CudaExceptionRoundKind.None, Only(Analyze(ReviewBlockersSource, "RefLocalMutatesLength").TopLevelLoops).ExceptionRound);
    }

    [Fact]
    public void ReReviewBlocker4FusionWarWawAndExceptionCounterexamples()
    {
        Assert.DoesNotContain(Analyze(ReviewBlockersSource, "FusionNegativeWar").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Analyze(ReviewBlockersSource, "FusionNegativeWawOffset").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
        Assert.DoesNotContain(Analyze(ReviewBlockersSource, "FusionNegativeBothCanThrow").CrossLoopRewrites, static r => r.Kind == CudaLoopRewriteKind.LoopFusion);
    }

    private static T Only<T>(ImmutableArray<T> items)
    {
        if (items.Length != 1)
            Assert.Fail($"Expected exactly 1 item, found {items.Length}.");
        return items[0];
    }

    private static T Only<T>(ImmutableArray<T> items, Func<T, bool> predicate)
    {
        var matches = items.Where(predicate).ToArray();
        if (matches.Length != 1)
            Assert.Fail($"Expected exactly 1 matching item, found {matches.Length}.");
        return matches[0];
    }

    private static CudaLoopAnalysisResult Analyze(
        string source,
        string methodName,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests = null)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var errors = compilation.GetDiagnostics()
            .Where(static d => d.Severity == DiagnosticSeverity.Error)
            .ToArray();
        Assert.Empty(errors);

        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree);
        var methodSyntax = tree.GetRoot()
            .DescendantNodes()
            .OfType<MethodDeclarationSyntax>()
            .First(m => string.Equals(m.Identifier.ValueText, methodName, StringComparison.Ordinal));
        var methodSymbol = model.GetDeclaredSymbol(methodSyntax);
        Assert.NotNull(methodSymbol);
        return CudaLoopAnalyzer.AnalyzeMethod(methodSymbol, model, orderRequests);
    }
}
