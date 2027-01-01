using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodLinqYieldTests
{
    private const string YieldBasicSource = """
        using System.Collections.Generic;
        public static class Sample
        {
            private static IEnumerable<int> Odds(int limit)
            {
                for (int i = 0; i < limit; i++)
                {
                    if (i > 10) yield break;
                    if ((i & 1) == 0) continue;
                    yield return i;
                }
            }

            public static int SumOdds(int n)
            {
                int total = 0;
                foreach (var item in Odds(n))
                {
                    if (item == 3) continue;
                    if (item == 7) break;
                    total += item;
                }
                return total;
            }
        }
        """;

    private const string YieldNestedSource = """
        using System.Collections.Generic;
        public static class Sample
        {
            private static IEnumerable<int> Inner(int n)
            {
                for (int i = 0; i < n; i++)
                    yield return i;
            }

            private static IEnumerable<int> Outer(int n)
            {
                foreach (var x in Inner(n))
                {
                    if (x == 4) break;
                    yield return x * 2;
                }
            }

            public static int Run(int n)
            {
                int total = 0;
                foreach (var v in Outer(n))
                {
                    for (int k = 0; k < v; k++)
                    {
                        if (k == 1) continue;
                        if (k == 3) break;
                        total += k;
                    }
                    if (total > 20) break;
                }
                return total;
            }
        }
        """;

    private const string YieldEscapeSource = """
        using System.Collections.Generic;
        using Supprocom.CSharp2CUDA;
        public static class Sample
        {
            private static IEnumerable<int> Gen(int n)
            {
                for (int i = 0; i < n; i++) yield return i;
            }

            private static IEnumerable<int> Rec(int n)
            {
                if (n <= 0) yield break;
                foreach (var x in Rec(n - 1)) yield return x;
                yield return n;
            }

            [TranspileToCUDA]
            public static IEnumerable<int> BadEntry(int n)
            {
                yield return n;
            }

            public static int StoredLocal(int n)
            {
                var seq = Gen(n);
                int s = 0;
                foreach (var x in seq) s += x;
                return s;
            }

            public static int CallRecursive(int n)
            {
                int s = 0;
                foreach (var x in Rec(n)) s += x;
                return s;
            }
        }
        """;

    [Fact]
    public void LinqWhereSelectSumIntDecomposesAndFusesWithCheckedOverflow()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static int Compute(int[] values) =>
                    values.Where(v => v > 3).Select(v => v * 2).Sum();
            }
            """;

        var (ctx, model, method, inv) = PrepareSingleLinqCall(source, "Compute");
        Assert.True(MarkedLinqLowerer.TryDecomposeChain(inv, method, model, ctx, out var plan, out var refused));
        Assert.False(refused);
        Assert.NotNull(plan);
        Assert.Equal(MarkedLinqLowerer.LinqSourceKind.Sequence, plan.Source.Kind);
        Assert.Equal(2, plan.Stages.Length);
        Assert.Equal(MarkedLinqLowerer.LinqStageKind.Where, plan.Stages[0].Kind);
        Assert.Equal(MarkedLinqLowerer.LinqStageKind.Select, plan.Stages[1].Kind);
        Assert.Equal(MarkedLinqLowerer.LinqTerminalKind.Sum, plan.Terminal.Kind);

        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv, method, model, ctx, sb, "    ", out var res));
        Assert.NotNull(res);
        Assert.True(res.UsesCheckedIntHelpers);
        Assert.True(res.UsesError);
        var cuda = sb.ToString();
        Assert.Contains("if (values == nullptr)", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_checked(", cuda, StringComparison.Ordinal);
        Assert.Contains(ctx.Errors, static e => string.Equals(e.ExceptionName, "OverflowException", StringComparison.Ordinal));
        Assert.Contains(ctx.Errors, static e => string.Equals(e.ExceptionName, "ArgumentNullException", StringComparison.Ordinal));
    }

    [Fact]
    public void LinqSumLongUsesCheckedInt64HelperAndCheckedArithHelpersDefineBoth()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static long Compute(long[] values) => values.Sum();
            }
            """;

        var (ctx, model, method, inv) = PrepareSingleLinqCall(source, "Compute");
        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv, method, model, ctx, sb, "    ", out var res));
        Assert.NotNull(res);
        Assert.True(res.UsesCheckedIntHelpers);
        var cuda = sb.ToString();
        Assert.Contains("long long c2c_sum_0 = 0LL;", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_add_checked(", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_checked", MarkedLinqLowerer.CheckedArithHelpers, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_add_checked", MarkedLinqLowerer.CheckedArithHelpers, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_throw(error, ov_code);", MarkedLinqLowerer.CheckedArithHelpers, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqFloatAndDoubleSumAndAveragePreserveExactOrderAndEmptyCheck()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static double SumDouble(double[] values) => values.Sum();
                public static double AvgDouble(double[] values) => values.Average();
                public static float AvgFloat(float[] values) => values.Average();
            }
            """;

        var (ctx1, model1, method1, inv1) = PrepareSingleLinqCall(source, "SumDouble");
        Assert.True(MarkedLinqLowerer.TryDecomposeChain(inv1, method1, model1, ctx1, out var plan1, out _));
        Assert.NotNull(plan1);
        Assert.True(MarkedLinqLowerer.CanHandOffToExactSum(plan1));
        var sb1 = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv1, method1, model1, ctx1, sb1, "    ", out var res1));
        Assert.NotNull(res1);
        Assert.True(res1.UsesExactFloatOrder);
        Assert.Contains("__dadd_rn(", sb1.ToString(), StringComparison.Ordinal);

        var avgDoubleCuda = LowerSingleCall(source, "AvgDouble", out var ctx2);
        Assert.Contains("__dadd_rn(", avgDoubleCuda, StringComparison.Ordinal);
        Assert.Contains("__ddiv_rn(", avgDoubleCuda, StringComparison.Ordinal);
        Assert.Contains("== 0LL)", avgDoubleCuda, StringComparison.Ordinal);
        Assert.Contains(ctx2.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));

        var avgFloatCuda = LowerSingleCall(source, "AvgFloat", out _);
        Assert.Contains("(double)(", avgFloatCuda, StringComparison.Ordinal);
        Assert.Contains("(float)__ddiv_rn(", avgFloatCuda, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqEnumerableRangeWithSkipTakeAndFilterFusesIntoSingleLoop()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static int Compute(int start, int count) =>
                    Enumerable.Range(start, count).Where(x => x > 0).Skip(2).Take(5).Sum();
            }
            """;

        var (ctx, model, method, inv) = PrepareSingleLinqCall(source, "Compute");
        Assert.True(MarkedLinqLowerer.TryDecomposeChain(inv, method, model, ctx, out var plan, out var refused));
        Assert.False(refused);
        Assert.NotNull(plan);
        Assert.Equal(MarkedLinqLowerer.LinqSourceKind.Range, plan.Source.Kind);
        Assert.Equal(3, plan.Stages.Length);

        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv, method, model, ctx, sb, "    ", out _));
        var cuda = sb.ToString();
        Assert.Contains("2147483647LL", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_skip_limit_", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_take_limit_", cuda, StringComparison.Ordinal);
        Assert.Contains("continue;", cuda, StringComparison.Ordinal);
        Assert.Contains("break;", cuda, StringComparison.Ordinal);
        Assert.Contains(ctx.Errors, static e => string.Equals(e.ExceptionName, "ArgumentOutOfRangeException", StringComparison.Ordinal));
    }

    [Fact]
    public void LinqAnyAllFirstLastAndLongCountEmitExactSemantics()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static bool HasPos(int[] v) => v.Any(x => x > 0);
                public static bool AllPos(int[] v) => v.All(x => x > 0);
                public static int FirstPos(int[] v) => v.First(x => x > 0);
                public static int FirstOrDef(int[] v) => v.FirstOrDefault(x => x > 0, -1);
                public static int LastPos(int[] v) => v.Last(x => x > 0);
                public static long CountPos(int[] v) => v.LongCount(x => x > 0);
            }
            """;

        Assert.Contains("c2c_any_0 = true; break;", LowerSingleCall(source, "HasPos", out _), StringComparison.Ordinal);
        Assert.Contains("c2c_all_0 = false; break;", LowerSingleCall(source, "AllPos", out _), StringComparison.Ordinal);

        var firstCuda = LowerSingleCall(source, "FirstPos", out var firstCtx);
        Assert.Contains("= true; break;", firstCuda, StringComparison.Ordinal);
        Assert.Contains(firstCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));

        var firstDefCuda = LowerSingleCall(source, "FirstOrDef", out var firstDefCtx);
        Assert.Contains("= -1;", firstDefCuda, StringComparison.Ordinal);
        Assert.DoesNotContain(firstDefCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));

        var lastCuda = LowerSingleCall(source, "LastPos", out var lastCtx);
        Assert.DoesNotContain("break;", lastCuda, StringComparison.Ordinal);
        Assert.Contains(lastCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));
        Assert.Contains("csharp2cuda_i64_add_checked(", LowerSingleCall(source, "CountPos", out _), StringComparison.Ordinal);
    }

    [Fact]
    public void LinqMinMaxAndAggregateEmitExactEmptyChecksAndNanRules()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static double MinVal(double[] v) => v.Min();
                public static double MaxVal(double[] v) => v.Max();
                public static int AggSeed(int[] v) => v.Aggregate(1, (acc, x) => acc * x);
                public static int AggUnseeded(int[] v) => v.Aggregate((acc, x) => acc + x);
            }
            """;

        var minCuda = LowerSingleCall(source, "MinVal", out var minCtx);
        Assert.Contains("isnan(", minCuda, StringComparison.Ordinal);
        Assert.Contains(minCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));
        Assert.Contains("isnan(", LowerSingleCall(source, "MaxVal", out _), StringComparison.Ordinal);

        var aggSeedCuda = LowerSingleCall(source, "AggSeed", out var aggSeedCtx);
        Assert.Contains("int c2c_agg_0 = 1;", aggSeedCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", aggSeedCuda, StringComparison.Ordinal);
        Assert.DoesNotContain(aggSeedCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));

        var aggUnseededCuda = LowerSingleCall(source, "AggUnseeded", out var aggUnseededCtx);
        Assert.Contains("if (!c2c_has_", aggUnseededCuda, StringComparison.Ordinal);
        Assert.Contains(aggUnseededCtx.Errors, static e => string.Equals(e.ExceptionName, "InvalidOperationException", StringComparison.Ordinal));
    }

    [Fact]
    public void LinqToArrayAndToListAllocateInMemoryArenaWithOomCheck()
    {
        const string source = """
            using System.Collections.Generic;
            using System.Linq;
            public static class Sample
            {
                public static int[] MaterializeArr(int[] v) => v.Where(x => x > 0).ToArray();
                public static List<int> MaterializeList(int[] v) => v.Where(x => x > 0).ToList();
            }
            """;

        var arrCuda = LowerSingleCall(source, "MaterializeArr", out var arrCtx);
        Assert.True(arrCtx.UsesMemoryArena);
        Assert.True(arrCtx.UsesListHelper);
        Assert.Contains("csharp2cuda_list<int>", arrCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_add(", arrCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<int>(", arrCuda, StringComparison.Ordinal);
        Assert.Contains(arrCtx.Errors, static e => string.Equals(e.ExceptionName, "OutOfMemoryException", StringComparison.Ordinal));

        var listCuda = LowerSingleCall(source, "MaterializeList", out var listCtx);
        Assert.True(listCtx.UsesMemoryArena);
        Assert.True(listCtx.UsesListHelper);
        Assert.Contains("csharp2cuda_list<int>", listCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_add(", listCuda, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqReverseZipAndSelectManyLowerCleanly()
    {
        const string source = """
            using System.Collections.Generic;
            using System.Linq;
            public static class Sample
            {
                public static int DirectRev(IReadOnlyList<int> v) => v.Reverse().First();
                public static int FilteredRev(int[] v) => v.Where(x => x > 0).Reverse().First();
                public static int DotZip(int[] a, int[] b) => a.Zip(b, (x, y) => x * y).Sum();
                public static int FlatTake(int[] v) => v.SelectMany(x => Enumerable.Range(0, x)).Take(4).Sum();
            }
            """;

        var directRevCuda = LowerSingleCall(source, "DirectRev", out var directRevCtx);
        Assert.False(directRevCtx.UsesMemoryArena);
        Assert.Contains("v_length - 1;", directRevCuda, StringComparison.Ordinal);

        var filteredRevCuda = LowerSingleCall(source, "FilteredRev", out var filteredRevCtx);
        Assert.True(filteredRevCtx.UsesMemoryArena);
        Assert.Contains(".count - 1;", filteredRevCuda, StringComparison.Ordinal);

        var zipCuda = LowerSingleCall(source, "DotZip", out _);
        Assert.Contains("c2c_zip_i_", zipCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", zipCuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_checked(", zipCuda, StringComparison.Ordinal);

        var smCuda = LowerSingleCall(source, "FlatTake", out _);
        Assert.Contains("goto c2c_linq_end_", smCuda, StringComparison.Ordinal);
        Assert.Contains("c2c_linq_end_", smCuda, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("values.Distinct().Count()")]
    [InlineData("values.GroupBy(v => v).Count()")]
    [InlineData("values.Join(other, a => a, b => b, (a, b) => a + b).Sum()")]
    [InlineData("values.GroupJoin(other, a => a, b => b, (a, bs) => a).Sum()")]
    [InlineData("values.ToDictionary(v => v).Count")]
    [InlineData("values.ToHashSet().Count")]
    [InlineData("values.Union(other).Sum()")]
    [InlineData("values.Intersect(other).Sum()")]
    [InlineData("values.Except(other).Sum()")]
    public void LinqSetAndDictionaryOperatorsAreRefusedWithCS2CUDA061(string expression)
    {
        var source =
            "using System.Linq;\n" +
            "public static class Sample\n" +
            "{\n" +
            "    public static int Run(int[] values, int[] other) => " + expression + ";\n" +
            "}\n";

        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(source));
        var compilation = reading.Compilation;
        AssertNoCSharpErrors(compilation);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
        var methodSyntax = FindMethod(tree, "Run");
        var methodSym = FindMethodSymbol(model, methodSyntax);
        var diagBuilder = ImmutableArray.CreateBuilder<Diagnostic>();
        var ctx = new MarkedContext(reading, new CudaTranspilationOptions(), diagBuilder);

        var outermostInv = FindOutermostLinqInvocation(methodSyntax, model);
        Assert.NotNull(outermostInv);
        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(outermostInv, methodSym, model, ctx, sb, "    ", out _));
        Assert.Contains(diagBuilder, static d => string.Equals(d.Id, CudaDiagnostics.NoTranslation.Id, StringComparison.Ordinal));
    }

    [Fact]
    public void LinqForEachOverDeferredChainEmitsFusedLoopWithConsumerBody()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static int Compute(int[] values)
                {
                    int total = 0;
                    foreach (var x in values.Where(v => v > 0).Select(v => v * 2))
                        total += x;
                    return total;
                }
            }
            """;

        var (ctx, model, methodSym, feStmt) = PrepareSingleForEach(source, "Compute");
        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqForEach(feStmt, methodSym, model, ctx, sb, "    "));
        var cuda = sb.ToString();
        Assert.Contains("for (int ", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(total,", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void YieldInlinerInlinesYieldReturnYieldBreakAndBreakContinueMapping()
    {
        var (ctx, model, methodSym, feStmt) = PrepareSingleForEach(YieldBasicSource, "SumOdds");
        Assert.True(MarkedYieldInliner.IsYieldIteratorMethod(FindMethod(model.SyntaxTree, "Odds")));

        var sb = new StringBuilder();
        Assert.True(MarkedYieldInliner.TryInlineForEach(feStmt, methodSym, model, ctx, sb, "    "));
        Assert.Empty(ctx.Diagnostics);
        var cuda = sb.ToString();
        Assert.Contains("int c2c_arg_limit_", cuda, StringComparison.Ordinal);
        Assert.Contains("for (int c2c_it_i_", cuda, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_cont_", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_yield_cont_", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_yield_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add(total,", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void YieldInlinerPreservesNestedLoopBreakContinueAndInlinesNestedIterators()
    {
        var (ctx, model, methodSym, feStmt) = PrepareSingleForEach(YieldNestedSource, "Run");
        var sb = new StringBuilder();
        Assert.True(MarkedYieldInliner.TryInlineForEach(feStmt, methodSym, model, ctx, sb, "    "));
        Assert.Empty(ctx.Diagnostics);
        var cuda = sb.ToString();
        Assert.Contains("continue;", cuda, StringComparison.Ordinal);
        Assert.Contains("break;", cuda, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_mul(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void LinqOverYieldIteratorFusesWithoutIntermediateAllocation()
    {
        const string source = """
            using System.Collections.Generic;
            using System.Linq;
            public static class Sample
            {
                private static IEnumerable<int> Gen(int n)
                {
                    for (int i = 0; i < n; i++)
                        yield return i;
                }

                public static int Compute(int n) =>
                    Gen(n).Where(v => v > 2).Select(v => v * 3).Sum();
            }
            """;

        var (ctx, model, methodSym, inv) = PrepareSingleLinqCall(source, "Compute");
        Assert.True(MarkedLinqLowerer.TryDecomposeChain(inv, methodSym, model, ctx, out var plan, out var refused));
        Assert.False(refused);
        Assert.NotNull(plan);
        Assert.Equal(MarkedLinqLowerer.LinqSourceKind.YieldIterator, plan.Source.Kind);

        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv, methodSym, model, ctx, sb, "    ", out var res));
        Assert.NotNull(res);
        Assert.False(res.UsesMemoryArena);
        Assert.True(res.UsesCheckedIntHelpers);
        var cuda = sb.ToString();
        Assert.Contains("c2c_arg_n_", cuda, StringComparison.Ordinal);
        Assert.Contains("goto c2c_yield_cont_", cuda, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add_checked(", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void YieldInlinerRefusesEscapingStoredRecursiveAndEntryPointIteratorsWithCS2CUDA061()
    {
        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(YieldEscapeSource));
        var compilation = reading.Compilation;
        AssertNoCSharpErrors(compilation);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);

        AssertEscapingRefused(reading, tree, model, "BadEntry", isEntryPoint: true);
        AssertEscapingRefused(reading, tree, model, "StoredLocal", isEntryPoint: true);
        AssertEscapingRefused(reading, tree, model, "CallRecursive", isEntryPoint: true);
    }

    [Fact]
    public void SelectManyInnerYieldBreakUsesDedicatedInnerExitSeparateFromOuterTakeExit()
    {
        const string source = """
            using System.Collections.Generic;
            using System.Linq;
            public static class Sample
            {
                private static IEnumerable<int> UpToThree(int x)
                {
                    for (int i = 0; i < x; i++)
                    {
                        if (i >= 3) yield break;
                        yield return i;
                    }
                }

                public static int Compute(int[] values) =>
                    values.SelectMany(x => UpToThree(x)).Take(5).Sum();
            }
            """;

        var cuda = LowerSingleCall(source, "Compute", out _);
        Assert.Contains("goto c2c_sm_inner_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_sm_inner_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("goto c2c_linq_end_", cuda, StringComparison.Ordinal);
        Assert.Contains("c2c_linq_end_", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void YieldInlinerLowersForLoopConditionGuardsInsideWhileTrueAfterLoopVarDeclaration()
    {
        const string source = """
            using System.Collections.Generic;
            public static class Sample
            {
                private static IEnumerable<int> DivRange(int n, int d)
                {
                    for (int i = 0; i / d < n; i++)
                        yield return i;
                }

                public static int Run(int n, int d)
                {
                    int sum = 0;
                    foreach (var x in DivRange(n, d))
                        sum += x;
                    return sum;
                }
            }
            """;

        var (ctx, model, methodSym, feStmt) = PrepareSingleForEach(source, "Run");
        var sb = new StringBuilder();
        Assert.True(MarkedYieldInliner.TryInlineForEach(feStmt, methodSym, model, ctx, sb, "    "));
        Assert.Empty(ctx.Diagnostics);
        var cuda = sb.ToString();
        var declPos = cuda.IndexOf("int c2c_it_i_", StringComparison.Ordinal);
        var whilePos = cuda.IndexOf("while (true)", StringComparison.Ordinal);
        var guardPos = cuda.IndexOf("== 0)", StringComparison.Ordinal);
        Assert.True(declPos >= 0 && whilePos > declPos && guardPos > whilePos);
        Assert.Contains(ctx.Errors, static e => string.Equals(e.ExceptionName, "DivideByZeroException", StringComparison.Ordinal));
    }

    [Fact]
    public void LinqSumAndAverageRefuseDecimalAndNullableElementsWithCS2CUDA061()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static decimal SumDec(decimal[] values) => values.Sum();
                public static int? SumNullable(int?[] values) => values.Sum();
                public static decimal AvgDec(decimal[] values) => values.Average();
            }
            """;

        AssertLinqRefused(source, "SumDec");
        AssertLinqRefused(source, "SumNullable");
        AssertLinqRefused(source, "AvgDec");
    }

    [Fact]
    public void LinqSelectManyAndZipRefuseNestedEnumerableQueriesWithCS2CUDA061()
    {
        const string source = """
            using System.Linq;
            public static class Sample
            {
                public static int NestedSelectMany(int[] a, int[] b) =>
                    a.SelectMany(x => b.Where(y => y > x)).Sum();
                public static int NestedZip(int[] a, int[] b) =>
                    a.Zip(b.Where(y => y > 0), (x, y) => x + y).Sum();
            }
            """;

        AssertLinqRefused(source, "NestedSelectMany");
        AssertLinqRefused(source, "NestedZip");
    }

    [Fact]
    public void YieldInlinerRefusesPatternSwitchLabelWithCS2CUDA061InsteadOfDefault()
    {
        const string source = """
            using System.Collections.Generic;
            public static class Sample
            {
                private static IEnumerable<int> Classify(int x)
                {
                    switch (x)
                    {
                        case > 0:
                            yield return 1;
                            break;
                        default:
                            yield return 0;
                            break;
                    }
                }

                public static int Run(int x)
                {
                    int s = 0;
                    foreach (var v in Classify(x)) s += v;
                    return s;
                }
            }
            """;

        var (ctx, model, methodSym, feStmt) = PrepareSingleForEach(source, "Run");
        var sb = new StringBuilder();
        Assert.True(MarkedYieldInliner.TryInlineForEach(feStmt, methodSym, model, ctx, sb, "    "));
        Assert.Contains(ctx.Diagnostics, static d => string.Equals(d.Id, CudaDiagnostics.NoTranslation.Id, StringComparison.Ordinal));
    }

    private static void AssertLinqRefused(string source, string methodName)
    {
        var (ctx, model, methodSym, inv) = PrepareSingleLinqCall(source, methodName);
        var sb = new StringBuilder();
        Assert.True(MarkedLinqLowerer.TryLowerLinqInvocation(inv, methodSym, model, ctx, sb, "    ", out _));
        Assert.Contains(ctx.Diagnostics, static d => string.Equals(d.Id, CudaDiagnostics.NoTranslation.Id, StringComparison.Ordinal));
    }

    private static void AssertEscapingRefused(
        CudaCompilationAnalysis reading,
        SyntaxTree tree,
        SemanticModel model,
        string methodName,
        bool isEntryPoint)
    {
        var methodSyntax = FindMethod(tree, methodName);
        var methodSym = FindMethodSymbol(model, methodSyntax);
        var diags = ImmutableArray.CreateBuilder<Diagnostic>();
        var ctx = new MarkedContext(reading, new CudaTranspilationOptions(), diags);
        MarkedYieldInliner.ValidateNoEscapingIterators(methodSyntax, methodSym, model, ctx, isEntryPoint);
        Assert.Contains(diags, static d => string.Equals(d.Id, CudaDiagnostics.NoTranslation.Id, StringComparison.Ordinal));
    }

    private static string LowerSingleCall(string source, string methodName, out MarkedContext ctx)
    {
        var (context, model, methodSym, inv) = PrepareSingleLinqCall(source, methodName);
        ctx = context;
        var sb = new StringBuilder();
        var handled = MarkedLinqLowerer.TryLowerLinqInvocation(inv, methodSym, model, context, sb, "    ", out var res);
        Assert.True(handled);
        Assert.NotNull(res);
        Assert.Empty(context.Diagnostics);
        return sb.ToString();
    }

    private static (MarkedContext Context, SemanticModel Model, IMethodSymbol Method, InvocationExpressionSyntax Invocation)
        PrepareSingleLinqCall(string source, string methodName)
    {
        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(source));
        var compilation = reading.Compilation;
        AssertNoCSharpErrors(compilation);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
        var methodSyntax = FindMethod(tree, methodName);
        var methodSym = FindMethodSymbol(model, methodSyntax);
        var inv = FindOutermostLinqInvocation(methodSyntax, model);
        Assert.NotNull(inv);
        var ctx = new MarkedContext(reading, new CudaTranspilationOptions(), ImmutableArray.CreateBuilder<Diagnostic>());
        return (ctx, model, methodSym, inv);
    }

    private static (MarkedContext Context, SemanticModel Model, IMethodSymbol Method, ForEachStatementSyntax ForEach)
        PrepareSingleForEach(string source, string methodName)
    {
        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(source));
        var compilation = reading.Compilation;
        AssertNoCSharpErrors(compilation);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
        var methodSyntax = FindMethod(tree, methodName);
        var methodSym = FindMethodSymbol(model, methodSyntax);
        var fe = FindFirstForEach(methodSyntax);
        Assert.NotNull(fe);
        var ctx = new MarkedContext(reading, new CudaTranspilationOptions(), ImmutableArray.CreateBuilder<Diagnostic>());
        return (ctx, model, methodSym, fe);
    }

    private static IMethodSymbol FindMethodSymbol(SemanticModel model, MethodDeclarationSyntax syntax)
    {
        var sym = model.GetDeclaredSymbol(syntax);
        Assert.NotNull(sym);
        return sym;
    }

    private static MethodDeclarationSyntax FindMethod(SyntaxTree tree, string name)
    {
        foreach (var m in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
        {
            if (string.Equals(m.Identifier.ValueText, name, StringComparison.Ordinal))
                return m;
        }
        throw new InvalidOperationException("Method not found: " + name);
    }

    private static ForEachStatementSyntax? FindFirstForEach(MethodDeclarationSyntax methodSyntax)
    {
        foreach (var fe in methodSyntax.DescendantNodes().OfType<ForEachStatementSyntax>())
            return fe;
        return null;
    }

    private static InvocationExpressionSyntax? FindOutermostLinqInvocation(MethodDeclarationSyntax methodSyntax, SemanticModel model)
    {
        foreach (var inv in methodSyntax.DescendantNodes().OfType<InvocationExpressionSyntax>())
        {
            if (model.GetSymbolInfo(inv).Symbol is IMethodSymbol sym && MarkedLinqLowerer.IsLinqEnumerableMethod(sym))
                return inv;
        }
        return null;
    }

    private static void AssertNoCSharpErrors(CSharpCompilation compilation)
    {
        var errors = new List<string>();
        foreach (var diag in compilation.GetDiagnostics())
        {
            if (diag.Severity == DiagnosticSeverity.Error)
                errors.Add(diag.ToString());
        }
        Assert.Empty(errors);
    }
}
