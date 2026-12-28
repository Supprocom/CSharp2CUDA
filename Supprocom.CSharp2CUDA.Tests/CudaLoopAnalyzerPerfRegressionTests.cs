using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaLoopAnalyzerPerfRegressionTests
{
    private const string WorkloadSource = """
        using System;

        namespace Sample;

        public static class PerfWorkload
        {
            private static int PureScale(int x) => x * 3 + 1;

            private static void MutateSlot(int[] data, int index, int value)
            {
                data[index] = value;
            }

            public static double[] StencilTempAndTupleSwap(int n, int steps)
            {
                var now = new double[n];
                var next = new double[n];
                for (int t = 0; t < steps; t++)
                {
                    for (int i = 1; i < n - 1; i++)
                        next[i] = (now[i - 1] + now[i + 1]) / 2.0;
                    var old = now;
                    now = next;
                    next = old;
                }

                for (int u = 0; u < steps; u++)
                {
                    for (int j = 1; j < n - 1; j++)
                        next[j] = (now[j - 1] + now[j + 1]) / 2.0;
                    (now, next) = (next, now);
                }

                return now;
            }

            public static int MultiLoopReductionAndHelpers(int n, int[] extra)
            {
                var buf = new int[n];
                for (int a = 0; a < n; a++)
                    buf[a] = PureScale(a) + PureScale(a + 1);

                var sum = 0;
                for (int b = 0; b < n; b++)
                    sum += buf[b];

                for (int c = 0; c < n; c++)
                    MutateSlot(extra, c, PureScale(c));

                return sum;
            }

            public static int[] ScatterAndRefLocal(int n, int[] indices)
            {
                var dst = new int[n];
                var src = new int[n];
                for (int s = 0; s < n; s++)
                    src[s] = s + 1;

                ref int alias = ref src[0];
                for (int p = 0; p < n; p++)
                    dst[indices[p]] = src[p] + alias;

                return dst;
            }

            public static void FloydWarshall(double[] dist, int n)
            {
                for (int k = 0; k < n; k++)
                {
                    for (int i = 0; i < n; i++)
                    {
                        for (int j = 0; j < n; j++)
                        {
                            var through = dist[i * n + k] + dist[k * n + j];
                            if (through < dist[i * n + j])
                                dist[i * n + j] = through;
                        }
                    }
                }
            }

            public static int[] ScratchAndLiveOut(int n)
            {
                var output = new int[n];
                var scratch = new int[8];
                var last = 0;
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < scratch.Length; j++)
                        scratch[j] = i + j;
                    output[i] = scratch[0] + scratch[1];
                    last = i;
                }

                output[0] += last;
                return output;
            }
        }
        """;

    [Fact]
    public void StencilTempAndTupleSwapPreservesVerdicts()
    {
        var result = Analyze(WorkloadSource, "StencilTempAndTupleSwap");

        var tLoop = FindLoop(result, "t");
        var iLoop = FindLoop(result, "i");
        var uLoop = FindLoop(result, "u");
        var jLoop = FindLoop(result, "j");

        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, tLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency, tLoop.DiagnosticKind);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, iLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.None, iLoop.DiagnosticKind);

        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, uLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency, uLoop.DiagnosticKind);
        Assert.Equal(CudaLoopVerdict.ProvenIndependent, jLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.None, jLoop.DiagnosticKind);
    }

    [Fact]
    public void ReductionAndRepeatedHelperCallsPreserveVerdicts()
    {
        var result = Analyze(WorkloadSource, "MultiLoopReductionAndHelpers");

        var aLoop = FindLoop(result, "a");
        var bLoop = FindLoop(result, "b");
        var cLoop = FindLoop(result, "c");

        Assert.Equal(CudaLoopVerdict.ProvenIndependent, aLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.None, aLoop.DiagnosticKind);

        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, bLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency, bLoop.DiagnosticKind);
        Assert.Contains(bLoop.KnownPatterns, static p => p.Kind == CudaKnownPatternKind.CountOrUncheckedIntegerSum);

        Assert.NotEqual(CudaLoopVerdict.ProvenIndependent, cLoop.Verdict);
        Assert.True(
            cLoop.DiagnosticKind is CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven or
                CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency);
    }

    [Fact]
    public void ScatterPreservesDiagnosticAndHonorsAnyOverride()
    {
        var defaultResult = Analyze(WorkloadSource, "ScatterAndRefLocal");
        var pLoop = FindLoop(defaultResult, "p");
        Assert.Equal(CudaLoopVerdict.PossibleNotProven, pLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven, pLoop.DiagnosticKind);

        var overrideResult = Analyze(
            WorkloadSource,
            "ScatterAndRefLocal",
            [new CudaLoopOrderRequest("p", CudaLoopOrderKind.Any)]);
        var pOverride = FindLoop(overrideResult, "p");
        Assert.Equal(CudaLoopOrderKind.Any, pOverride.AppliedOrder);
    }

    [Fact]
    public void FloydWarshallFlagsOuterKLoopDependent()
    {
        var result = Analyze(WorkloadSource, "FloydWarshall");
        var kLoop = FindLoop(result, "k");

        Assert.Equal(CudaLoopVerdict.LoopCarriedDependency, kLoop.Verdict);
        Assert.Equal(CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency, kLoop.DiagnosticKind);
        Assert.Equal(3, result.AllLoops.Length);
    }

    [Fact]
    public void RepeatedAnalysisIsDeterministicAcrossAllMethods()
    {
        var methods = new[]
        {
            "StencilTempAndTupleSwap",
            "MultiLoopReductionAndHelpers",
            "ScatterAndRefLocal",
            "FloydWarshall",
            "ScratchAndLiveOut"
        };

        foreach (var methodName in methods)
        {
            var first = Analyze(WorkloadSource, methodName);
            var second = Analyze(WorkloadSource, methodName);

            Assert.Equal(first.AllLoops.Length, second.AllLoops.Length);
            Assert.Equal(first.NeedsCooperativeKernel, second.NeedsCooperativeKernel);
            AssertRewritesEqual(first.CrossLoopRewrites, second.CrossLoopRewrites);

            var index = 0;
            foreach (var expected in first.AllLoops)
            {
                var actual = second.AllLoops[index++];
                Assert.Equal(expected.SourceLine, actual.SourceLine);
                Assert.Equal(expected.Verdict, actual.Verdict);
                Assert.Equal(expected.AppliedOrder, actual.AppliedOrder);
                Assert.Equal(expected.ExecutionMode, actual.ExecutionMode);
                Assert.Equal(expected.DiagnosticKind, actual.DiagnosticKind);
                Assert.Equal(expected.DiagnosticMessage, actual.DiagnosticMessage);
                AssertKnownPatternsEqual(expected.KnownPatterns, actual.KnownPatterns);
                AssertRewritesEqual(expected.Rewrites, actual.Rewrites);
            }
        }
    }

    private static void AssertRewritesEqual(
        ImmutableArray<CudaLoopRewriteMatch> expected,
        ImmutableArray<CudaLoopRewriteMatch> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedItem in expected)
            Assert.Equal(expectedItem, actual[index++]);
    }

    private static void AssertKnownPatternsEqual(
        ImmutableArray<CudaKnownPatternMatch> expected,
        ImmutableArray<CudaKnownPatternMatch> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedItem in expected)
        {
            var actualItem = actual[index++];
            Assert.Equal(expectedItem.Kind, actualItem.Kind);
            Assert.Equal(expectedItem.SourceLine, actualItem.SourceLine);
            Assert.Equal(expectedItem.TargetName, actualItem.TargetName);
            Assert.Equal(expectedItem.ShouldEmitCs2Cuda062, actualItem.ShouldEmitCs2Cuda062);
            Assert.Equal(expectedItem.Description, actualItem.Description);
        }
    }

    private static CudaLoopInfo FindLoop(CudaLoopAnalysisResult result, string variableName)
    {
        CudaLoopInfo? match = null;
        foreach (var loop in result.AllLoops)
        {
            if (string.Equals(loop.Induction.VariableName, variableName, StringComparison.Ordinal))
            {
                Assert.Null(match);
                match = loop;
            }
        }
        Assert.NotNull(match);
        return match;
    }

    private static CudaLoopAnalysisResult Analyze(
        string source,
        string methodName,
        IReadOnlyList<CudaLoopOrderRequest>? orderRequests = null)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        foreach (var diagnostic in compilation.GetDiagnostics())
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                Assert.Fail(diagnostic.ToString());
        }

        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree);
        MethodDeclarationSyntax? methodSyntax = null;
        foreach (var candidate in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
        {
            if (string.Equals(candidate.Identifier.ValueText, methodName, StringComparison.Ordinal))
            {
                methodSyntax = candidate;
                break;
            }
        }
        Assert.NotNull(methodSyntax);
        var methodSymbol = Assert.IsAssignableFrom<IMethodSymbol>(model.GetDeclaredSymbol(methodSyntax));
        return CudaLoopAnalyzer.AnalyzeMethod(methodSymbol, model, orderRequests);
    }
}
