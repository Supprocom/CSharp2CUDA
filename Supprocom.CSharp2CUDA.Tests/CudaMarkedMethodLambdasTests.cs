using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedLambdaAnalyzer;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodLambdasTests
{
    private static readonly string[] SingleXArgument = ["x"];

    [Fact]
    public void EntryPointDelegateParameterIsRefusedWithCS2CUDA061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class EntryDelegateSample
            {
                [TranspileToCUDA]
                public static double Run(Func<double, double> f, double x) => f(x);
            }
            """;

        var (context, _) = AnalyzeSource(source);
        Assert.True(context.Diagnostics.Count == 1);
        var diagnostic = context.Diagnostics[0];
        Assert.Equal("CS2CUDA061", diagnostic.Id);
        var message = diagnostic.GetMessage(CultureInfo.InvariantCulture);
        Assert.Contains("A lambda as a marked method's parameter has to be known at build time", message, StringComparison.Ordinal);
        Assert.Contains("Mark a method that calls it with the lambda", message, StringComparison.Ordinal);
    }

    [Fact]
    public void EntryPointActionAndCustomDelegateParametersAreRefusedWithCS2CUDA061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class EntryCustomDelegateSample
            {
                public delegate double CustomTransform(double value);

                [TranspileToCUDA]
                public static void Run(Action<int> step, CustomTransform transform, double x)
                {
                    step((int)transform(x));
                }
            }
            """;

        var (context, _) = AnalyzeSource(source);
        Assert.Equal(2, context.Diagnostics.Count);
        Assert.Equal("CS2CUDA061", context.Diagnostics[0].Id);
        Assert.Equal("CS2CUDA061", context.Diagnostics[1].Id);
    }

    [Fact]
    public void CaptureAnalysisDistinguishesReadOnlyValueCaptureFromMutatedPointerCapture()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class CaptureModesSample
            {
                [TranspileToCUDA]
                public static double Compute(double factor, double input)
                {
                    double total = 0.0;
                    Func<double, double> acc = x =>
                    {
                        total += x * factor;
                        return total;
                    };
                    return acc(input);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.Lambdas.Count == 1);

        var lambda = analysis.Lambdas[0];
        Assert.Equal("Compute_lambda1", lambda.EmittedName);
        Assert.Equal(MarkedDelegateTargetKind.Lambda, lambda.TargetKind);
        Assert.True(lambda.Parameters.Length == 1);
        Assert.Equal("x", lambda.Parameters[0].Name);
        Assert.Equal(2, lambda.Captures.Length);

        var factorCap = lambda.Captures[0];
        var totalCap = lambda.Captures[1];
        Assert.Equal("factor", factorCap.Name);
        Assert.False(factorCap.IsMutated);
        Assert.False(factorCap.IsPassedByPointer);
        Assert.Equal("total", totalCap.Name);
        Assert.True(totalCap.IsMutated);
        Assert.True(totalCap.IsPassedByPointer);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildLambdaHelperPrototype(lambda);
        var def = emitter.BuildLambdaHelperDefinition(lambda);
        Assert.Equal("static __device__ double Compute_lambda1(double factor, double* total, double x);", proto);
        Assert.Contains("(*total) = __dadd_rn((*total), __dmul_rn(x, factor));", def, StringComparison.Ordinal);
        Assert.Contains("return (*total);", def, StringComparison.Ordinal);
    }

    [Fact]
    public void CaptureAnalysisRecognizesCapturedArrayReadOnlyAndElementWrite()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class CapturedArraySample
            {
                [TranspileToCUDA]
                public static void Apply(double[] weights, double[] output, int i)
                {
                    Action<int> write = idx =>
                    {
                        output[idx] = weights[idx] * 2.0;
                    };
                    write(i);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.Lambdas.Count == 1);

        var lambda = analysis.Lambdas[0];
        Assert.Equal(2, lambda.Captures.Length);
        Assert.Equal("output", lambda.Captures[0].Name);
        Assert.True(lambda.Captures[0].IsSequence);
        Assert.True(lambda.Captures[0].IsMutated);
        Assert.False(lambda.Captures[0].IsPassedByPointer);
        Assert.Equal("weights", lambda.Captures[1].Name);
        Assert.True(lambda.Captures[1].IsSequence);
        Assert.False(lambda.Captures[1].IsMutated);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildLambdaHelperPrototype(lambda);
        Assert.Equal(
            "static __device__ void Apply_lambda1(double* output, int output_length, const double* weights, int weights_length, int idx);",
            proto);
    }

    [Fact]
    public void MultiLambdaLocalDelegateVariableProducesClosedTagTableAndSwitchDispatch()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class MultiLambdaDispatchSample
            {
                [TranspileToCUDA]
                public static double Compute(bool useSquare, double k, double v)
                {
                    Func<double, double> fn = useSquare ? (x => x * x) : (x => x + k);
                    return fn(v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.Equal(2, analysis.Lambdas.Count);
        Assert.True(analysis.DispatchPlans.Count == 1);

        var dispatch = analysis.DispatchPlans[0];
        Assert.Equal("fn_tag", dispatch.TagVariableName);
        Assert.False(dispatch.IsSingleTarget);
        Assert.False(dispatch.MayBeNull);
        Assert.Equal(2, dispatch.Targets.Length);
        Assert.Equal(1, dispatch.Targets[0].Tag);
        Assert.Equal(2, dispatch.Targets[1].Tag);
        Assert.True(dispatch.Targets[0].Lambda.NeedsStaticHelper);
        Assert.True(dispatch.Targets[1].Lambda.NeedsStaticHelper);

        var host = FindMethodPlan(context, "Compute");
        var emitter = CreateEmitter(context, analysis);
        var localDecl = FindFirstNode<LocalDeclarationStatementSyntax>(host.Syntax);
        var invoke = FindFirstNode<InvocationExpressionSyntax>(host.Syntax);

        var declCuda = emitter.EmitDelegateLocalStatementForTest(localDecl, host);
        var callCuda = emitter.EmitDelegateInvocationForTest(invoke, host);
        var defs = emitter.BuildLambdaDefinitions();

        Assert.Equal("int fn_tag = ((useSquare) ? (1) : (2));", declCuda);
        Assert.Contains("switch (fn_tag)", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 1: c2c_del_0 = Compute_lambda1(v); break;", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 2: c2c_del_0 = Compute_lambda2(k, v); break;", callCuda, StringComparison.Ordinal);
        Assert.Contains("static __device__ double Compute_lambda1(double x)", defs, StringComparison.Ordinal);
        Assert.Contains("static __device__ double Compute_lambda2(double k, double x)", defs, StringComparison.Ordinal);
    }

    [Fact]
    public void ReassignedLocalDelegateVariableTracksAssignmentTagsAndNullGuard()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ReassignedDelegateSample
            {
                [TranspileToCUDA]
                public static int Choose(int mode, int v)
                {
                    Func<int, int>? fn = null;
                    if (mode == 1)
                        fn = x => x + 1;
                    else if (mode == 2)
                        fn = x => x * 2;
                    return fn!(v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.DispatchPlans.Count == 1);

        var dispatch = analysis.DispatchPlans[0];
        Assert.True(dispatch.MayBeNull);
        Assert.Equal(2, dispatch.Targets.Length);

        var host = FindMethodPlan(context, "Choose");
        var emitter = CreateEmitter(context, analysis);
        var localDecl = FindFirstNode<LocalDeclarationStatementSyntax>(host.Syntax);
        var assignments = host.Syntax.DescendantNodes().OfType<AssignmentExpressionSyntax>().ToList();
        var invoke = FindFirstNode<InvocationExpressionSyntax>(host.Syntax);

        Assert.Equal("int fn_tag = 0;", emitter.EmitDelegateLocalStatementForTest(localDecl, host));
        Assert.Equal("fn_tag = 1", emitter.EmitDelegateAssignmentForTest(assignments[0], host));
        Assert.Equal("fn_tag = 2", emitter.EmitDelegateAssignmentForTest(assignments[1], host));

        var callCuda = emitter.EmitDelegateInvocationForTest(invoke, host);
        Assert.Contains("switch (fn_tag)", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 1: c2c_del_0 = Choose_lambda1(v); break;", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 2: c2c_del_0 = Choose_lambda2(v); break;", callCuda, StringComparison.Ordinal);
        Assert.Contains("default: { csharp2cuda_throw(error,", callCuda, StringComparison.Ordinal);
    }

    [Fact]
    public void SingleTargetLocalDelegateInlinesExpressionBody()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class SingleInlineDelegateSample
            {
                [TranspileToCUDA]
                public static double Compute(double k, double v)
                {
                    Func<double, double> fn = x => x * x + k;
                    return fn(v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.DispatchPlans.Count == 1);
        Assert.True(analysis.DispatchPlans[0].IsSingleTarget);
        Assert.True(analysis.Lambdas[0].CanInline);

        var host = FindMethodPlan(context, "Compute");
        var emitter = CreateEmitter(context, analysis);
        var invoke = FindFirstNode<InvocationExpressionSyntax>(host.Syntax);
        var inlined = emitter.EmitDelegateInvocationForTest(invoke, host);

        Assert.Equal("__dadd_rn(__dmul_rn(v, v), k)", inlined);
    }

    [Fact]
    public void HelperSpecializationForLambdaWithCapturedVariableEmitsIntegrateLambda1()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class IntegrateSample
            {
                private static double Integrate(Func<double, double> f, double a, double b, int n)
                {
                    double step = (b - a) / n;
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double x = a + i * step;
                        sum += f(x);
                    }
                    return sum * step;
                }

                [TranspileToCUDA]
                public static double Area(double k)
                {
                    return Integrate(x => x * x + k, 0.0, 1.0, 1000);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.HelperSpecializations.Count == 1);

        var spec = analysis.HelperSpecializations[0];
        Assert.Equal("lambda1", spec.SpecializationKey);
        Assert.Equal("Integrate_lambda1", spec.EmittedName);
        Assert.Contains(spec.TemplateMethod.Symbol, analysis.UnspecializedDelegateTemplates);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildSpecializedHelperPrototype(spec);
        Assert.Equal("__device__ double Integrate_lambda1(double k, double a, double b, int n);", proto);

        var areaMethod = FindMethodPlan(context, "Area");
        var integrateCall = FindFirstNode<InvocationExpressionSyntax>(areaMethod.Syntax);
        var callCuda = emitter.EmitDelegateInvocationForTest(integrateCall, areaMethod);
        Assert.Equal("Integrate_lambda1(k, 0.0, 1.0, 1000)", callCuda);

        var integrateMethod = FindMethodPlan(context, "Integrate");
        var fCall = FindFirstNode<InvocationExpressionSyntax>(integrateMethod.Syntax);
        var inlinedFCall = emitter.EmitDelegateInvocationForTest(fCall, integrateMethod, activeSpec: spec);
        Assert.Equal("__dadd_rn(__dmul_rn(x, x), k)", inlinedFCall);
    }

    [Fact]
    public void HelperSpecializationForMethodGroupAndCustomDelegate()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class MethodGroupSample
            {
                private delegate double UnaryOp(double x);

                private static double Square(double x) => x * x;

                private static double Apply(UnaryOp op, double x) => op(x);

                [TranspileToCUDA]
                public static double Run(double v) => Apply(Square, v);
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.HelperSpecializations.Count == 1);

        var spec = analysis.HelperSpecializations[0];
        Assert.Equal("Square", spec.SpecializationKey);
        Assert.Equal("Apply_Square", spec.EmittedName);
        Assert.True(analysis.ReferencedMethodGroups.Count == 1);

        var emitter = CreateEmitter(context, analysis);
        Assert.Equal("__device__ double Apply_Square(double x);", emitter.BuildSpecializedHelperPrototype(spec));

        var runMethod = FindMethodPlan(context, "Run");
        var applyCall = FindFirstNode<InvocationExpressionSyntax>(runMethod.Syntax);
        Assert.Equal("Apply_Square(v)", emitter.EmitDelegateInvocationForTest(applyCall, runMethod));

        var applyMethod = FindMethodPlan(context, "Apply");
        var opCall = FindFirstNode<InvocationExpressionSyntax>(applyMethod.Syntax);
        Assert.Equal("Square(x)", emitter.EmitDelegateInvocationForTest(opCall, applyMethod, activeSpec: spec));
    }

    [Fact]
    public void AnonymousMethodAndActionVoidDelegateDispatchEmitValidCuda()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class AnonymousActionSample
            {
                [TranspileToCUDA]
                public static int Accumulate(bool add, int step)
                {
                    int sum = 0;
                    Action<int> act = add
                        ? delegate (int x) { sum += x; }
                        : (x => { sum -= x; });
                    act(step);
                    return sum;
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.Equal(2, analysis.Lambdas.Count);
        Assert.Equal(MarkedDelegateTargetKind.AnonymousMethod, analysis.Lambdas[0].TargetKind);
        Assert.Equal(MarkedDelegateTargetKind.Lambda, analysis.Lambdas[1].TargetKind);
        Assert.True(analysis.Lambdas[0].ReturnsVoid);
        Assert.True(analysis.Lambdas[1].ReturnsVoid);

        var host = FindMethodPlan(context, "Accumulate");
        var emitter = CreateEmitter(context, analysis);
        var invoke = FindFirstNode<InvocationExpressionSyntax>(host.Syntax);
        var callCuda = emitter.EmitDelegateInvocationForTest(invoke, host);
        var defs = emitter.BuildLambdaDefinitions();

        Assert.Contains("switch (act_tag)", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 1: Accumulate_lambda1(&sum, step); break;", callCuda, StringComparison.Ordinal);
        Assert.Contains("case 2: Accumulate_lambda2(&sum, step); break;", callCuda, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_del_", callCuda, StringComparison.Ordinal);
        Assert.Contains("static __device__ void Accumulate_lambda1(int* sum, int x)", defs, StringComparison.Ordinal);
        Assert.Contains("static __device__ void Accumulate_lambda2(int* sum, int x)", defs, StringComparison.Ordinal);
    }

    [Fact]
    public void MultipleDelegateParametersDeduplicateSharedCapturedVariable()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class SharedCaptureSample
            {
                private static double Combine(Func<double, double> f, Func<double, double> g, double v)
                {
                    return f(v) + g(v);
                }

                [TranspileToCUDA]
                public static double Run(double k, double v)
                {
                    return Combine(x => x + k, y => y * k, v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.HelperSpecializations.Count == 1);

        var spec = analysis.HelperSpecializations[0];
        Assert.Equal("lambda1_lambda2", spec.SpecializationKey);
        Assert.Equal("Combine_lambda1_lambda2", spec.EmittedName);
        Assert.True(spec.AllInjectedCaptures.Length == 1);

        var emitter = CreateEmitter(context, analysis);
        Assert.Equal("__device__ double Combine_lambda1_lambda2(double k, double v);", emitter.BuildSpecializedHelperPrototype(spec));

        var runMethod = FindMethodPlan(context, "Run");
        var call = FindFirstNode<InvocationExpressionSyntax>(runMethod.Syntax);
        Assert.Equal("Combine_lambda1_lambda2(k, v)", emitter.EmitDelegateInvocationForTest(call, runMethod));
    }

    [Fact]
    public void MulticastDelegateCombinationIsRefusedWithCS2CUDA061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class MulticastSample
            {
                [TranspileToCUDA]
                public static int Run(int x)
                {
                    int total = 0;
                    Action<int> act = v => total += v;
                    act += v => total += v * 2;
                    act(x);
                    return total;
                }
            }
            """;

        var (context, _) = AnalyzeSource(source);
        Assert.True(context.Diagnostics.Count == 1);
        Assert.Equal("CS2CUDA061", context.Diagnostics[0].Id);
        Assert.Contains("Multicast", context.Diagnostics[0].GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CrossCallerHelperSpecializationsWithDifferentLambdasDoNotCollide()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class CrossCallerSample
            {
                private static double Integrate(Func<double, double> f, double x) => f(x);

                [TranspileToCUDA]
                public static double CallerA(double v) => Integrate(x => x * x, v);

                [TranspileToCUDA]
                public static double CallerB(double k, double v) => Integrate(x => x + k, v);
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.Equal(2, analysis.HelperSpecializations.Count);
        Assert.NotEqual(analysis.HelperSpecializations[0].CacheKey, analysis.HelperSpecializations[1].CacheKey, StringComparer.Ordinal);
        Assert.NotEqual(analysis.HelperSpecializations[0].EmittedName, analysis.HelperSpecializations[1].EmittedName, StringComparer.Ordinal);

        var emitter = CreateEmitter(context, analysis);
        var callerA = FindMethodPlan(context, "CallerA");
        var callerB = FindMethodPlan(context, "CallerB");
        var callA = emitter.EmitDelegateInvocationForTest(FindFirstNode<InvocationExpressionSyntax>(callerA.Syntax), callerA);
        var callB = emitter.EmitDelegateInvocationForTest(FindFirstNode<InvocationExpressionSyntax>(callerB.Syntax), callerB);

        Assert.Equal($"{analysis.HelperSpecializations[0].EmittedName}(v)", callA);
        Assert.Equal($"{analysis.HelperSpecializations[1].EmittedName}(k, v)", callB);
    }

    [Fact]
    public void TransitiveHelperSpecializationPreservesPerSpecializationCallTarget()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class TransitiveHelperSample
            {
                private static double Inner(Func<double, double> f, double x) => f(x);

                private static double Outer(Func<double, double> f, double x) => Inner(f, x);

                [TranspileToCUDA]
                public static double CallerA(double v) => Outer(x => x * x, v);

                [TranspileToCUDA]
                public static double CallerB(double k, double v) => Outer(x => x + k, v);
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.Equal(4, analysis.HelperSpecializations.Count);

        var outerMethod = FindMethodPlan(context, "Outer");
        var innerCall = FindFirstNode<InvocationExpressionSyntax>(outerMethod.Syntax);
        var outerSpecs = analysis.HelperSpecializations
            .Where(static s => string.Equals(s.TemplateMethod.Symbol.Name, "Outer", StringComparison.Ordinal))
            .ToList();
        Assert.Equal(2, outerSpecs.Count);

        var emitter = CreateEmitter(context, analysis);
        var callFromOuter1 = emitter.EmitDelegateInvocationForTest(innerCall, outerMethod, activeSpec: outerSpecs[0]);
        var callFromOuter2 = emitter.EmitDelegateInvocationForTest(innerCall, outerMethod, activeSpec: outerSpecs[1]);

        Assert.NotEqual(callFromOuter1, callFromOuter2, StringComparer.Ordinal);
        Assert.StartsWith("Inner_lambda1(", callFromOuter1, StringComparison.Ordinal);
        Assert.Contains("(k, x)", callFromOuter2, StringComparison.Ordinal);
    }

    [Fact]
    public void CapturedListParameterAndLocalListEmitCorrectPointerAndSequenceSignatures()
    {
        const string source = """
            using System;
            using System.Collections.Generic;
            using Supprocom.CSharp2CUDA;
            public static class CapturedListModesSample
            {
                [TranspileToCUDA]
                public static int Process(List<int> roParam, int idx)
                {
                    var localList = new List<int>();
                    Func<int, int> fn = i =>
                    {
                        localList.Add(roParam[i]);
                        return localList.Count;
                    };
                    return fn(idx);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.Lambdas.Count == 1);

        var lambda = analysis.Lambdas[0];
        Assert.Equal(2, lambda.Captures.Length);
        Assert.Equal(MarkedCapturedKind.LocalListPointer, lambda.Captures[0].Kind);
        Assert.Equal(MarkedCapturedKind.ReadOnlySequence, lambda.Captures[1].Kind);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildLambdaHelperPrototype(lambda);
        Assert.Contains("csharp2cuda_list<int>* localList", proto, StringComparison.Ordinal);
        Assert.Contains("const int* roParam, int roParam_length", proto, StringComparison.Ordinal);

        var host = FindMethodPlan(context, "Process");
        InvocationExpressionSyntax? invokeFn = null;
        foreach (var node in host.Syntax.DescendantNodes().OfType<InvocationExpressionSyntax>())
        {
            if (node.Expression is IdentifierNameSyntax { Identifier.ValueText: "fn" })
            {
                invokeFn = node;
                break;
            }
        }
        Assert.NotNull(invokeFn);
        var call = emitter.EmitDelegateInvocationForTest(invokeFn, host);
        Assert.Contains("&localList, roParam, roParam_length", call, StringComparison.Ordinal);
        Assert.DoesNotContain("&roParam", call, StringComparison.Ordinal);
    }

    [Fact]
    public void UnaryMinusAndLogicalNotOnIndexedSequenceDoNotMarkCaptureAsMutated()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class UnarySequenceReadSample
            {
                public struct Point { public int X; }

                [TranspileToCUDA]
                public static double Eval(double[] weights, bool[] flags, int[] counts, Point[] points, int i)
                {
                    Func<int, double> fn = idx =>
                    {
                        ++counts[idx];
                        points[idx].X = 1;
                        return !flags[idx] ? -weights[idx] : weights[idx];
                    };
                    return fn(i);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.Lambdas.Count == 1);

        var captures = analysis.Lambdas[0].Captures;
        Assert.Equal(4, captures.Length);
        Assert.Equal("counts", captures[0].Name);
        Assert.True(captures[0].IsMutated);
        Assert.Equal("flags", captures[1].Name);
        Assert.False(captures[1].IsMutated);
        Assert.Equal("points", captures[2].Name);
        Assert.True(captures[2].IsMutated);
        Assert.Equal("weights", captures[3].Name);
        Assert.False(captures[3].IsMutated);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildLambdaHelperPrototype(analysis.Lambdas[0]);
        Assert.Contains("const bool* flags, int flags_length", proto, StringComparison.Ordinal);
        Assert.Contains("const double* weights, int weights_length", proto, StringComparison.Ordinal);
        Assert.Contains("int* counts, int counts_length", proto, StringComparison.Ordinal);
    }

    [Fact]
    public void InlineLambdaPreservesSideEffectsOnUnusedArgAndCapturesPreCallValueOnMutatedCapture()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class InlineSemanticsSample
            {
                private static int SideEffect(int v) => v + 1;

                [TranspileToCUDA]
                public static int UnusedArg(int v)
                {
                    Func<int, int> f = _ => 42;
                    return f(SideEffect(v));
                }

                [TranspileToCUDA]
                public static int MutatedCapture(int x)
                {
                    Func<int, int> f = p => (x = 10) + p;
                    return f(x);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        var emitter = CreateEmitter(context, analysis);

        var unusedHost = FindMethodPlan(context, "UnusedArg");
        var unusedCall = emitter.EmitDelegateInvocationForTest(FindFirstNode<InvocationExpressionSyntax>(unusedHost.Syntax), unusedHost);
        Assert.Contains("int c2c_arg0_0 = SideEffect(v);", unusedCall, StringComparison.Ordinal);
        Assert.Contains("42", unusedCall, StringComparison.Ordinal);

        var mutatedHost = FindMethodPlan(context, "MutatedCapture");
        var mutatedCall = emitter.EmitDelegateInvocationForTest(FindFirstNode<InvocationExpressionSyntax>(mutatedHost.Syntax), mutatedHost);
        Assert.Contains("int c2c_p_0 = x;", mutatedCall, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add((x = 10), c2c_p_0)", mutatedCall, StringComparison.Ordinal);
    }

    [Fact]
    public void UnsupportedDelegateAssignmentAndFieldStoreAreRefusedWithCS2CUDA061()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class UnsupportedDelegateSourceSample
            {
                private static Func<int, int> MakeOp() => x => x + 1;

                [TranspileToCUDA]
                public static int Run(int v)
                {
                    Func<int, int> fn = MakeOp();
                    return fn(v);
                }
            }
            """;

        var (context, _) = AnalyzeSource(source);
        Assert.Contains(context.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA061", StringComparison.Ordinal));
    }

    [Fact]
    public void CapturedLocalNamedErrorOrMemoryIsDisambiguatedFromCudaInfrastructureParams()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ReservedCaptureNamesSample
            {
                [TranspileToCUDA]
                public static int Run(int v)
                {
                    int error = 3;
                    int memory = 4;
                    Func<int, int> fn = x =>
                    {
                        return x / (error + memory);
                    };
                    return fn(v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.Lambdas.Count == 1);

        var lambda = analysis.Lambdas[0];
        Assert.True(lambda.UsesError);
        Assert.Equal("error_cap", lambda.Captures[0].CudaParamName);
        Assert.Equal("memory_cap", lambda.Captures[1].CudaParamName);

        var emitter = CreateEmitter(context, analysis);
        var proto = emitter.BuildLambdaHelperPrototype(lambda);
        Assert.Equal("static __device__ int Run_lambda1(int error_cap, int memory_cap, int x, csharp2cuda_error* error);", proto);
    }

    // WIRING-INTEGRATION: Ready for end-to-end CudaTestCompiler.Transpile(source) once the Supervisor
    // wires MarkedLambdaAnalyzer and CudaMarkedMethodEmitter.Lambdas into CudaMarkedMethodTranspiler & CudaMarkedMethodEmitter.
    [Fact]
    public void WiringReadyIntegrationSpecializedHelperAndMultiLambdaSwitchEmitExpectedCudaUnits()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;
            public static class WiringReadyLambdaSuite
            {
                private static double Integrate(Func<double, double> f, double a, double b, int n)
                {
                    double step = (b - a) / n;
                    double sum = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double x = a + i * step;
                        sum += f(x);
                    }
                    return sum * step;
                }

                [TranspileToCUDA]
                public static double Evaluate(bool useCube, double k, double v)
                {
                    double area = Integrate(x => x * x + k, 0.0, 1.0, 1000);
                    Func<double, double> fn = useCube ? (t => t * t * t) : (t => t + k);
                    return area + fn(v);
                }
            }
            """;

        var (context, analysis) = AnalyzeSource(source);
        Assert.Empty(context.Diagnostics);
        Assert.True(analysis.HelperSpecializations.Count == 1);
        Assert.True(analysis.DispatchPlans.Count == 1);

        var emitter = CreateEmitter(context, analysis);
        var prototypes = emitter.BuildLambdaPrototypes();
        var inlineBody = emitter.EmitInlineLambdaCallForTest(analysis.Lambdas[0], SingleXArgument);

        Assert.Contains("__device__ double Integrate_lambda1(double k, double a, double b, int n);", prototypes, StringComparison.Ordinal);
        Assert.Contains("static __device__ double Evaluate_lambda2(double t);", prototypes, StringComparison.Ordinal);
        Assert.Contains("static __device__ double Evaluate_lambda3(double k, double t);", prototypes, StringComparison.Ordinal);
        Assert.Equal("__dadd_rn(__dmul_rn(x, x), k)", inlineBody);
    }

    private static (MarkedContext Context, MarkedLambdaAnalysisResult Analysis) AnalyzeSource(string source)
    {
        var reading = CudaCompilationAnalysis.Read(CudaTestCompiler.CreateCompilation(source));
        var compilation = reading.Compilation;
        var compileErrors = compilation.GetDiagnostics()
            .Where(static d => d.Severity == DiagnosticSeverity.Error)
            .ToList();
        Assert.Empty(compileErrors);

        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var context = new MarkedContext(reading, new CudaTranspilationOptions(), diagnostics);
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
        var attrSymbol = compilation.GetTypeByMetadataName("Supprocom.CSharp2CUDA.TranspileToCUDAAttribute");

        foreach (var methodSyntax in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>())
        {
            if (model.GetDeclaredSymbol(methodSyntax) is not { } symbol)
                continue;
            var isEntry = HasTranspileAttribute(symbol, attrSymbol);
            var paramBuilder = ImmutableArray.CreateBuilder<MarkedParam>(symbol.Parameters.Length);
            foreach (var p in symbol.Parameters)
                paramBuilder.Add(CudaMarkedMethodTranspiler.CreateParam(p));
            var (retKind, retElem, tupleFields) = CudaMarkedMethodTranspiler.ClassifyReturnType(symbol.ReturnType);
            var plan = new MarkedMethodPlan(
                symbol,
                methodSyntax,
                model,
                symbol.Name,
                isEntry,
                paramBuilder.MoveToImmutable(),
                retKind,
                retElem,
                tupleFields);
            context.Methods[symbol] = plan;
            if (isEntry)
                context.EntryPoints.Add(plan);
        }

        var analysis = MarkedLambdaAnalyzer.Analyze(context);
        return (context, analysis);
    }

    private static CudaMarkedMethodEmitter CreateEmitter(MarkedContext context, MarkedLambdaAnalysisResult analysis)
    {
        var emitter = new CudaMarkedMethodEmitter(context);
        emitter.SetLambdaAnalysis(analysis);
        return emitter;
    }

    private static bool HasTranspileAttribute(IMethodSymbol symbol, INamedTypeSymbol? attrSymbol)
    {
        if (attrSymbol is null)
            return false;
        foreach (var attr in symbol.GetAttributes())
        {
            if (SymbolEqualityComparer.Default.Equals(attr.AttributeClass, attrSymbol))
                return true;
        }
        return false;
    }

    private static MarkedMethodPlan FindMethodPlan(MarkedContext context, string name)
    {
        foreach (var plan in context.Methods.Values)
        {
            if (string.Equals(plan.Symbol.Name, name, StringComparison.Ordinal))
                return plan;
        }
        throw new InvalidOperationException($"Method '{name}' was not found in MarkedContext.");
    }

    private static TNode FindFirstNode<TNode>(SyntaxNode root)
        where TNode : SyntaxNode
    {
        foreach (var node in root.DescendantNodes())
        {
            if (node is TNode match)
                return match;
        }
        throw new InvalidOperationException($"Syntax node '{typeof(TNode).Name}' was not found.");
    }
}
