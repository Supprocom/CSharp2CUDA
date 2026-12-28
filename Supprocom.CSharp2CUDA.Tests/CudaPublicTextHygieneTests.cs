using System.Globalization;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed partial class CudaPublicTextHygieneTests
{
    private const string ExpectedExactMathGuard = """
        #if defined(__CUDACC_RTC__) || defined(__CUDACC__)
        #if __USE_FAST_MATH__ || !__CUDA_PREC_DIV || !__CUDA_PREC_SQRT || __CUDA_FTZ
        #error "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false"
        #endif
        #endif
        """;

    private const string ForbiddenOldNamespaceFragment = "emul" + "at";

    [GeneratedRegex(@"\b(?:Slice|Wave|Patch|Batch)\s*[0-9A-Za-z]+", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture, matchTimeoutMilliseconds: 1000)]
    private static partial Regex StageNameRegex();

    [Fact]
    public void AllDiagnosticDescriptorsContainNoStageNamesOrOldNamespace()
    {
        foreach (var descriptor in CudaDiagnostics.All)
        {
            AssertNoStageNameOrOldNamespace(descriptor.Id + " Title", descriptor.Title.ToString(CultureInfo.InvariantCulture));
            AssertNoStageNameOrOldNamespace(descriptor.Id + " MessageFormat", descriptor.MessageFormat.ToString(CultureInfo.InvariantCulture));
            AssertNoStageNameOrOldNamespace(descriptor.Id + " Description", descriptor.Description.ToString(CultureInfo.InvariantCulture));
        }
    }

    [Fact]
    public void RepresentativeOutputsContainNoStageNames()
    {
        var globalResult = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
            [TranspileToCUDA]
            public static unsafe class GlobalSample
            {
                [CudaGlobal]
                public static void Add(float* a, float* b, float* o)
                {
                    int i = (int)threadIdx.x;
                    o[i] = a[i] + b[i];
                }
            }
            """);
        Assert.True(globalResult.Succeeded, Format(globalResult));
        AssertCleanResult("global", globalResult);

        var singleThreadResult = CudaTestCompiler.Transpile("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class SingleSample
            {
                [TranspileToCUDA]
                public static double SqrtAdd(double a, double b) => Math.Sqrt(a + b);
            }
            """);
        Assert.True(singleThreadResult.Succeeded, Format(singleThreadResult));
        Assert.Contains("//   execution: runs on one thread", singleThreadResult.Source, StringComparison.Ordinal);
        AssertCleanResult("single-thread", singleThreadResult);

        AssertParallelAndCooperativeOutputsAreClean();
    }

    private static void AssertParallelAndCooperativeOutputsAreClean()
    {
        var parallelResult = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class ParallelSample
            {
                [TranspileToCUDA]
                public static double[] Scale(double[] values, double factor)
                {
                    var output = new double[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        output[i] = values[i] * factor;
                    return output;
                }
            }
            """);
        Assert.True(parallelResult.Succeeded, Format(parallelResult));
        Assert.Contains("//   execution: runs on all threads", parallelResult.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("cooperative launch", parallelResult.Source, StringComparison.Ordinal);
        AssertCleanResult("parallel", parallelResult);

        var cooperativeResult = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            public static class CooperativeSample
            {
                [TranspileToCUDA]
                public static double Sum(double[] values)
                {
                    double sum = 0.0;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }
            }
            """);
        Assert.True(cooperativeResult.Succeeded, Format(cooperativeResult));
        Assert.Contains("//   execution: runs on all threads; needs a cooperative launch", cooperativeResult.Source, StringComparison.Ordinal);
        Assert.Contains("//   memory: device memory for arrays, lists and sums; the first 16 bytes are used by the kernel", cooperativeResult.Source, StringComparison.Ordinal);
        AssertCleanResult("cooperative", cooperativeResult);
    }

    [Fact]
    public void RepresentativeThrowingOutputAndRefusalsContainNoStageNames()
    {
        var throwingResult = CudaTestCompiler.Transpile("""
            using System;
            using Supprocom.CSharp2CUDA;
            public static class ThrowingSample
            {
                [TranspileToCUDA]
                public static int First(int[] values)
                {
                    ArgumentNullException.ThrowIfNull(values);
                    return values[0];
                }
            }
            """);
        Assert.True(throwingResult.Succeeded, Format(throwingResult));
        AssertCleanResult("throwing", throwingResult);

        AssertRefusalClean("interlocked-refused", "Interlocked on 'uint' has no CUDA translation", """
            using System.Threading;
            using Supprocom.CSharp2CUDA;
            public static class InterlockedSample
            {
                [TranspileToCUDA]
                public static uint Bump(uint x) => Interlocked.Increment(ref x);
            }
            """);
        AssertRefusalClean("helper-seq-refused", "a helper method can't return a sequence", """
            using Supprocom.CSharp2CUDA;
            public static class HelperSeqSample
            {
                private static int[] Make(int n) => new int[n];
                [TranspileToCUDA]
                public static int First(int n) => Make(n)[0];
            }
            """);
        AssertRefusalClean("return-param-refused", "only the array created for 'result' can be returned", """
            using Supprocom.CSharp2CUDA;
            public static class ReturnParamSample
            {
                [TranspileToCUDA]
                public static int[] Echo(int[] values) { return values; }
            }
            """);
        AssertRefusalClean("linq-set-refused", "has no CUDA translation", """
            using System.Linq;
            using Supprocom.CSharp2CUDA;
            public static class LinqSetSample
            {
                [TranspileToCUDA]
                public static int[] Unique(int[] values) => values.Distinct().ToArray();
            }
            """);
    }

    private static void AssertRefusalClean(string label, string expectedText, string source)
    {
        var refused = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(refused, "CS2CUDA061");
        Assert.Contains(expectedText, Format(refused), StringComparison.Ordinal);
        AssertCleanResult(label, refused);
    }

    [Fact]
    public void MarkedMethodMatchesGlobalExactMathGuard()
    {
        const string globalSource = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
            [TranspileToCUDA]
            public static unsafe class GlobalFloat
            {
                [CudaGlobal]
                public static void Add(float* a, float* b, float* o)
                {
                    int i = (int)threadIdx.x;
                    o[i] = a[i] + b[i];
                }
            }
            """;
        const string markedSource = """
            using Supprocom.CSharp2CUDA;
            public static class MarkedFloat
            {
                [TranspileToCUDA]
                public static float Add(float a, float b) => a + b;
            }
            """;

        var withGuardOptions = new CudaTranspilationOptions { RequireExactMathOptions = true };
        var withoutGuardOptions = new CudaTranspilationOptions { RequireExactMathOptions = false };

        var globalWith = CudaTestCompiler.Transpile(globalSource, withGuardOptions);
        var markedWith = CudaTestCompiler.Transpile(markedSource, withGuardOptions);
        Assert.True(globalWith.Succeeded, Format(globalWith));
        Assert.True(markedWith.Succeeded, Format(markedWith));
        Assert.Contains(ExpectedExactMathGuard, globalWith.Source, StringComparison.Ordinal);
        Assert.Contains(ExpectedExactMathGuard, markedWith.Source, StringComparison.Ordinal);

        var globalWithout = CudaTestCompiler.Transpile(globalSource, withoutGuardOptions);
        var markedWithout = CudaTestCompiler.Transpile(markedSource, withoutGuardOptions);
        Assert.True(globalWithout.Succeeded, Format(globalWithout));
        Assert.True(markedWithout.Succeeded, Format(markedWithout));
        Assert.DoesNotContain("#error", globalWithout.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("#error", markedWithout.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ExactApprovedDiagnosticMessagesForQualifierDiagnostics()
    {
        var restrictResult = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class RestrictBad
            {
                [CudaGlobal]
                public static void K([CudaRestrict] int n) { _ = n; }
            }
            """);
        var d65 = AssertSingleDiagnostic(restrictResult, "CS2CUDA065");
        Assert.Equal("'n' is not a pointer, so it cannot use [CudaRestrict]", d65.GetMessage(CultureInfo.InvariantCulture));
    }

    [Fact]
    public void ExactApprovedDiagnosticMessagesForLoopDirectives()
    {
        var unrollPlacement = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class UnrollBad
            {
                [CudaGlobal]
                public static void K(int* a)
                {
                    Cuda.Unroll();
                    a[0] = 1;
                }
            }
            """);
        var d66Placement = AssertSingleDiagnostic(unrollPlacement, "CS2CUDA066");
        Assert.Equal("Cuda.Unroll must stand directly before a loop, once", d66Placement.GetMessage(CultureInfo.InvariantCulture));

        var unrollArg = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class UnrollZeroBad
            {
                [CudaGlobal]
                public static void K(int* a)
                {
                    Cuda.Unroll(0);
                    for (int i = 0; i < 4; i++)
                        a[i] = i;
                }
            }
            """);
        var d66Arg = AssertSingleDiagnostic(unrollArg, "CS2CUDA066");
        Assert.Equal("Cuda.Unroll takes no argument or a constant of 1 or more", d66Arg.GetMessage(CultureInfo.InvariantCulture));

        var anyOrderBad = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class AnyOrderBad
            {
                [CudaGlobal]
                public static void K(int* a)
                {
                    Cuda.AnyOrder();
                    for (int i = 0; i < 4; i++)
                        a[i] = i;
                }
            }
            """);
        var d66AnyOrder = AssertSingleDiagnostic(anyOrderBad, "CS2CUDA066");
        Assert.Equal("Cuda.AnyOrder works only in a method with [TranspileToCUDA]", d66AnyOrder.GetMessage(CultureInfo.InvariantCulture));
    }

    private static void AssertCleanResult(string label, CudaTranspilationResult result)
    {
        if (!string.IsNullOrEmpty(result.Source))
            AssertNoStageNameOrOldNamespace(label + " Source", result.Source);
        foreach (var diagnostic in result.Diagnostics)
            AssertNoStageNameOrOldNamespace(label + " " + diagnostic.Id, diagnostic.GetMessage(CultureInfo.InvariantCulture));
    }

    private static void AssertNoStageNameOrOldNamespace(string label, string text)
    {
        var match = StageNameRegex().Match(text);
        Assert.False(match.Success, $"{label} matched forbidden stage-name pattern '{match.Value}' in: {text}");
        Assert.DoesNotContain(ForbiddenOldNamespaceFragment, text, StringComparison.OrdinalIgnoreCase);
    }

    private static Diagnostic AssertSingleDiagnostic(CudaTranspilationResult result, string id)
    {
        Assert.False(result.Succeeded);
        Diagnostic? found = null;
        var count = 0;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (string.Equals(diagnostic.Id, id, StringComparison.Ordinal))
            {
                found = diagnostic;
                count++;
            }
        }
        Assert.True(count == 1, $"Expected exactly one {id}, got {count}: {Format(result)}");
        return found!;
    }

    private static string Format(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static d => d.ToString()));
}
