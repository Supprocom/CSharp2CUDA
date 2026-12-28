using System.Globalization;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodConditionalTargetTypeTests
{
    [Fact]
    public void TargetTypedConditionalLocalAssignmentEmitsBasePointerTemporary()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class S
            {
                public abstract int Score();
            }
            public sealed class Q : S
            {
                public int A;
                public Q(int a) { A = a; }
                public override int Score() => A;
            }
            public sealed class R : S
            {
                public int A;
                public int B;
                public R(int a, int b) { A = a; B = b; }
                public override int Score() => A + B;
            }
            public static class ConditionalLocalSample
            {
                [TranspileToCUDA]
                public static int Pick(int v)
                {
                    S x = v > 0 ? new Q(v) : new R(v, 2);
                    return x.Score();
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("S* c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("S* x = c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<Q>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<R>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct Q : S", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct R : S", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TargetTypedConditionalExpressionBodyReturnEmitsBasePointerTemporary()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class S
            {
                public abstract int Score();
            }
            public sealed class Q : S
            {
                public override int Score() => 1;
            }
            public sealed class R : S
            {
                public override int Score() => 2;
            }
            public static class ConditionalExpressionBodySample
            {
                private static S M(int a) => a > 0 ? new Q() : new R();

                [TranspileToCUDA]
                public static int Pick(int a) => M(a).Score();
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("__device__ S* ConditionalExpressionBodySample_M(", result.Source, StringComparison.Ordinal);
        Assert.Contains("S* c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("return c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<Q>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<R>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ExplicitBaseCastConditionalStaysIdentical()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public abstract class S
            {
                public abstract int Score();
            }
            public sealed class Q : S
            {
                public int A;
                public Q(int a) { A = a; }
                public override int Score() => A;
            }
            public sealed class R : S
            {
                public int A;
                public int B;
                public R(int a, int b) { A = a; B = b; }
                public override int Score() => A + B;
            }
            public static class ExplicitCastConditionalSample
            {
                [TranspileToCUDA]
                public static int Pick(int v)
                {
                    S x = v > 0 ? (S)new Q(v) : new R(v, 2);
                    return x.Score();
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("S* c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("((S*)(", result.Source, StringComparison.Ordinal);
        Assert.Contains("S* x = c2c_sel_", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<Q>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_new<R>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void NullableConditionalWithNullBranchStaysIdentical()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class NullableConditionalSample
            {
                [TranspileToCUDA]
                public static int Pick(int a)
                {
                    int? x = a > 0 ? 1 : null;
                    return x.GetValueOrDefault(0);
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("csharp2cuda_nullable<int> x = (((a > 0)) ? (1) : (csharp2cuda_nullable<int>{}));", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_sel_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void WideningNumericConditionalStaysIdentical()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class NumericConditionalSample
            {
                [TranspileToCUDA]
                public static long Pick(int a)
                {
                    long x = a > 0 ? 1 : 2L;
                    return x;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("long long x = (((a > 0)) ? (1) : (2LL));", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("c2c_sel_", result.Source, StringComparison.Ordinal);
    }

    private static string Format(CudaTranspilationResult result)
    {
        var sb = new StringBuilder();
        foreach (var diagnostic in result.Diagnostics)
        {
            if (sb.Length > 0)
                sb.AppendLine();
            sb.Append(diagnostic.GetMessage(CultureInfo.InvariantCulture));
        }

        return sb.ToString();
    }
}
