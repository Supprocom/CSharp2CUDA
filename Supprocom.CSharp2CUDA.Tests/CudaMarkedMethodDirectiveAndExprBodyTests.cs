using System.Globalization;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodDirectiveAndExprBodyTests
{
    [Fact]
    public void ExpressionBodyReturningParameterArrayReportsCs2Cuda061()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class EchoSample
            {
                [TranspileToCUDA]
                public static int[] Echo(int[] values) => values;
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA061");
        Assert.Contains("only the array created for 'result' can be returned", Format(result), StringComparison.Ordinal);
    }

    [Fact]
    public void NestedLoopWithLeadingAnyOrderDirectiveCollapsesWithNonUnitStep()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            public static class DirectiveCollapseSample
            {
                [TranspileToCUDA]
                public static void Fill(double[] pixels, int width, int height)
                {
                    Cuda.AnyOrder();
                    for (int y = 0; y < height; y += 2)
                    {
                        Cuda.AnyOrder();
                        for (int x = 0; x < width; x += 2)
                        {
                            pixels[y * width + x] = 1.0;
                        }
                    }
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, Format(result));
        Assert.Contains("for (long long c2c_step_", result.Source, StringComparison.Ordinal);
        Assert.Contains("* (long long)(2)", result.Source, StringComparison.Ordinal);
        Assert.Contains("/ (long long)(2)", result.Source, StringComparison.Ordinal);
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
