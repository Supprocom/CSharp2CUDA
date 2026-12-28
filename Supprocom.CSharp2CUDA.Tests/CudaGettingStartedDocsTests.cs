using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaGettingStartedDocsTests
{
    private const string GlobalExample = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        internal static unsafe class HelloCuda
        {
            [CudaDevice]
            private static int Add(int left, int right)
            {
                return left + right;
            }

            [CudaGlobal(Name = "hello_kernel")]
            private static void Kernel(int* output)
            {
                output[(int)threadIdx.x] = Add((int)threadIdx.x, 1);
            }
        }
        """;

    private const string MarkedClassExample = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA("cuda/HelloCuda.cu")]
        internal static unsafe class HelloCuda
        {
            [CudaGlobal(Name = "hello_kernel")]
            private static void Kernel(int* output)
            {
                output[(int)threadIdx.x] = (int)threadIdx.x + 1;
            }
        }
        """;

    private const string MarkedMethodExample = """
        using Supprocom.CSharp2CUDA;

        internal static class NumericalWork
        {
            [TranspileToCUDA]
            public static double Sum(double[] values)
            {
                double total = 0.0;
                Cuda.AnyOrder();
                for (int i = 0; i < values.Length; i++)
                    total += values[i];
                return total;
            }
        }
        """;

    [Theory]
    [InlineData(GlobalExample, false)]
    [InlineData(MarkedClassExample, true)]
    [InlineData(MarkedMethodExample, true)]
    public void GettingStartedExamplesTranspileWithoutWarnings(string source, bool attributedOnly)
    {
        var options = new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            TranspileAttributedClassesOnly = attributedOnly
        };
        var result = attributedOnly
            ? CudaTestCompiler.Transpile(source, options)
            : CudaTranspiler.Transpile(CudaTestCompiler.CreateCompilation(source), options);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => diagnostic.Severity == DiagnosticSeverity.Warning);
        Assert.DoesNotContain(
            result.Diagnostics,
            static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA058", StringComparison.Ordinal));
    }
}
