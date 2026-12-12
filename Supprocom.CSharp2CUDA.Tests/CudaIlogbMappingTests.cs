using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// .NET defines ILogB(NaN) as int.MaxValue; CUDA's ilogb gives another value, so the mapping goes through a helper.
public sealed class CudaIlogbMappingTests
{
    private const string Source = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class IlogbKernels
        {
            [CudaGlobal(Name = "ilogb_kernel")]
            private static void Kernel(double* input, float* single, int* output)
            {
                output[0] = Math.ILogB(input[0]);
                output[1] = MathF.ILogB(single[0]);
            }
        }
        """;

    [Fact]
    public void ILogBMapsToTheHelpersThatReturnIntMaxForNaN()
    {
        var result = CudaTestCompiler.Transpile(Source);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("= csharp2cuda_f64_ilogb(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.Contains("= csharp2cuda_f32_ilogb(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.Contains("return isnan(value) ? 2147483647 : ilogb(value);", result.Source, StringComparison.Ordinal);
        Assert.Contains("return isnan(value) ? 2147483647 : ilogbf(value);", result.Source, StringComparison.Ordinal);
    }
}
