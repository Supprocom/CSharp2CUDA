using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

// B8: the generated code assumes exact floating point, and the emitted guard enforces the
// compiler options that NVRTC reports through __USE_FAST_MATH__, __CUDA_PREC_DIV,
// __CUDA_PREC_SQRT and __CUDA_FTZ. --fmad has no macro and is not covered.
[Trait("Category", "Nvrtc")]
public sealed class FloatingPointGuardNvrtcTests
{
    private const string Source = """
        using System;
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Floating
        {
            [CudaGlobal]
            private static void Kernel(double* values, int count)
            {
                for (var i = 0; i < count; i++)
                    values[i] = values[i] / 3.0 + Math.Sqrt(values[i]);
            }
        }
        """;

    private static readonly string[] ExactOptions =
        ["--fmad=false", "--prec-div=true", "--prec-sqrt=true", "--ftz=false"];

    [Fact]
    public void ExactOptionsCompile()
    {
        var image = Compile(ExactOptions);

        Assert.NotEmpty(image.Bytes);
    }

    [Fact]
    public void DefaultOptionsCompile()
    {
        var result = CudaTranspiler.TranspileSources([new CudaSourceText("/guard/floating.cs", Source)]);
        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "guard.cu",
            Target = CudaTarget.Virtual(8, 6),
        });

        Assert.NotEmpty(image.Bytes);
    }

    [Theory]
    [InlineData("--use_fast_math")]
    [InlineData("--prec-div=false")]
    [InlineData("--prec-sqrt=false")]
    [InlineData("--ftz=true")]
    public void EachInexactOptionFailsWithTheGuardMessage(string badOption)
    {
        var exception = Assert.Throws<CudaCompileException>(() => Compile([badOption]));

        Assert.Contains(
            "CSharp2CUDA output requires --use_fast_math=false --prec-div=true --prec-sqrt=true --ftz=false",
            exception.Log,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("--use_fast_math")]
    [InlineData("--prec-div=false")]
    [InlineData("--prec-sqrt=false")]
    [InlineData("--ftz=true")]
    public void EachInexactOptionCompilesWhenTheRequirementIsDisabled(string badOption)
    {
        var image = Compile([badOption], requireExact: false);

        Assert.NotEmpty(image.Bytes);
    }

    private static CudaCompiledImage Compile(string[] extraOptions, bool requireExact = true)
    {
        var result = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/guard/floating.cs", Source)],
            options: new CudaTranspilationOptions { RequireExactMathOptions = requireExact });
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));
        return new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "guard.cu",
            Target = CudaTarget.Virtual(8, 6),
            Options = new CudaCompileOptions { Math = CudaMathMode.None, ExtraOptions = [.. extraOptions] },
        });
    }
}
