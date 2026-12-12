using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Nvrtc")]
public sealed class ParameterNvrtcTests
{
    private const string Source = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Tuned
        {
            [CudaParameter] public static int Rows;
            [CudaParameter] public static double Scale = 0.5;
            [CudaParameter] public static int Width = 8;

            [CudaGlobal]
            private static void Kernel(double* output)
            {
                int* shared = Cuda.SharedArray<int>(Width);
                int* local = stackalloc int[Width];
                shared[0] = Rows;
                local[0] = Rows;
                output[0] = (shared[0] + local[0]) * Scale;
            }
        }
        """;

    [Fact]
    public void RuntimeAndBakedParametersCompile()
    {
        var result = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/params/tuned.cs", Source)],
            options: new CudaTranspilationOptions
            {
                RuntimeParameters = ["Demo.Tuned.Rows"],
                Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.Tuned.Scale"] = 0.25 },
                EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["Demo.Tuned.Kernel(double*)"] = "tuned_kernel" },
            });
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));
        Assert.Contains("__device__ __constant__ int Rows;", result.Source, StringComparison.Ordinal);
        Assert.Contains("0.25", result.Source, StringComparison.Ordinal);

        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "params.cu",
            Target = CudaTarget.Virtual(8, 6),
        });

        Assert.Equal(CudaImageKind.Ptx, image.Kind);
        Assert.Contains("Rows", System.Text.Encoding.ASCII.GetString(image.Bytes.AsSpan()), StringComparison.Ordinal);
        Assert.Contains("tuned_kernel", System.Text.Encoding.ASCII.GetString(image.Bytes.AsSpan()), StringComparison.Ordinal);
    }

    private const string AddressSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Addressed
        {
            [CudaParameter] public static int Rows;
            [CudaParameter] public static int Pad = 10;

            [CudaDevice]
            private static int Twice(in int value) => value * 2;

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                int* shared = Cuda.SharedArray<int>(Pad * 2 + 1);
                shared[0] = Twice(in Rows) + Twice(in Pad);
                output[0] = shared[0];
            }
        }
        """;

    [Fact]
    public void InArgumentsOfRuntimeAndBakedParametersCompile()
    {
        var result = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/params/addressed.cs", AddressSource)],
            options: new CudaTranspilationOptions { RuntimeParameters = ["Demo.Addressed.Rows"] });
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));
        Assert.Contains("[21]", result.Source, StringComparison.Ordinal);

        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "addressed.cu",
            Target = CudaTarget.Virtual(8, 6),
        });

        Assert.Equal(CudaImageKind.Ptx, image.Kind);
    }
}
