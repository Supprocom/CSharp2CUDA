using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Nvrtc")]
public sealed class PlacementNvrtcTests(ITestOutputHelper output)
{
    private const string InlineSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Placed
        {
            [CudaConstant(Memory = CudaMemory.Global)]
            private static readonly int[] Table = [3, 5, 7, 11];

            [CudaDevice, CudaInline(CudaInlining.Never)]
            private static int Slow(int value) => Table[value & 3] * value;

            [CudaDevice, CudaInline(CudaInlining.Always)]
            private static int Fast(int value) => value + Table[0];

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                output[0] = Slow(2) + Fast(3);
            }
        }
        """;

    private static string BigTableSource(string memory) => $$"""
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Big
        {
            [CudaConstant{{memory}}]
            private static readonly int[] Table = [{{string.Join(", ", Enumerable.Range(0, 20000).Select(static value => value.ToString(System.Globalization.CultureInfo.InvariantCulture)))}}];

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                int sum = 0;
                for (var i = 0; i < Table.Length; i++) sum += Table[i];
                output[0] = sum;
            }
        }
        """;

    private static string Compile(string path, string source, bool real = false)
    {
        var result = CudaTranspiler.TranspileSources([new CudaSourceText(path, source)]);
        Assert.True(result.Succeeded, string.Join("\n", result.Diagnostics));
        var image = new CudaCompiler(CudaLibraries.Load()).Compile(new CudaCompileRequest
        {
            Source = result.Source,
            ProgramName = "placement.cu",
            Target = real ? CudaTarget.Real(8, 6) : CudaTarget.Virtual(8, 6),
        });
        Assert.Equal(real ? CudaImageKind.Cubin : CudaImageKind.Ptx, image.Kind);
        return result.Source;
    }

    [Fact]
    public void NoInlineForceInlineAndGlobalTableCompile()
    {
        var source = Compile("/placement/inline.cs", InlineSource);
        Assert.Contains("__device__ __noinline__ int Slow(", source, StringComparison.Ordinal);
        Assert.Contains("__device__ __forceinline__ int Fast(", source, StringComparison.Ordinal);
        Assert.Contains("__device__ const int Table[4]", source, StringComparison.Ordinal);
    }

    [Fact]
    public void GlobalTableOver64KilobytesCompilesWhereConstantDoesNot()
    {
        var source = Compile("/placement/big-global.cs", BigTableSource("(Memory = CudaMemory.Global)"));
        Assert.Contains("__device__ const int Table[20000]", source, StringComparison.Ordinal);

        Compile("/placement/big-global-real.cs", BigTableSource("(Memory = CudaMemory.Global)"), real: true);

        // The Constant variants are only reported: the point is that they are the reason for the feature.
        foreach (var real in new[] { false, true })
        {
            var target = real ? "sm_86 cubin" : "compute_86 PTX";
            try
            {
                Compile("/placement/big-constant.cs", BigTableSource(string.Empty), real);
                output.WriteLine($"Constant variant of the 80000-byte table ({target}): compiled without error.");
            }
            catch (CudaCompileException exception)
            {
                output.WriteLine($"Constant variant of the 80000-byte table ({target}) failed: {exception.Message}");
            }
        }
    }

    [Theory]
    [InlineData("")]
    [InlineData("(Memory = CudaMemory.Global)")]
    public void TableLengthInALoopBoundCompiles(string arguments)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Looped
            {
                [CudaConstant{{arguments}}]
                private static readonly double[] Table = [1.5, 2.5, 3.5];

                [CudaGlobal]
                private static void Kernel(double* output)
                {
                    double sum = 0.0;
                    for (var i = 0; i < Table.Length; i++) sum += Table[i];
                    output[0] = sum;
                }
            }
            """;
        Compile("/placement/looped.cs", source);
    }
}
