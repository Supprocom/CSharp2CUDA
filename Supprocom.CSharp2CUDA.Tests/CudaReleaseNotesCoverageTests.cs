using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaReleaseNotesCoverageTests : IDisposable
{
    private static readonly string[] MemoryWarningIds =
    [
        "CS2CUDA055",
        "CS2CUDA056",
        "CS2CUDA057",
        "CS2CUDA058",
        "CS2CUDA059",
        "CS2CUDA060"
    ];

    private const string OobKernelSource = """
        using System;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        public static unsafe class OobKernel
        {
            [CudaGlobal]
            public static void Run(int* result)
            {
                Span<int> lanes = sharedArray<int>("lanes_buf", 16);
                lanes[16] = 3;
                result[(int)threadIdx.x] = lanes[0];
            }
        }
        """;

    private const string RaceKernelSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        public static unsafe class RaceKernel
        {
            [CudaGlobal]
            public static void Run(int* result)
            {
                result[0] = (int)threadIdx.x;
            }
        }
        """;

    private const string QualifiersModuleSource = """
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        public static unsafe class QualifiersModule
        {
            [CudaDeviceMemory] private static int DevCounter = 1;
            [CudaManaged] private static int ManagedValue = 2;
            [CudaConstant] private static float ConstBias = 1.5f;

            [CudaDevice, CudaAsm("add.u32 %0, %1, %2;")]
            private static void AddPtx(
                [CudaAsmOperand("=r")] out uint d,
                [CudaAsmOperand("r")] uint a,
                [CudaAsmOperand("r")] uint b) => d = a + b;

            [CudaLaunchBounds(128)]
            [CudaGlobal(Name = "qual_k")]
            public static void Run([CudaRestrict] float* output, in int scale)
            {
                uint sum;
                AddPtx(out sum, (uint)DevCounter, (uint)ManagedValue);
                Cuda.Unroll(2);
                for (int i = 0; i < 4; i++)
                    output[(int)threadIdx.x + i] = ConstBias + (float)(sum + (uint)(scale * i));
            }
        }
        """;

    private const string TileModuleSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static class TileModule
        {
            [CudaTileMemory] private static int TileSlot;

            [CudaGlobal(Name = "tile_k", Tile = true)]
            public static void Run() { TileSlot = 1; }
        }
        """;

    private const string ModernModuleSource = """
        using System;
        using System.Runtime.CompilerServices;
        using System.Threading;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace ReleaseNotesDemo;

        [TranspileToCUDA]
        public static unsafe class ModernModule
        {
            private static readonly int FixedScale = 7;
            [CudaParameter] public static int Factor = 999;

            [CudaDevice, MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static int ConvertBits(float value) => BitConverter.SingleToInt32Bits(value);

            [CudaGlobal(Name = "modern_k")]
            public static void Run(int* data, int* output, float f, int n)
            {
                Span<int> scratch = stackalloc int[n];
                ReadOnlySpan<byte> greeting = "hi"u8;
                int observed = Volatile.Read(ref data[0]);
                int cmp = observed.CompareTo(FixedScale);
                scratch[0] = ConvertBits(f) + cmp + greeting[0] + greeting[1] + Factor;
                if (n > 0)
                    goto finish;
                scratch[0] = 0;
            finish:
                output[(int)threadIdx.x] = scratch[0];
            }
        }
        """;

    private const string CachedKernelSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class CachedKernel
        {
            [CudaGlobal(Name = "cached_k")]
            public static void Run(int* output, int index)
            {
                output[index] = 7;
            }
        }
        """;

    private readonly List<string> tempDirectories = [];

    public void Dispose()
    {
        foreach (ref readonly var directory in CollectionsMarshal.AsSpan(tempDirectories))
        {
            if (Directory.Exists(directory))
                Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void MarkedMethodParallelLoopAndAnyOrderTranslate()
    {
        const string parallelSource = """
            using Supprocom.CSharp2CUDA;
            public static class ParallelSamples
            {
                [TranspileToCUDA]
                public static double[] Scale(double[] values, double factor)
                {
                    var output = new double[values.Length];
                    for (int i = 0; i < values.Length; i++) output[i] = values[i] * factor;
                    return output;
                }
            }
            """;
        const string scatterSource = """
            using Supprocom.CSharp2CUDA;
            public static class ScatterSamples
            {
                [TranspileToCUDA]
                public static void Scatter(double[] target, int[] index, double[] values)
                {
                    Cuda.AnyOrder();
                    for (int i = 0; i < index.Length; i++) target[index[i]] = values[i];
                }
            }
            """;

        var parallel = CudaTestCompiler.Transpile(parallelSource);
        var scatter = CudaTestCompiler.Transpile(scatterSource);

        Assert.True(parallel.Succeeded, FormatDiagnostics(parallel.Diagnostics));
        Assert.Contains("extern \"C\" __global__ void Scale(", parallel.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", parallel.Source, StringComparison.Ordinal);
        Assert.True(scatter.Succeeded, FormatDiagnostics(scatter.Diagnostics));
        Assert.Contains("extern \"C\" __global__ void Scatter(", scatter.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_thread()", scatter.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(scatter.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA052", StringComparison.Ordinal));
    }

    [Fact]
    public void MemorySafetyWarningsCS2CUDA055Through060Fire()
    {
        foreach (var id in MemoryWarningIds)
        {
            var matches = CudaDiagnostics.All.Where(d => string.Equals(d.Id, id, StringComparison.Ordinal)).ToArray();
            Assert.True(matches.Length is 1, $"Expected one descriptor for {id}.");
            Assert.Equal(DiagnosticSeverity.Warning, matches[0].DefaultSeverity);
            Assert.True(matches[0].IsEnabledByDefault);
        }

        var oob = CudaTestCompiler.Transpile(OobKernelSource);
        var race = CudaTestCompiler.Transpile(RaceKernelSource);

        Assert.True(oob.Succeeded, FormatDiagnostics(oob.Diagnostics));
        Assert.Contains(oob.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA055", StringComparison.Ordinal) && d.Severity == DiagnosticSeverity.Warning);
        Assert.True(race.Succeeded, FormatDiagnostics(race.Diagnostics));
        Assert.Contains(race.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA058", StringComparison.Ordinal) && d.Severity == DiagnosticSeverity.Warning);
    }

    [Fact]
    public void ExactMathGuardDefaultAndOptOutWorkOnBothGlobalAndMarked()
    {
        const string globalSource = """
            using Supprocom.CSharp2CUDA;
            [TranspileToCUDA]
            public static unsafe class GlobalExact
            {
                [CudaGlobal] public static void Run(double* output) { output[0] = 1.0; }
            }
            """;
        const string markedSource = """
            using Supprocom.CSharp2CUDA;
            public static class MarkedExact
            {
                [TranspileToCUDA] public static double DoubleIt(double x) => x * 2.0;
            }
            """;

        var optOut = new CudaTranspilationOptions { RequireExactMathOptions = false };
        var globalStrict = CudaTestCompiler.Transpile(globalSource);
        var globalRelaxed = CudaTestCompiler.Transpile(globalSource, optOut);
        var markedStrict = CudaTestCompiler.Transpile(markedSource);
        var markedRelaxed = CudaTestCompiler.Transpile(markedSource, optOut);

        Assert.True(globalStrict.Succeeded, FormatDiagnostics(globalStrict.Diagnostics));
        Assert.Contains("#error", globalStrict.Source, StringComparison.Ordinal);
        Assert.Contains("__USE_FAST_MATH__", globalStrict.Source, StringComparison.Ordinal);
        Assert.True(globalRelaxed.Succeeded, FormatDiagnostics(globalRelaxed.Diagnostics));
        Assert.DoesNotContain("#error", globalRelaxed.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__USE_FAST_MATH__", globalRelaxed.Source, StringComparison.Ordinal);

        Assert.True(markedStrict.Succeeded, FormatDiagnostics(markedStrict.Diagnostics));
        Assert.Contains("#error", markedStrict.Source, StringComparison.Ordinal);
        Assert.Contains("__USE_FAST_MATH__", markedStrict.Source, StringComparison.Ordinal);
        Assert.True(markedRelaxed.Succeeded, FormatDiagnostics(markedRelaxed.Diagnostics));
        Assert.DoesNotContain("#error", markedRelaxed.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__USE_FAST_MATH__", markedRelaxed.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CudaQualifiersMemorySpacesAndInlinePtxTranslate()
    {
        var noLines = new CudaTranspilationOptions { EmitLineDirectives = false };
        var main = CudaTestCompiler.Transpile(QualifiersModuleSource, noLines);
        var tile = CudaTestCompiler.Transpile(TileModuleSource, noLines);

        Assert.True(main.Succeeded, FormatDiagnostics(main.Diagnostics));
        Assert.Contains("__restrict__", main.Source, StringComparison.Ordinal);
        Assert.Contains("#pragma unroll 2", main.Source, StringComparison.Ordinal);
        Assert.Contains("__launch_bounds__(128)", main.Source, StringComparison.Ordinal);
        Assert.Contains("const __grid_constant__ int scale", main.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ int DevCounter = 1;", main.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ __managed__ int ManagedValue = 2;", main.Source, StringComparison.Ordinal);
        Assert.Contains("__constant__ float ConstBias = 1.5f;", main.Source, StringComparison.Ordinal);
        Assert.Contains("asm(\"add.u32 %0, %1, %2;\" : \"=r\"(*d) : \"r\"(a), \"r\"(b));", main.Source, StringComparison.Ordinal);

        Assert.True(tile.Succeeded, FormatDiagnostics(tile.Diagnostics));
        Assert.Contains("__tile__ int TileSlot;", tile.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ModernCSharpFeaturesTranslate()
    {
        var options = new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal)
            {
                ["ReleaseNotesDemo.ModernModule.Factor"] = 777
            }
        };

        var result = CudaTestCompiler.Transpile(ModernModuleSource, options);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__forceinline__", result.Source, StringComparison.Ordinal);
        Assert.Contains("__float_as_int(", result.Source, StringComparison.Ordinal);
        Assert.Contains("int volatile*", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto ", result.Source, StringComparison.Ordinal);
        Assert.Contains("alloca(", result.Source, StringComparison.Ordinal);
        Assert.Contains("{ 0x68, 0x69 }", result.Source, StringComparison.Ordinal);
        Assert.Contains("777", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("999", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void MemoryAndDiskCachingProduceByteIdenticalCuda()
    {
        var tempDir = CreateTempDirectory();
        var cacheDir = Path.Combine(tempDir, "disk-cache");
        var sourcePath = Path.Combine(tempDir, "CachedKernel.cs");
        File.WriteAllText(sourcePath, CachedKernelSource + "\n", new UTF8Encoding(false));

        var cache = new CudaTranspilationCache(maxMemoryEntries: 16, diskCacheDirectory: cacheDir);
        var options = new CudaTranspilationOptions { Cache = cache, SourceRoot = tempDir };

        var cold = CudaTranspiler.TranspileFiles([sourcePath], options: options);
        Assert.True(cold.Succeeded, FormatDiagnostics(cold.Diagnostics));
        AssertCacheStats(cache, misses: 1, memoryHits: 0, diskHits: 0);

        var memoryHit = CudaTranspiler.TranspileFiles([sourcePath], options: options);
        Assert.True(memoryHit.Succeeded, FormatDiagnostics(memoryHit.Diagnostics));
        AssertCacheStats(cache, misses: 1, memoryHits: 1, diskHits: 0);
        Assert.Equal(cold.Source, memoryHit.Source, StringComparer.Ordinal);

        var freshCache = new CudaTranspilationCache(maxMemoryEntries: 16, diskCacheDirectory: cacheDir);
        var freshOptions = new CudaTranspilationOptions { Cache = freshCache, SourceRoot = tempDir };
        var diskHit = CudaTranspiler.TranspileFiles([sourcePath], options: freshOptions);
        Assert.True(diskHit.Succeeded, FormatDiagnostics(diskHit.Diagnostics));
        AssertCacheStats(freshCache, misses: 0, memoryHits: 0, diskHits: 1);
        Assert.Equal(cold.Source, diskHit.Source, StringComparer.Ordinal);
    }

    private static void AssertCacheStats(CudaTranspilationCache cache, long misses, long memoryHits, long diskHits)
    {
        var stats = cache.GetStatistics();
        Assert.Equal(misses, stats.Misses);
        Assert.Equal(memoryHits, stats.MemoryHits);
        Assert.Equal(diskHits, stats.DiskHits);
    }

    private string CreateTempDirectory()
    {
        var directory = Path.Combine(Path.GetTempPath(), "c2c-relnotes-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        tempDirectories.Add(directory);
        return directory;
    }

    private static string FormatDiagnostics(ImmutableArray<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics);
}
