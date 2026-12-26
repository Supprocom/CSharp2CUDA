using System.Globalization;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaTranspilerPerformanceTests
{
    private const string FunctionsAttributeStub = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }
        }
        """;

    [Fact]
    public void MultiFunctionModuleIsDeterministicBetweenUncachedAndCachedRuns()
    {
        var cacheDirectory = CreateTempCacheDirectory();
        try
        {
            var compilation = CudaTestCompiler.CreateCompilation(BuildMultiFunctionSource());
            var uncached = CudaTranspiler.Transpile(
                compilation,
                new CudaTranspilationOptions
                {
                    TranspileAttributedClassesOnly = true,
                    Cache = new CudaTranspilationCacheOptions { EnableMemoryCache = false }
                });
            var cachedOptions = new CudaTranspilationOptions
            {
                TranspileAttributedClassesOnly = true,
                Cache = new CudaTranspilationCacheOptions
                {
                    EnableMemoryCache = true,
                    MaxMemoryEntries = 256,
                    DiskCacheDirectory = cacheDirectory
                }
            };
            var coldCached = CudaTranspiler.Transpile(compilation, cachedOptions);
            var warmCached = CudaTranspiler.Transpile(compilation, cachedOptions);

            Assert.True(uncached.Succeeded, FormatDiagnostics(uncached));
            Assert.True(coldCached.Succeeded, FormatDiagnostics(coldCached));
            Assert.True(warmCached.Succeeded, FormatDiagnostics(warmCached));
            Assert.Equal(uncached.Source, coldCached.Source, StringComparer.Ordinal);
            Assert.Equal(uncached.Source, warmCached.Source, StringComparer.Ordinal);
            Assert.Equal(uncached.SourceSha256, coldCached.SourceSha256, StringComparer.Ordinal);
            Assert.Equal(uncached.SourceSha256, warmCached.SourceSha256, StringComparer.Ordinal);
            Assert.Equal(2, uncached.EntryPoints.Length);
            Assert.Equal(uncached.SourceMap.Length, warmCached.SourceMap.Length);
            for (var index = 0; index < 12; index++)
            {
                Assert.Contains(
                    "Helper" + index.ToString("D2", CultureInfo.InvariantCulture) + "(",
                    uncached.Source,
                    StringComparison.Ordinal);
            }
        }
        finally
        {
            DeleteTempDirectory(cacheDirectory);
        }
    }

    [Fact]
    public async Task ConcurrentTranspilationsProduceIdenticalSourceAndHash()
    {
        var cacheDirectory = CreateTempCacheDirectory();
        try
        {
            var compilation = CudaTestCompiler.CreateCompilation(BuildMultiFunctionSource());
            var options = new CudaTranspilationOptions
            {
                TranspileAttributedClassesOnly = true,
                Cache = new CudaTranspilationCacheOptions
                {
                    EnableMemoryCache = true,
                    MaxMemoryEntries = 256,
                    DiskCacheDirectory = cacheDirectory
                }
            };

            var tasks = Enumerable.Range(0, 6)
                .Select(_ => Task.Run(() => CudaTranspiler.Transpile(compilation, options)))
                .ToArray();
            var results = await Task.WhenAll(tasks).ConfigureAwait(true);

            var baseline = results[0];
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline));
            foreach (var result in results)
            {
                Assert.True(result.Succeeded, FormatDiagnostics(result));
                Assert.Equal(baseline.Source, result.Source, StringComparer.Ordinal);
                Assert.Equal(baseline.SourceSha256, result.SourceSha256, StringComparer.Ordinal);
            }
        }
        finally
        {
            DeleteTempDirectory(cacheDirectory);
        }
    }

    [Fact]
    public void RepeatedTranspileWithFunctionsMetadataProducesStableOutput()
    {
        var source = $$"""
            using System;
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{FunctionsAttributeStub}}

            namespace Supprocom.CSharp2CUDA.Functions
            {
                public static class FastMetadataOps
                {
                    [CudaName("my_cuda_abs")]
                    public static int MyAbs(int value) => throw new NotSupportedException();
                }
            }

            [TranspileToCUDA]
            public static unsafe class MetadataModule
            {
                [CudaGlobal(Name = "meta_kernel")]
                public static void Run(int* output, Half* halfIn, Half* halfOut, CLong a, CULong b)
                {
                    int v = FastMetadataOps.MyAbs((int)a.Value + (int)b.Value);
                    output[0] = v;
                    halfOut[0] = halfIn[0];
                }
            }
            """;

        var compilation = CudaTestCompiler.CreateCompilation(source);
        var options = new CudaTranspilationOptions { TranspileAttributedClassesOnly = true };
        var first = CudaTranspiler.Transpile(compilation, options);
        var second = CudaTranspiler.Transpile(compilation, options);

        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        Assert.Contains("my_cuda_abs(", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_fp16.h>", first.Source, StringComparison.Ordinal);
        Assert.Equal(first.Source, second.Source, StringComparer.Ordinal);
        Assert.Equal(first.SourceSha256, second.SourceSha256, StringComparer.Ordinal);
    }

    private static string BuildMultiFunctionSource()
    {
        var helpers = new StringBuilder();
        for (var index = 0; index < 12; index++)
        {
            var suffix = index.ToString("D2", CultureInfo.InvariantCulture);
            var addend = (index + 1).ToString(CultureInfo.InvariantCulture);
            helpers.AppendLine("    [CudaDevice]");
            helpers.AppendLine($"    private static int Helper{suffix}(int value) => value + {addend};");
            helpers.AppendLine();
        }
        return $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MultiKernelModule
            {
            {{helpers}}
                [CudaGlobal(Name = "kernel_a")]
                public static void KernelA(int* output, int n)
                {
                    int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                    if (i >= n) return;
                    output[i] = Helper00(i) + Helper01(i) + Helper02(i) + Helper03(i) + Helper04(i) + Helper05(i);
                }

                [CudaGlobal(Name = "kernel_b")]
                public static void KernelB(int* output, int n)
                {
                    int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                    if (i >= n) return;
                    output[i] = Helper06(i) + Helper07(i) + Helper08(i) + Helper09(i) + Helper10(i) + Helper11(i);
                }
            }
            """;
    }

    private static string CreateTempCacheDirectory() =>
        Path.Combine(Path.GetTempPath(), "csharp2cuda-perf-tests", Guid.NewGuid().ToString("N"));

    private static void DeleteTempDirectory(string path)
    {
        if (Directory.Exists(path))
            Directory.Delete(path, recursive: true);
    }

    private static string FormatDiagnostics(CudaTranspilationResult result) =>
        string.Join(
            Environment.NewLine,
            result.Diagnostics.Select(static diagnostic => diagnostic.GetMessage(CultureInfo.InvariantCulture)));
}
