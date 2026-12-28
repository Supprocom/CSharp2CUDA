using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaCacheStressAndDeterminismTests
{
    private const string HandWrittenKernelSource = """
        using Supprocom.CSharp2CUDA;

        namespace CacheStress;

        public struct Pair
        {
            public int Left;
            public int Right;
        }

        public static unsafe class HandWrittenKernel
        {
            [CudaParameter]
            public static int Scale = 3;

            [CudaDevice]
            public static int Combine(Pair value) => value.Left * Scale + value.Right;

            [CudaGlobal(Name = "pair_scale")]
            public static void Run(Pair* input, int* output, int count)
            {
                int index = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (index < count)
                    output[index] = Combine(input[index]);
            }
        }
        """;

    private const string MarkedParallelLoopSource = """
        using Supprocom.CSharp2CUDA;

        namespace CacheStress;

        public static class ParallelOps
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
        """;

    private const string MarkedExactSumSource = """
        using Supprocom.CSharp2CUDA;

        namespace CacheStress;

        public static class ExactSumOps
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
        """;

    private const string InvalidationKernelSource = """
        using Supprocom.CSharp2CUDA;

        namespace CacheMatrix;

        [TranspileToCUDA]
        public static unsafe class KernelModule
        {
            [CudaParameter]
            public static int Factor = 2;

            [CudaGlobal(Name = "scale_kernel")]
            public static void Scale(int* output, int count)
            {
                int index = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (index < count)
                {
        #if EXTRA_OFFSET
                    output[index] = index * Factor + 17;
        #else
                    output[index] = index * Factor;
        #endif
                }
            }
        }
        """;

    private const string ArraySpecializationSource = """
        using Supprocom.CSharp2CUDA;

        namespace CacheArraySpec;

        public static unsafe class WeightsModule
        {
            [CudaParameter]
            public static int[] Weights = [1, 2, 3];

            [CudaGlobal(Name = "sum_weights")]
            public static void SumWeights(int* output)
            {
                int sum = 0;
                for (int i = 0; i < Weights.Length; i++)
                    sum += Weights[i];
                output[0] = sum;
            }
        }
        """;

    private static readonly string[] ExtraOffsetSymbols = ["EXTRA_OFFSET"];

    [Fact]
    public void DefaultCacheAndConstructorValidationFollowApprovedContract()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            Assert.NotNull(CudaTranspilationCache.Default);

            Assert.Throws<ArgumentOutOfRangeException>(static () =>
                new CudaTranspilationCache(-1));
            Assert.Throws<ArgumentException>(static () =>
                new CudaTranspilationCache(256, "   "));
            Assert.Throws<ArgumentException>(static () =>
                new CudaTranspilationCache(256, null, readOnlyDiskCache: true));
            Assert.Throws<ArgumentException>(static () =>
                new CudaTranspilationCache(256, "   ", readOnlyDiskCache: true));

            var sourcePath = WriteSourceFile(tempDir, "DisabledCache.cs", HandWrittenKernelSource);
            var disabled = new CudaTranspilationCache(maxMemoryEntries: 0);
            var options = new CudaTranspilationOptions { Cache = disabled };
            var first = CudaTranspiler.TranspileFile(sourcePath, options: options);
            var second = CudaTranspiler.TranspileFile(sourcePath, options: options);

            AssertIdenticalResult(first, second);
            var stats = disabled.GetStatistics();
            Assert.Equal(0, stats.Misses);
            Assert.Equal(0, stats.MemoryHits);
            Assert.Equal(0, stats.DiskHits);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void ColdMemoryAndDiskCacheAreByteIdenticalForHandWrittenKernel()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var sourcePath = WriteSourceFile(tempDir, "HandWritten.cs", HandWrittenKernelSource);
            var diskDir = Path.Combine(tempDir, "disk");
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(diskDir, sourcePath);

            var readOnlyCache = new CudaTranspilationCache(0, diskDir, readOnlyDiskCache: true);
            var readOnlyDiskHit = CudaTranspiler.TranspileFile(
                sourcePath,
                options: new CudaTranspilationOptions { Cache = readOnlyCache });

            Assert.Equal(1, readOnlyCache.GetStatistics().DiskHits);
            Assert.NotEmpty(cold.EntryPoints);
            Assert.NotEmpty(cold.SourceMap);
            AssertIdenticalResult(cold, memoryHit);
            AssertIdenticalResult(cold, diskHit);
            AssertIdenticalResult(cold, readOnlyDiskHit);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void ColdMemoryAndDiskCacheAreByteIdenticalForMarkedParallelLoop()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var sourcePath = WriteSourceFile(tempDir, "MarkedParallel.cs", MarkedParallelLoopSource);
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(
                Path.Combine(tempDir, "disk"),
                sourcePath);

            Assert.Contains("csharp2cuda_thread()", cold.Source, StringComparison.Ordinal);
            Assert.Contains("csharp2cuda_threads()", cold.Source, StringComparison.Ordinal);
            Assert.NotEmpty(cold.EntryPoints);
            AssertIdenticalResult(cold, memoryHit);
            AssertIdenticalResult(cold, diskHit);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void ColdMemoryAndDiskCacheAreByteIdenticalForMarkedExactSum()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var sourcePath = WriteSourceFile(tempDir, "MarkedExactSum.cs", MarkedExactSumSource);
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(
                Path.Combine(tempDir, "disk"),
                sourcePath);

            Assert.Contains("struct csharp2cuda_f64_rule", cold.Source, StringComparison.Ordinal);
            Assert.Equal(1, CountDiagnosticsById(cold.Diagnostics, "CS2CUDA062"));
            Assert.Equal(1, CountDiagnosticsById(memoryHit.Diagnostics, "CS2CUDA062"));
            Assert.Equal(1, CountDiagnosticsById(diskHit.Diagnostics, "CS2CUDA062"));
            AssertIdenticalResult(cold, memoryHit);
            AssertIdenticalResult(cold, diskHit);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void InvalidationMatrixMutatingTranspilationOptionsCausesCacheMiss()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var rootA = Path.GetFullPath(Path.Combine(tempDir, "rootA"));
            var rootB = Path.GetFullPath(Path.Combine(tempDir, "rootB"));
            var sourcePath = WriteSourceFile(rootA, "Kernel.cs", InvalidationKernelSource);
            var cache = new CudaTranspilationCache(
                maxMemoryEntries: 256,
                diskCacheDirectory: Path.Combine(tempDir, "disk"));

            var baseline = CudaTranspiler.TranspileFile(
                sourcePath,
                options: new CudaTranspilationOptions { SourceRoot = rootA, Cache = cache });
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline.Diagnostics));
            Assert.Equal(1, cache.GetStatistics().Misses);

            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, NewLine = "\r\n", Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, EmitLineDirectives = false, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootB, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, RequireExactMathOptions = false, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, TranspileAttributedClassesOnly = true, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions
            {
                SourceRoot = rootA,
                Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["CacheMatrix.KernelModule.Factor"] = 7 },
                Cache = cache
            });
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void InvalidationMatrixMutatingCompilationInputsCausesCacheMiss()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var rootA = Path.GetFullPath(Path.Combine(tempDir, "rootA"));
            var sourcePath = WriteSourceFile(rootA, "Kernel.cs", InvalidationKernelSource);
            var renamedPath = WriteSourceFile(rootA, "KernelRenamed.cs", InvalidationKernelSource);
            var cache = new CudaTranspilationCache(
                maxMemoryEntries: 256,
                diskCacheDirectory: Path.Combine(tempDir, "disk"));
            var baseOptions = new CudaTranspilationOptions { SourceRoot = rootA, Cache = cache };

            var baseline = CudaTranspiler.TranspileFile(sourcePath, options: baseOptions);
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline.Diagnostics));
            Assert.Equal(1, cache.GetStatistics().Misses);

            var withSymbol = AssertInvalidationMissThenHit(
                cache,
                sourcePath,
                new CudaFileCompilationOptions { PreprocessorSymbols = ExtraOffsetSymbols },
                baseOptions);
            Assert.Contains("17", withSymbol.Source, StringComparison.Ordinal);

            AssertInvalidationMissThenHit(
                cache,
                sourcePath,
                new CudaFileCompilationOptions { LanguageVersion = "13.0" },
                baseOptions);

            var withRenamedPath = AssertInvalidationMissThenHit(
                cache,
                renamedPath,
                null,
                baseOptions);
            Assert.Contains("KernelRenamed.cs", withRenamedPath.Source, StringComparison.Ordinal);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void MutatingSpecializationArrayAfterTranspileCausesCacheMiss()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var sourcePath = WriteSourceFile(tempDir, "Weights.cs", ArraySpecializationSource);
            var cache = new CudaTranspilationCache();
            int[] weights = [10, 20, 30];
            var options = new CudaTranspilationOptions
            {
                Specializations = new Dictionary<string, object>(StringComparer.Ordinal)
                {
                    ["CacheArraySpec.WeightsModule.Weights"] = weights
                },
                Cache = cache
            };

            var first = CudaTranspiler.TranspileFile(sourcePath, options: options);
            Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));
            Assert.Contains("20", first.Source, StringComparison.Ordinal);
            Assert.Equal(1, cache.GetStatistics().Misses);
            Assert.Equal(0, cache.GetStatistics().MemoryHits);

            weights[1] = 99;
            var second = CudaTranspiler.TranspileFile(sourcePath, options: options);
            Assert.True(second.Succeeded, FormatDiagnostics(second.Diagnostics));
            Assert.Contains("99", second.Source, StringComparison.Ordinal);
            Assert.NotEqual(first.Source, second.Source, StringComparer.Ordinal);
            Assert.Equal(2, cache.GetStatistics().Misses);
            Assert.Equal(0, cache.GetStatistics().MemoryHits);

            var third = CudaTranspiler.TranspileFile(sourcePath, options: options);
            AssertIdenticalResult(second, third);
            Assert.Equal(2, cache.GetStatistics().Misses);
            Assert.Equal(1, cache.GetStatistics().MemoryHits);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void CachedEntryDoesNotRetainCompilationOrSyntaxTree()
    {
        var cache = new CudaTranspilationCache();
        var (compilationRef, treeRef, expectedSource, expectedSha) = TranspileWithEphemeralCompilation(cache);

        for (var attempt = 0; attempt < 6; attempt++)
        {
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
            if (!IsAlive(compilationRef) && !IsAlive(treeRef))
                break;
        }

        Assert.False(IsAlive(compilationRef));
        Assert.False(IsAlive(treeRef));

        var freshCompilation = CudaTestCompiler.CreateCompilation(HandWrittenKernelSource, "Ephemeral.cs");
        var hit = CudaTranspiler.Transpile(freshCompilation, new CudaTranspilationOptions { Cache = cache });
        Assert.True(hit.Succeeded, FormatDiagnostics(hit.Diagnostics));
        Assert.Equal(expectedSource, hit.Source);
        Assert.Equal(expectedSha, Sha256Hex(hit.Source));
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
    }

    [Theory]
    [InlineData("empty")]
    [InlineData("truncated-10")]
    [InlineData("flipped-magic")]
    [InlineData("flipped-header-digest")]
    [InlineData("flipped-payload")]
    [InlineData("flipped-trailing-digest")]
    [InlineData("trailing-garbage")]
    public void CorruptionFuzzMatrixRejectsCorruptDiskEntriesAndFailsOpen(string mutationKind)
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var sourcePath = WriteSourceFile(tempDir, "CorruptTarget.cs", HandWrittenKernelSource);
            var diskDir = Path.Combine(tempDir, "disk");
            var writerCache = new CudaTranspilationCache(maxMemoryEntries: 0, diskCacheDirectory: diskDir);
            var expected = CudaTranspiler.TranspileFile(
                sourcePath,
                options: new CudaTranspilationOptions { Cache = writerCache });
            Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));

            var cacheFiles = Directory.GetFiles(diskDir, "*.cu.cache", SearchOption.AllDirectories);
            var cacheFileCount = cacheFiles.Length;
            Assert.Equal(1, cacheFileCount);
            var cacheFilePath = cacheFiles[0];
            var originalBytes = File.ReadAllBytes(cacheFilePath);
            Assert.True(originalBytes.Length > 32, $"Unexpectedly small cache file: {originalBytes.Length} bytes.");

            File.WriteAllBytes(cacheFilePath, CorruptBytes(originalBytes, mutationKind));

            var readerCache = new CudaTranspilationCache(maxMemoryEntries: 0, diskCacheDirectory: diskDir);
            var recovered = CudaTranspiler.TranspileFile(
                sourcePath,
                options: new CudaTranspilationOptions { Cache = readerCache });

            var stats = readerCache.GetStatistics();
            Assert.Equal(1, stats.CorruptEntriesRejected);
            Assert.Equal(0, stats.DiskHits);
            Assert.Equal(1, stats.Misses);
            AssertIdenticalResult(expected, recovered);
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    [Fact]
    public void MultiThreadedStressAcrossEightTasksAndTwelveKernelsIsByteIdentical()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var kernelPaths = WriteTwelveStressKernels(Path.Combine(tempDir, "src"));
            var golden = ComputeGoldenResults(kernelPaths);
            var sharedCache = new CudaTranspilationCache(
                maxMemoryEntries: 256,
                diskCacheDirectory: Path.Combine(tempDir, "disk"));

            var outputs = RunEightConcurrentWorkers(kernelPaths, sharedCache);

            foreach (var workerOutputs in outputs)
            {
                var kernelIndex = 0;
                foreach (var actual in workerOutputs)
                {
                    Assert.NotNull(actual);
                    AssertIdenticalResult(golden[kernelIndex], actual);
                    kernelIndex++;
                }
            }

            var stats = sharedCache.GetStatistics();
            Assert.Equal(0, stats.CorruptEntriesRejected);
            Assert.Equal(0, stats.DiskReadErrors);
            Assert.Equal(0, stats.DiskWriteErrors);
            Assert.True(stats.Misses >= kernelPaths.Length, $"Expected at least {kernelPaths.Length} misses, got {stats.Misses}.");
            Assert.True(stats.MemoryHits + stats.DiskHits > 0, "Expected cache hits across concurrent stress passes.");
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    private static (CudaTranspilationResult Cold, CudaTranspilationResult MemoryHit, CudaTranspilationResult DiskHit)
        RunColdMemoryAndDiskCycle(string diskDir, string sourcePath)
    {
        var cache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var options = new CudaTranspilationOptions { Cache = cache };

        var cold = CudaTranspiler.TranspileFile(sourcePath, options: options);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);

        var memoryHit = CudaTranspiler.TranspileFile(sourcePath, options: options);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);

        cache.ClearMemory();
        var diskHit = CudaTranspiler.TranspileFile(sourcePath, options: options);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.Equal(1, cache.GetStatistics().DiskHits);
        return (cold, memoryHit, diskHit);
    }

    private static CudaTranspilationResult AssertInvalidationMissThenHit(
        CudaTranspilationCache cache,
        string sourcePath,
        CudaFileCompilationOptions? compilationOptions,
        CudaTranspilationOptions options)
    {
        var before = cache.GetStatistics();
        var first = CudaTranspiler.TranspileFile(sourcePath, compilationOptions, options);
        Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));

        var afterMiss = cache.GetStatistics();
        Assert.Equal(before.Misses + 1, afterMiss.Misses);
        Assert.Equal(before.MemoryHits, afterMiss.MemoryHits);
        Assert.Equal(before.DiskHits, afterMiss.DiskHits);

        var second = CudaTranspiler.TranspileFile(sourcePath, compilationOptions, options);
        var afterHit = cache.GetStatistics();
        Assert.Equal(afterMiss.Misses, afterHit.Misses);
        Assert.Equal(afterMiss.MemoryHits + 1, afterHit.MemoryHits);
        AssertIdenticalResult(first, second);
        return first;
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (
        WeakReference<CSharpCompilation> CompilationRef,
        WeakReference<SyntaxTree> TreeRef,
        string Source,
        string SourceSha256) TranspileWithEphemeralCompilation(CudaTranspilationCache cache)
    {
        var compilation = CudaTestCompiler.CreateCompilation(HandWrittenKernelSource, "Ephemeral.cs");
        var tree = compilation.SyntaxTrees[0];
        var result = CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { Cache = cache });
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Equal(1, cache.GetStatistics().Misses);
        return (
            new WeakReference<CSharpCompilation>(compilation),
            new WeakReference<SyntaxTree>(tree),
            result.Source,
            Sha256Hex(result.Source));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static bool IsAlive<T>(WeakReference<T> reference)
        where T : class =>
        reference.TryGetTarget(out _);

    private static byte[] CorruptBytes(byte[] original, string mutationKind) => mutationKind switch
    {
        "empty" => [],
        "truncated-10" => original[..Math.Min(10, original.Length)],
        "flipped-magic" => FlipByte(original, 0),
        "flipped-header-digest" => FlipByte(original, Math.Min(16, original.Length - 1)),
        "flipped-payload" => FlipByte(original, original.Length / 2),
        "flipped-trailing-digest" => FlipByte(original, original.Length - 1),
        "trailing-garbage" => AppendByte(original, 0xA5),
        _ => throw new ArgumentOutOfRangeException(nameof(mutationKind), mutationKind, "Unknown mutation kind.")
    };

    private static byte[] FlipByte(byte[] original, int index)
    {
        var mutated = new byte[original.Length];
        original.AsSpan().CopyTo(mutated);
        mutated[index] ^= 0xFF;
        return mutated;
    }

    private static byte[] AppendByte(byte[] original, byte value)
    {
        var extended = new byte[original.Length + 1];
        original.AsSpan().CopyTo(extended);
        extended[^1] = value;
        return extended;
    }

    private static string[] WriteTwelveStressKernels(string sourceDirectory)
    {
        var paths = new string[12];
        for (var index = 0; index < 6; index++)
        {
            var (name, source) = CreateHandWrittenStressKernel(index);
            paths[index] = WriteSourceFile(sourceDirectory, name, source);
        }
        for (var index = 6; index < 9; index++)
        {
            var (name, source) = CreateParallelStressKernel(index);
            paths[index] = WriteSourceFile(sourceDirectory, name, source);
        }
        for (var index = 9; index < 12; index++)
        {
            var (name, source) = CreateExactSumStressKernel(index);
            paths[index] = WriteSourceFile(sourceDirectory, name, source);
        }
        return paths;
    }

    private static (string Path, string Source) CreateHandWrittenStressKernel(int index)
    {
        var id = index.ToString(CultureInfo.InvariantCulture);
        var factor = (index + 2).ToString(CultureInfo.InvariantCulture);
        return (
            $"StressHandWritten{id}.cs",
            $$"""
            using Supprocom.CSharp2CUDA;

            namespace StressKernels;

            public static unsafe class HandKernel{{id}}
            {
                [CudaDevice]
                public static int Transform(int x) => x * {{factor}} + {{id}};

                [CudaGlobal(Name = "stress_hand_{{id}}")]
                public static void Run(int* output, int n)
                {
                    int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                    if (i < n)
                        output[i] = Transform(i);
                }
            }
            """);
    }

    private static (string Path, string Source) CreateParallelStressKernel(int index)
    {
        var id = index.ToString(CultureInfo.InvariantCulture);
        return (
            $"StressParallel{id}.cs",
            $$"""
            using Supprocom.CSharp2CUDA;

            namespace StressKernels;

            public static class ParallelKernel{{id}}
            {
                [TranspileToCUDA]
                public static double[] Scale{{id}}(double[] values, double gain)
                {
                    var output = new double[values.Length];
                    for (int i = 0; i < values.Length; i++)
                        output[i] = values[i] * gain + {{id}}.0;
                    return output;
                }
            }
            """);
    }

    private static (string Path, string Source) CreateExactSumStressKernel(int index)
    {
        var id = index.ToString(CultureInfo.InvariantCulture);
        return (
            $"StressExactSum{id}.cs",
            $$"""
            using Supprocom.CSharp2CUDA;

            namespace StressKernels;

            public static class ExactSumKernel{{id}}
            {
                [TranspileToCUDA]
                public static double Sum{{id}}(double[] values)
                {
                    double sum = {{id}}.0;
                    for (int i = 0; i < values.Length; i++)
                        sum += values[i];
                    return sum;
                }
            }
            """);
    }

    private static CudaTranspilationResult[] ComputeGoldenResults(string[] kernelPaths)
    {
        var uncached = new CudaTranspilationCache(maxMemoryEntries: 0);
        var options = new CudaTranspilationOptions { Cache = uncached };
        var golden = new CudaTranspilationResult[kernelPaths.Length];
        var index = 0;
        foreach (var kernelPath in kernelPaths)
        {
            var result = CudaTranspiler.TranspileFile(kernelPath, options: options);
            Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
            golden[index++] = result;
        }
        return golden;
    }

    private static CudaTranspilationResult?[][] RunEightConcurrentWorkers(
        string[] kernelPaths,
        CudaTranspilationCache sharedCache)
    {
        const int workerCount = 8;
        var outputs = new CudaTranspilationResult?[workerCount][];
        foreach (ref var workerOutputs in outputs.AsSpan())
            workerOutputs = new CudaTranspilationResult?[kernelPaths.Length];

        var parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = workerCount };
        var loopResult = Parallel.For(0, workerCount, parallelOptions, workerIndex =>
        {
            var options = new CudaTranspilationOptions { Cache = sharedCache };
            for (var round = 0; round < 2; round++)
            {
                for (var step = 0; step < kernelPaths.Length; step++)
                {
                    var kernelIndex = (step + workerIndex) % kernelPaths.Length;
                    outputs[workerIndex][kernelIndex] = CudaTranspiler.TranspileFile(
                        kernelPaths[kernelIndex],
                        options: options);
                }
            }
        });

        Assert.True(loopResult.IsCompleted);
        return outputs;
    }

    private static string WriteSourceFile(string directory, string fileName, string source)
    {
        _ = Directory.CreateDirectory(directory);
        var fullPath = Path.GetFullPath(Path.Combine(directory, fileName));
        File.WriteAllText(fullPath, source, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));
        return fullPath;
    }

    private static void AssertIdenticalResult(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));
        Assert.True(actual.Succeeded, FormatDiagnostics(actual.Diagnostics));
        Assert.Equal(expected.Source, actual.Source);
        Assert.Equal(Encoding.UTF8.GetBytes(expected.Source), Encoding.UTF8.GetBytes(actual.Source));
        Assert.Equal(Sha256Hex(expected.Source), Sha256Hex(actual.Source));
        Assert.Equal(expected.RequestedOutputPath, actual.RequestedOutputPath);
        AssertSequenceEqual(expected.EntryPoints, actual.EntryPoints);
        AssertSequenceEqual(expected.SourceMap, actual.SourceMap);
        AssertDiagnosticsEqual(expected.Diagnostics, actual.Diagnostics);
    }

    private static void AssertDiagnosticsEqual(
        ImmutableArray<Diagnostic> expected,
        ImmutableArray<Diagnostic> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedDiagnostic in expected)
        {
            var actualDiagnostic = actual[index];
            Assert.Equal(expectedDiagnostic.Id, actualDiagnostic.Id);
            Assert.Equal(expectedDiagnostic.Severity, actualDiagnostic.Severity);
            Assert.Equal(
                expectedDiagnostic.GetMessage(CultureInfo.InvariantCulture),
                actualDiagnostic.GetMessage(CultureInfo.InvariantCulture));
            Assert.Equal(
                expectedDiagnostic.Location.GetLineSpan().Path,
                actualDiagnostic.Location.GetLineSpan().Path);
            Assert.Equal(
                expectedDiagnostic.Location.GetLineSpan().StartLinePosition,
                actualDiagnostic.Location.GetLineSpan().StartLinePosition);
            index++;
        }
    }

    private static void AssertSequenceEqual<T>(ImmutableArray<T> expected, ImmutableArray<T> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedItem in expected)
        {
            Assert.Equal(expectedItem, actual[index]);
            index++;
        }
    }

    private static int CountDiagnosticsById(ImmutableArray<Diagnostic> diagnostics, string id)
    {
        var count = 0;
        foreach (var diagnostic in diagnostics)
        {
            if (string.Equals(diagnostic.Id, id, StringComparison.Ordinal))
                count++;
        }
        return count;
    }

    private static string Sha256Hex(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string FormatDiagnostics(ImmutableArray<Diagnostic> diagnostics)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }

    private static string CreateTempDirectory()
    {
        var path = Path.Combine(
            Path.GetTempPath(),
            "c2c-cache-stress-" + Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture));
        Directory.CreateDirectory(path);
        return path;
    }

    private static void DeleteTempDirectory(string path)
    {
        if (!Directory.Exists(path))
            return;
        try
        {
            Directory.Delete(path, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
