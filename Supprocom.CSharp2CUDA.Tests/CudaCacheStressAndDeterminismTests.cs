using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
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
    private static readonly string[] FactorRuntimeParameters = ["CacheMatrix.KernelModule.Factor"];

    [Fact]
    public void DefaultCacheAndConstructorValidationFollowApprovedContract()
    {
        Assert.NotNull(CudaTranspilationCache.Default);
        Assert.Equal(256, CudaTranspilationCache.Default.Options.MaxMemoryEntries);
        Assert.Null(CudaTranspilationCache.Default.Options.DiskCacheDirectory);
        Assert.False(CudaTranspilationCache.Default.Options.ReadOnlyDiskCache);

        Assert.ThrowsAny<ArgumentException>(static () =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = -1 }));
        Assert.ThrowsAny<ArgumentException>(static () =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                ReadOnlyDiskCache = true,
                DiskCacheDirectory = null
            }));
        Assert.ThrowsAny<ArgumentException>(static () =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                ReadOnlyDiskCache = true,
                DiskCacheDirectory = "   "
            }));

        var disabled = new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = 0 });
        var options = new CudaTranspilationOptions { Cache = disabled };
        var first = TranspileSingle("DisabledCache.cs", HandWrittenKernelSource, options: options);
        var second = TranspileSingle("DisabledCache.cs", HandWrittenKernelSource, options: options);

        AssertIdenticalResult(first, second);
        var stats = disabled.GetStatistics();
        Assert.Equal(0, stats.Misses);
        Assert.Equal(0, stats.MemoryHits);
        Assert.Equal(0, stats.DiskHits);
    }

    [Fact]
    public void ColdMemoryAndDiskCacheAreByteIdenticalForHandWrittenKernel()
    {
        var tempDir = CreateTempDirectory();
        try
        {
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(
                tempDir,
                "HandWritten.cs",
                HandWrittenKernelSource);

            var readOnlyCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 0,
                DiskCacheDirectory = tempDir,
                ReadOnlyDiskCache = true
            });
            var readOnlyDiskHit = TranspileSingle(
                "HandWritten.cs",
                HandWrittenKernelSource,
                options: new CudaTranspilationOptions { Cache = readOnlyCache });

            Assert.Equal(1, readOnlyCache.GetStatistics().DiskHits);
            Assert.NotEmpty(cold.Manifest.Kernels);
            Assert.NotEmpty(cold.Manifest.DeviceFunctions);
            Assert.NotEmpty(cold.Manifest.Structs);
            Assert.NotEmpty(cold.Manifest.Parameters);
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
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(
                tempDir,
                "MarkedParallel.cs",
                MarkedParallelLoopSource);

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
            var (cold, memoryHit, diskHit) = RunColdMemoryAndDiskCycle(
                tempDir,
                "MarkedExactSum.cs",
                MarkedExactSumSource);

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
            var sourcePath = Path.Combine(rootA, "Kernel.cs");
            var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 256,
                DiskCacheDirectory = Path.Combine(tempDir, "disk")
            });

            var baseline = TranspileSingle(
                sourcePath,
                InvalidationKernelSource,
                options: new CudaTranspilationOptions { SourceRoot = rootA, Cache = cache });
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline.Diagnostics));
            Assert.Equal(1, cache.GetStatistics().Misses);

            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, NewLine = "\r\n", Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, EmitLineDirectives = false, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootB, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, MaxInlineArrayLength = 1024, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions { SourceRoot = rootA, RequireExactMathOptions = false, Cache = cache });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions
            {
                SourceRoot = rootA,
                Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["CacheMatrix.KernelModule.Factor"] = 7 },
                Cache = cache
            });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions
            {
                SourceRoot = rootA,
                RuntimeParameters = FactorRuntimeParameters,
                Cache = cache
            });
            AssertInvalidationMissThenHit(cache, sourcePath, null, new CudaTranspilationOptions
            {
                SourceRoot = rootA,
                EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["CacheMatrix.KernelModule.Scale(int*, int)"] = "scale_renamed" },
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
            var sourcePath = Path.Combine(rootA, "Kernel.cs");
            var renamedPath = Path.Combine(rootA, "KernelRenamed.cs");
            var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 256,
                DiskCacheDirectory = Path.Combine(tempDir, "disk")
            });
            var baseOptions = new CudaTranspilationOptions { SourceRoot = rootA, Cache = cache };

            var baseline = TranspileSingle(sourcePath, InvalidationKernelSource, options: baseOptions);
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

        var first = TranspileSingle("Weights.cs", ArraySpecializationSource, options: options);
        Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));
        Assert.Contains("20", first.Source, StringComparison.Ordinal);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);

        weights[1] = 99;
        var second = TranspileSingle("Weights.cs", ArraySpecializationSource, options: options);
        Assert.True(second.Succeeded, FormatDiagnostics(second.Diagnostics));
        Assert.Contains("99", second.Source, StringComparison.Ordinal);
        Assert.NotEqual(first.Source, second.Source, StringComparer.Ordinal);
        Assert.Equal(2, cache.GetStatistics().Misses);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);

        var third = TranspileSingle("Weights.cs", ArraySpecializationSource, options: options);
        AssertIdenticalResult(second, third);
        Assert.Equal(2, cache.GetStatistics().Misses);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
    }

    [Fact]
    public void CachedEntryDoesNotRetainCompilationOrSyntaxTree()
    {
        var cache = new CudaTranspilationCache();
        var (compilationRef, treeRef, expectedSource, expectedSha) = TranspileWithEphemeralCompilation(cache);

        for (var attempt = 0; attempt < 6 && (compilationRef.TryGetTarget(out _) || treeRef.TryGetTarget(out _)); attempt++)
        {
            GC.Collect();
            GC.WaitForPendingFinalizers();
            GC.Collect();
        }

        Assert.False(compilationRef.TryGetTarget(out _));
        Assert.False(treeRef.TryGetTarget(out _));

        var freshCompilation = CudaTestCompiler.CreateCompilation(HandWrittenKernelSource, "Ephemeral.cs");
        var hit = CudaTranspiler.Transpile(freshCompilation, new CudaTranspilationOptions { Cache = cache });
        Assert.True(hit.Succeeded, FormatDiagnostics(hit.Diagnostics));
        Assert.Equal(expectedSource, hit.Source);
        Assert.Equal(expectedSha, hit.SourceSha256);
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
            var writerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 0,
                DiskCacheDirectory = tempDir
            });
            var expected = TranspileSingle(
                "CorruptTarget.cs",
                HandWrittenKernelSource,
                options: new CudaTranspilationOptions { Cache = writerCache });
            Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));

            var cacheFiles = Directory.GetFiles(tempDir, "*.cu.cache", SearchOption.AllDirectories);
            var cacheFileCount = cacheFiles.Length;
            Assert.Equal(1, cacheFileCount);
            var cacheFilePath = cacheFiles[0];
            var originalBytes = File.ReadAllBytes(cacheFilePath);
            Assert.True(originalBytes.Length > 32, $"Unexpectedly small cache file: {originalBytes.Length} bytes.");

            File.WriteAllBytes(cacheFilePath, CorruptBytes(originalBytes, mutationKind));

            var readerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 0,
                DiskCacheDirectory = tempDir
            });
            var recovered = TranspileSingle(
                "CorruptTarget.cs",
                HandWrittenKernelSource,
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
            var kernels = BuildTwelveStressKernels();
            var golden = ComputeGoldenResults(kernels);
            var sharedCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = 256,
                DiskCacheDirectory = tempDir
            });

            var outputs = RunEightConcurrentWorkers(kernels, sharedCache);

            for (var worker = 0; worker < outputs.Length; worker++)
            {
                for (var kernelIndex = 0; kernelIndex < kernels.Length; kernelIndex++)
                {
                    var actual = outputs[worker][kernelIndex];
                    Assert.NotNull(actual);
                    AssertIdenticalResult(golden[kernelIndex], actual);
                }
            }

            var stats = sharedCache.GetStatistics();
            Assert.Equal(0, stats.CorruptEntriesRejected);
            Assert.Equal(0, stats.DiskReadErrors);
            Assert.Equal(0, stats.DiskWriteErrors);
            Assert.True(stats.Misses >= kernels.Length, $"Expected at least {kernels.Length} misses, got {stats.Misses}.");
            Assert.True(stats.MemoryHits + stats.DiskHits > 0, "Expected cache hits across concurrent stress passes.");
        }
        finally
        {
            DeleteTempDirectory(tempDir);
        }
    }

    private static (CudaTranspilationResult Cold, CudaTranspilationResult MemoryHit, CudaTranspilationResult DiskHit)
        RunColdMemoryAndDiskCycle(string tempDir, string path, string source)
    {
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 256,
            DiskCacheDirectory = tempDir
        });
        var options = new CudaTranspilationOptions { Cache = cache };

        var cold = TranspileSingle(path, source, options: options);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);

        var memoryHit = TranspileSingle(path, source, options: options);
        Assert.Equal(1, cache.GetStatistics().Misses);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);

        cache.ClearMemory();
        var diskHit = TranspileSingle(path, source, options: options);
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
        var first = TranspileSingle(sourcePath, InvalidationKernelSource, compilationOptions, options);
        Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));

        var afterMiss = cache.GetStatistics();
        Assert.Equal(before.Misses + 1, afterMiss.Misses);
        Assert.Equal(before.MemoryHits, afterMiss.MemoryHits);
        Assert.Equal(before.DiskHits, afterMiss.DiskHits);

        var second = TranspileSingle(sourcePath, InvalidationKernelSource, compilationOptions, options);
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
            result.SourceSha256);
    }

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

    private static (string Path, string Source)[] BuildTwelveStressKernels()
    {
        var kernels = new (string Path, string Source)[12];
        for (var index = 0; index < 6; index++)
            kernels[index] = CreateHandWrittenStressKernel(index);
        for (var index = 6; index < 9; index++)
            kernels[index] = CreateParallelStressKernel(index);
        for (var index = 9; index < 12; index++)
            kernels[index] = CreateExactSumStressKernel(index);
        return kernels;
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

    private static CudaTranspilationResult[] ComputeGoldenResults((string Path, string Source)[] kernels)
    {
        var uncached = new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = 0 });
        var options = new CudaTranspilationOptions { Cache = uncached };
        var golden = new CudaTranspilationResult[kernels.Length];
        for (var index = 0; index < kernels.Length; index++)
        {
            golden[index] = TranspileSingle(kernels[index].Path, kernels[index].Source, options: options);
            Assert.True(golden[index].Succeeded, FormatDiagnostics(golden[index].Diagnostics));
        }
        return golden;
    }

    private static CudaTranspilationResult?[][] RunEightConcurrentWorkers(
        (string Path, string Source)[] kernels,
        CudaTranspilationCache sharedCache)
    {
        const int workerCount = 8;
        var outputs = new CudaTranspilationResult?[workerCount][];
        for (var worker = 0; worker < workerCount; worker++)
            outputs[worker] = new CudaTranspilationResult?[kernels.Length];

        var parallelOptions = new ParallelOptions { MaxDegreeOfParallelism = workerCount };
        var loopResult = Parallel.For(0, workerCount, parallelOptions, workerIndex =>
        {
            var options = new CudaTranspilationOptions { Cache = sharedCache };
            for (var round = 0; round < 2; round++)
            {
                for (var step = 0; step < kernels.Length; step++)
                {
                    var kernelIndex = (step + workerIndex) % kernels.Length;
                    outputs[workerIndex][kernelIndex] = TranspileSingle(
                        kernels[kernelIndex].Path,
                        kernels[kernelIndex].Source,
                        options: options);
                }
            }
        });

        Assert.True(loopResult.IsCompleted);
        return outputs;
    }

    private static CudaTranspilationResult TranspileSingle(
        string path,
        string source,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null) =>
        CudaTranspiler.TranspileSources(
            [new CudaSourceText(path, source)],
            compilationOptions,
            options);

    private static void AssertIdenticalResult(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));
        Assert.True(actual.Succeeded, FormatDiagnostics(actual.Diagnostics));
        Assert.Equal(expected.Source, actual.Source);
        Assert.Equal(Encoding.UTF8.GetBytes(expected.Source), Encoding.UTF8.GetBytes(actual.Source));
        Assert.Equal(expected.SourceSha256, actual.SourceSha256);
        AssertSequenceEqual(expected.EntryPoints, actual.EntryPoints);
        AssertSequenceEqual(expected.SourceMap, actual.SourceMap);
        AssertManifestEqual(expected.Manifest, actual.Manifest);
        AssertDiagnosticsEqual(expected.Diagnostics, actual.Diagnostics);
    }

    private static void AssertManifestEqual(CudaModuleManifest expected, CudaModuleManifest actual)
    {
        Assert.Equal(expected.Kernels.Length, actual.Kernels.Length);
        var kernelIndex = 0;
        foreach (var expectedKernel in expected.Kernels)
        {
            var actualKernel = actual.Kernels[kernelIndex];
            Assert.Equal(expectedKernel.CudaName, actualKernel.CudaName);
            Assert.Equal(expectedKernel.ManagedName, actualKernel.ManagedName);
            AssertSequenceEqual(expectedKernel.Parameters, actualKernel.Parameters);
            kernelIndex++;
        }

        Assert.Equal(expected.DeviceFunctions.Length, actual.DeviceFunctions.Length);
        var functionIndex = 0;
        foreach (var expectedFunction in expected.DeviceFunctions)
        {
            var actualFunction = actual.DeviceFunctions[functionIndex];
            Assert.Equal(expectedFunction.CudaName, actualFunction.CudaName);
            Assert.Equal(expectedFunction.ManagedName, actualFunction.ManagedName);
            Assert.Equal(expectedFunction.ReturnType, actualFunction.ReturnType);
            Assert.Equal(expectedFunction.Kind, actualFunction.Kind);
            AssertSequenceEqual(expectedFunction.Parameters, actualFunction.Parameters);
            functionIndex++;
        }

        AssertSequenceEqual(expected.ConstantArrays, actual.ConstantArrays);
        AssertManifestStructsEqual(expected.Structs, actual.Structs);
        AssertSequenceEqual(expected.Parameters, actual.Parameters);
    }

    private static void AssertManifestStructsEqual(
        ImmutableArray<CudaManifestStruct> expected,
        ImmutableArray<CudaManifestStruct> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedStruct in expected)
        {
            var actualStruct = actual[index];
            Assert.Equal(expectedStruct.CudaName, actualStruct.CudaName);
            Assert.Equal(expectedStruct.ManagedName, actualStruct.ManagedName);
            Assert.Equal(expectedStruct.Size, actualStruct.Size);
            Assert.Equal(expectedStruct.Alignment, actualStruct.Alignment);
            AssertSequenceEqual(expectedStruct.Fields, actualStruct.Fields);
            index++;
        }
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
