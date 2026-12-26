using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaTranspilationCacheTests : IDisposable
{
    private readonly string tempDirectory = Path.Combine(
        Path.GetTempPath(),
        string.Concat("c2c-cache-tests-", Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture)));

    public void Dispose()
    {
        try
        {
            if (Directory.Exists(tempDirectory))
                Directory.Delete(tempDirectory, recursive: true);
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    [Fact]
    public void ConstructorRejectsInvalidSettingsAndSupportsZeroMemoryEntries()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = -5 }));
        Assert.Throws<ArgumentException>(() =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions { ReadOnlyDiskCache = true }));
        Assert.Throws<ArgumentException>(() =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                DiskCacheDirectory = "   ",
                ReadOnlyDiskCache = true
            }));
        Assert.Throws<ArgumentException>(() =>
            new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = " \t " }));

        var disabled = new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = 0 });
        Assert.Equal(0, disabled.Options.MaxMemoryEntries);
        var source = SimpleKernel("output[0] = 1;");
        var options = new CudaTranspilationOptions { Cache = disabled };
        Assert.True(CudaTranspiler.TranspileSources([source], options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileSources([source], options: options).Succeeded);
        Assert.Equal(0, disabled.GetStatistics().MemoryHits);
        Assert.Equal(0, disabled.GetStatistics().Misses);

        Assert.Equal(256, CudaTranspilationCache.Default.Options.MaxMemoryEntries);
        Assert.Null(CudaTranspilationCache.Default.Options.DiskCacheDirectory);
    }

    [Fact]
    public void MemoryCacheHitReturnsByteIdenticalResult()
    {
        var cache = new CudaTranspilationCache();
        var source = SimpleKernel("int idx = 0; output[idx] = 42;");
        var options = new CudaTranspilationOptions { Cache = cache };

        var first = CudaTranspiler.TranspileSources([source], options: options);
        var second = CudaTranspiler.TranspileSources([source], options: options);

        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        AssertSameResult(first, second);
        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(1, stats.MemoryHits);
        Assert.Equal(0, stats.DiskHits);
    }

    [Fact]
    public void MemoryHitAttachesWarningLocationToCallerSyntaxTree()
    {
        var cache = new CudaTranspilationCache();
        var options = new CudaTranspilationOptions { Cache = cache, TranspileAttributedClassesOnly = true };
        var comp1 = CudaTestCompiler.CreateCompilation(RichModuleSource, "warn.cs");
        var comp2 = CudaTestCompiler.CreateCompilation(RichModuleSource, "warn.cs");

        var first = CudaTranspiler.Transpile(comp1, options);
        var second = CudaTranspiler.Transpile(comp2, options);

        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        var firstWarn = first.Diagnostics.First(static d => string.Equals(d.Id, "CS2CUDA058", StringComparison.Ordinal));
        var secondWarn = second.Diagnostics.First(static d => string.Equals(d.Id, "CS2CUDA058", StringComparison.Ordinal));
        Assert.True(ReferenceEquals(firstWarn.Location.SourceTree, comp1.SyntaxTrees[0]));
        Assert.True(ReferenceEquals(secondWarn.Location.SourceTree, comp2.SyntaxTrees[0]));
        Assert.False(ReferenceEquals(secondWarn.Location.SourceTree, comp1.SyntaxTrees[0]));
        Assert.Equal(firstWarn.Location.SourceSpan, secondWarn.Location.SourceSpan);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
    }

    [Fact]
    public void CacheDoesNotRetainCompilationOrSyntaxTree()
    {
        var cache = new CudaTranspilationCache();
        var (compRef, treeRef) = TranspileAndReturnWeakReferences(cache);

        GC.Collect();
        GC.WaitForPendingFinalizers();
        GC.Collect();

        Assert.False(compRef.TryGetTarget(out _));
        Assert.False(treeRef.TryGetTarget(out _));
        Assert.Equal(1, cache.GetStatistics().Misses);

        var replay = CudaTranspiler.Transpile(
            CudaTestCompiler.CreateCompilation(RichModuleSource, "gc.cs"),
            new CudaTranspilationOptions { Cache = cache, TranspileAttributedClassesOnly = true });
        Assert.True(replay.Succeeded, FormatDiagnostics(replay));
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static (WeakReference<CSharpCompilation> Compilation, WeakReference<SyntaxTree> Tree)
        TranspileAndReturnWeakReferences(CudaTranspilationCache cache)
    {
        var compilation = CudaTestCompiler.CreateCompilation(RichModuleSource, "gc.cs");
        var tree = compilation.SyntaxTrees[0];
        var result = CudaTranspiler.Transpile(
            compilation,
            new CudaTranspilationOptions { Cache = cache, TranspileAttributedClassesOnly = true });
        Assert.True(result.Succeeded, FormatDiagnostics(result));
        return (new WeakReference<CSharpCompilation>(compilation), new WeakReference<SyntaxTree>(tree));
    }

    private const string RichModuleSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        public struct Pair
        {
            public int A;
            public int B;
        }

        [TranspileToCUDA("custom_out.cu")]
        public static unsafe class KernelModule
        {
            [CudaParameter] public static int Factor = 3;

            [CudaDevice(Name = "helper")]
            public static int Helper(int x) => x + Factor;

            [CudaGlobal(Name = "k")]
            public static void K(int* output, Pair p)
            {
                output[0] = Helper(p.A + p.B);
            }
        }
        """;

    [Fact]
    public void DiskCacheHitAcrossSeparateInstancesPreservesAllPropertiesIncludingOutputPath()
    {
        var diskDir = CreateSubdirectory("disk-roundtrip");
        var compA = CudaTestCompiler.CreateCompilation(RichModuleSource, "module.cs");
        var compB = CudaTestCompiler.CreateCompilation(RichModuleSource, "module.cs");
        var compC = CudaTestCompiler.CreateCompilation(RichModuleSource, "module.cs");
        var cacheA = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var optsA = new CudaTranspilationOptions { Cache = cacheA, TranspileAttributedClassesOnly = true };
        var first = CudaTranspiler.Transpile(compA, optsA);
        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.Equal("custom_out.cu", first.RequestedOutputPath);
        Assert.Contains(first.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA058", StringComparison.Ordinal));
        Assert.Equal(1, cacheA.GetStatistics().Misses);

        var cacheB = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var optsB = new CudaTranspilationOptions { Cache = cacheB, TranspileAttributedClassesOnly = true };
        var second = CudaTranspiler.Transpile(compB, optsB);
        var third = CudaTranspiler.Transpile(compC, optsB);

        Assert.True(second.Succeeded, FormatDiagnostics(second));
        AssertSameResult(first, second);
        AssertSameResult(first, third);
        var statsB = cacheB.GetStatistics();
        Assert.Equal(0, statsB.Misses);
        Assert.Equal(1, statsB.DiskHits);
        Assert.Equal(1, statsB.MemoryHits);
        Assert.Equal(0, statsB.CorruptEntriesRejected);
        Assert.Equal(0, statsB.DiskReadErrors);
        Assert.Equal(0, statsB.DiskWriteErrors);
    }

    [Fact]
    public void CacheInvalidatesOnSourcePathAndFormattingOptions()
    {
        var cache = new CudaTranspilationCache();
        var rootDir = CreateSubdirectory("root-fmt");
        var pathA = Path.Combine(rootDir, "a.cs");
        var pathB = Path.Combine(rootDir, "b.cs");
        var baseSource = ParameterizedKernel("1");
        long misses = 0;

        ExpectMiss(cache, new CudaSourceText(pathA, baseSource), ref misses);
        ExpectMiss(cache, new CudaSourceText(pathA, ParameterizedKernel("2")), ref misses);
        ExpectMiss(cache, new CudaSourceText(pathB, baseSource), ref misses);
        ExpectMiss(cache, new CudaSourceText(pathA, baseSource), ref misses,
            transpilationOptions: new CudaTranspilationOptions { NewLine = "\r\n", Cache = cache });
        ExpectMiss(cache, new CudaSourceText(pathA, baseSource), ref misses,
            transpilationOptions: new CudaTranspilationOptions { EmitLineDirectives = false, Cache = cache });
        ExpectMiss(cache, new CudaSourceText(pathA, baseSource), ref misses,
            transpilationOptions: new CudaTranspilationOptions { SourceRoot = rootDir, Cache = cache });
    }

    [Fact]
    public void CacheInvalidatesOnSpecializationAndCompilationOptions()
    {
        var cache = new CudaTranspilationCache();
        var source = new CudaSourceText("kernel.cs", ParameterizedKernel("1"));
        long misses = 0;

        ExpectMiss(cache, source, ref misses);
        ExpectMiss(cache, source, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.KernelModule.Factor"] = 5 },
            Cache = cache
        });
        ExpectMiss(cache, source, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            RuntimeParameters = ["Demo.KernelModule.Factor"],
            Cache = cache
        });
        ExpectMiss(cache, source, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            EntryPointNames = new Dictionary<string, string>(StringComparer.Ordinal) { ["Demo.KernelModule.K"] = "k_alt" },
            Cache = cache
        });
        ExpectMiss(cache, source, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            RequireExactMathOptions = false,
            Cache = cache
        });
        ExpectMiss(cache, source, ref misses,
            compilationOptions: new CudaFileCompilationOptions { PreprocessorSymbols = ["ALT_BRANCH"] });
        ExpectMiss(cache, source, ref misses,
            compilationOptions: new CudaFileCompilationOptions { LanguageVersion = "13.0" });
    }

    [Fact]
    public void CacheInvalidatesOnRoslynOptionsAndSkipsSyntaxTreeOptionsProvider()
    {
        var cache = new CudaTranspilationCache();
        var options = new CudaTranspilationOptions { Cache = cache };
        var baseComp = CudaTestCompiler.CreateCompilation(SimpleKernel("output[0] = 1;").Text, "opts.cs");

        Assert.True(CudaTranspiler.Transpile(baseComp, options).Succeeded);
        Assert.Equal(1, cache.GetStatistics().Misses);

        var metadataComp = baseComp.WithOptions(baseComp.Options.WithMetadataImportOptions(MetadataImportOptions.All));
        Assert.True(CudaTranspiler.Transpile(metadataComp, options).Succeeded);
        Assert.Equal(2, cache.GetStatistics().Misses);

        var checkedComp = baseComp.WithOptions(baseComp.Options.WithOverflowChecks(true));
        var checkedResult = CudaTranspiler.Transpile(checkedComp, options);
        Assert.False(checkedResult.Succeeded);
        Assert.Contains(checkedResult.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA012", StringComparison.Ordinal));
        Assert.Equal(3, cache.GetStatistics().Misses);

        var providerComp = baseComp.WithOptions(
            baseComp.Options.WithSyntaxTreeOptionsProvider(new TestSyntaxTreeOptionsProvider()));
        Assert.True(CudaTranspiler.Transpile(providerComp, options).Succeeded);
        Assert.True(CudaTranspiler.Transpile(providerComp, options).Succeeded);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
        Assert.Equal(3, cache.GetStatistics().Misses);
    }

    [Fact]
    public void CacheKeyDistinguishesIntFromUIntAndMutatedSpecializationArrays()
    {
        var scalarIntOpts = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.KernelModule.Factor"] = 1 }
        };
        var scalarUIntOpts = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.KernelModule.Factor"] = 1u }
        };
        var scalarComp = CudaTestCompiler.CreateCompilation(ParameterizedKernel("1"), "scalar.cs");
        Assert.True(CudaTranspilationCacheKey.TryCompute(scalarComp, scalarIntOpts, out var scalarIntKey));
        Assert.True(CudaTranspilationCacheKey.TryCompute(scalarComp, scalarUIntOpts, out var scalarUIntKey));
        Assert.NotEqual(scalarIntKey, scalarUIntKey);

        var comp = CudaTestCompiler.CreateCompilation(ArrayKernelSource, "arr.cs");
        var intOpts = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.ArrayModule.Weights"] = new[] { 1, 2 } }
        };
        var uintOpts = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.ArrayModule.Weights"] = new[] { 1u, 2u } }
        };
        Assert.True(CudaTranspilationCacheKey.TryCompute(comp, intOpts, out var intKey));
        Assert.True(CudaTranspilationCacheKey.TryCompute(comp, uintOpts, out var uintKey));
        Assert.NotEqual(intKey, uintKey);

        var cache = new CudaTranspilationCache();
        var weights = new[] { 1, 2 };
        var opts = new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.ArrayModule.Weights"] = weights },
            Cache = cache,
            TranspileAttributedClassesOnly = true
        };

        var first = CudaTranspiler.Transpile(comp, opts);
        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.Contains("1, 2", first.Source, StringComparison.Ordinal);
        Assert.Equal(1, cache.GetStatistics().Misses);

        weights[0] = 99;
        var second = CudaTranspiler.Transpile(comp, opts);
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        Assert.Contains("99, 2", second.Source, StringComparison.Ordinal);
        Assert.Equal(2, cache.GetStatistics().Misses);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);

        var third = CudaTranspiler.Transpile(comp, opts);
        Assert.True(third.Succeeded, FormatDiagnostics(third));
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
    }

    [Fact]
    public void CorruptTruncatedAndMalformedDiskEntriesFailOpenAndIncrementCounter()
    {
        var diskDir = CreateSubdirectory("corrupt");
        var source = SimpleKernel("output[0] = 7;");
        var seedCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var expected = CudaTranspiler.TranspileSources([source], options: new CudaTranspilationOptions { Cache = seedCache });
        Assert.True(expected.Succeeded, FormatDiagnostics(expected));

        var files = Directory.GetFiles(diskDir, "*.cu.cache");
        Assert.Equal(1, files.Length);
        var cacheFile = files[0];
        var flipped = File.ReadAllBytes(cacheFile);
        flipped[^1] ^= 0x55;

        var corruptPayloads = new byte[][]
        {
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            flipped,
            WrapEnvelope(Encoding.UTF8.GetBytes("{not-valid-json")),
            WrapEnvelope(Encoding.UTF8.GetBytes("{}"))
        };

        foreach (var corrupt in corruptPayloads)
        {
            File.WriteAllBytes(cacheFile, corrupt);
            var reader = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
            var actual = CudaTranspiler.TranspileSources([source], options: new CudaTranspilationOptions { Cache = reader });
            Assert.True(actual.Succeeded, FormatDiagnostics(actual));
            Assert.Equal(expected.Source, actual.Source);
            Assert.Equal(expected.SourceSha256, actual.SourceSha256);
            var stats = reader.GetStatistics();
            Assert.Equal(1, stats.CorruptEntriesRejected);
            Assert.Equal(0, stats.DiskHits);
            Assert.Equal(1, stats.Misses);
        }
    }

    [Fact]
    public void UnwritableDiskDirectoryFailsOpenCountsErrorsAndEmitsWarning()
    {
        Directory.CreateDirectory(tempDirectory);
        var blocker = Path.Combine(tempDirectory, "regular-file");
        File.WriteAllText(blocker, "not a directory");

        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = blocker });
        var result = CudaTranspiler.TranspileSources(
            [SimpleKernel("output[0] = 9;")],
            options: new CudaTranspilationOptions { Cache = cache });

        Assert.True(result.Succeeded, FormatDiagnostics(result));
        var warning = result.Diagnostics.FirstOrDefault(static d => string.Equals(d.Id, "CS2CUDA074", StringComparison.Ordinal));
        Assert.NotNull(warning);
        Assert.Equal(DiagnosticSeverity.Warning, warning.Severity);
        Assert.Equal("Cache directory cannot be used", warning.Descriptor.Title.ToString(CultureInfo.InvariantCulture));
        Assert.Contains(blocker, warning.GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        Assert.False(string.IsNullOrWhiteSpace(cache.LastDiskError));
        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.True(stats.DiskReadErrors >= 1);
        Assert.True(stats.DiskWriteErrors >= 1);
    }

    [Fact]
    public void ReadOnlyDiskCacheReadsExistingEntriesWithoutWritingNewOnes()
    {
        var diskDir = CreateSubdirectory("readonly");
        var sourceA = SimpleKernel("output[0] = 10;");
        var sourceB = SimpleKernel("output[0] = 20;");

        var writer = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var expectedA = CudaTranspiler.TranspileSources([sourceA], options: new CudaTranspilationOptions { Cache = writer });
        Assert.True(expectedA.Succeeded, FormatDiagnostics(expectedA));
        Assert.Equal(1, Directory.GetFiles(diskDir, "*.cu.cache").Length);

        var reader = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            DiskCacheDirectory = diskDir,
            ReadOnlyDiskCache = true
        });
        var options = new CudaTranspilationOptions { Cache = reader };
        var actualA = CudaTranspiler.TranspileSources([sourceA], options: options);
        var actualB = CudaTranspiler.TranspileSources([sourceB], options: options);

        Assert.True(actualA.Succeeded, FormatDiagnostics(actualA));
        Assert.True(actualB.Succeeded, FormatDiagnostics(actualB));
        Assert.Equal(expectedA.Source, actualA.Source);
        Assert.Equal(1, Directory.GetFiles(diskDir, "*.cu.cache").Length);
        var stats = reader.GetStatistics();
        Assert.Equal(1, stats.DiskHits);
        Assert.Equal(1, stats.Misses);
        Assert.Equal(0, stats.DiskWriteErrors);
    }

    [Fact]
    public void ConcurrentAccessProducesIdenticalOutputWithoutExceptions()
    {
        var diskDir = CreateSubdirectory("concurrent");
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var options = new CudaTranspilationOptions { Cache = cache };
        var disabledCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = 0 });
        var sources = new[]
        {
            SimpleKernel("output[0] = 1;"),
            SimpleKernel("output[0] = 2;"),
            SimpleKernel("output[0] = 3;"),
            SimpleKernel("output[0] = 4;")
        };
        var expected = new string[sources.Length];
        for (var i = 0; i < sources.Length; i++)
        {
            var baseline = CudaTranspiler.TranspileSources(
                [sources[i]],
                options: new CudaTranspilationOptions { Cache = disabledCache });
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline));
            expected[i] = baseline.SourceSha256;
        }

        const int workers = 8;
        var results = new CudaTranspilationResult[workers];
        _ = Parallel.For(0, workers, index =>
            results[index] = CudaTranspiler.TranspileSources([sources[index % sources.Length]], options: options));

        for (var i = 0; i < workers; i++)
        {
            Assert.True(results[i].Succeeded, FormatDiagnostics(results[i]));
            Assert.Equal(expected[i % sources.Length], results[i].SourceSha256);
        }
        var stats = cache.GetStatistics();
        Assert.Equal(workers, stats.MemoryHits + stats.DiskHits + stats.Misses);
        Assert.Equal(0, stats.DiskReadErrors);
        Assert.Equal(0, stats.DiskWriteErrors);
        Assert.Equal(0, stats.CorruptEntriesRejected);
    }

    [Fact]
    public void BoundedMemoryCacheEvictsOldestEntries()
    {
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { MaxMemoryEntries = 2 });
        var options = new CudaTranspilationOptions { Cache = cache };
        var k1 = SimpleKernel("output[0] = 1;");
        var k2 = SimpleKernel("output[0] = 2;");
        var k3 = SimpleKernel("output[0] = 3;");
        var k4 = SimpleKernel("output[0] = 4;");

        Assert.True(CudaTranspiler.TranspileSources([k1], options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileSources([k2], options: options).Succeeded);
        Assert.Equal(2, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileSources([k1], options: options).Succeeded);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.True(CudaTranspiler.TranspileSources([k3], options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileSources([k4], options: options).Succeeded);
        Assert.Equal(4, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileSources([k3], options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileSources([k4], options: options).Succeeded);
        Assert.Equal(3, cache.GetStatistics().MemoryHits);
        Assert.True(CudaTranspiler.TranspileSources([k2], options: options).Succeeded);
        Assert.Equal(5, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileSources([k1], options: options).Succeeded);
        Assert.Equal(6, cache.GetStatistics().Misses);
    }

    [Fact]
    public void ErrorsAndNonTranspilerWarningsAreNotCached()
    {
        var diskDir = CreateSubdirectory("uncached");
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var options = new CudaTranspilationOptions { Cache = cache };

        var errorSource = SimpleKernel("output[0] = missingIdentifier;");
        Assert.False(CudaTranspiler.TranspileSources([errorSource], options: options).Succeeded);
        Assert.False(CudaTranspiler.TranspileSources([errorSource], options: options).Succeeded);

        var warningSource = SimpleKernel("int unusedLocal = 1; output[0] = 2;");
        var warnFirst = CudaTranspiler.TranspileSources([warningSource], options: options);
        var warnSecond = CudaTranspiler.TranspileSources([warningSource], options: options);
        Assert.True(warnFirst.Succeeded, FormatDiagnostics(warnFirst));
        Assert.True(warnSecond.Succeeded, FormatDiagnostics(warnSecond));
        Assert.Contains(warnFirst.Diagnostics, static d => string.Equals(d.Id, "CS0219", StringComparison.Ordinal));
        Assert.Contains(warnSecond.Diagnostics, static d => string.Equals(d.Id, "CS0219", StringComparison.Ordinal));
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);
        Assert.Equal(4, cache.GetStatistics().Misses);
        Assert.False(Directory.Exists(diskDir) && Directory.GetFiles(diskDir, "*.cu.cache").Length > 0);
    }

    [Fact]
    public void ClearMemoryEmptiesMemoryCacheWithoutDeletingDiskCache()
    {
        var diskDir = CreateSubdirectory("clear");
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions { DiskCacheDirectory = diskDir });
        var options = new CudaTranspilationOptions { Cache = cache };
        var source = SimpleKernel("output[0] = 77;");

        Assert.True(CudaTranspiler.TranspileSources([source], options: options).Succeeded);
        cache.ClearMemory();
        Assert.True(CudaTranspiler.TranspileSources([source], options: options).Succeeded);

        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(1, stats.DiskHits);
        Assert.Equal(0, stats.MemoryHits);
    }

    [Fact]
    public void DiskOnlyCacheUsesDiskWithoutStoringInMemory()
    {
        var diskDir = CreateSubdirectory("disk-only");
        var source = SimpleKernel("output[0] = 99;");
        var cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var options = new CudaTranspilationOptions { Cache = cache };

        var first = CudaTranspiler.TranspileSources([source], options: options);
        var second = CudaTranspiler.TranspileSources([source], options: options);
        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(1, Directory.GetFiles(diskDir, "*.cu.cache").Length);
        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(0, stats.MemoryHits);
        Assert.Equal(1, stats.DiskHits);
    }

    private const string ArrayKernelSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        public static unsafe class ArrayModule
        {
            [CudaParameter] public static int[] Weights = [1, 2];

            [CudaGlobal(Name = "k")]
            public static void K(int* output)
            {
                output[0] = Weights[0] + Weights[1];
            }
        }
        """;

    private static void ExpectMiss(
        CudaTranspilationCache cache,
        CudaSourceText source,
        ref long expectedMisses,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? transpilationOptions = null)
    {
        var result = CudaTranspiler.TranspileSources(
            [source],
            compilationOptions,
            transpilationOptions ?? new CudaTranspilationOptions { Cache = cache });
        Assert.True(result.Succeeded, FormatDiagnostics(result));
        expectedMisses++;
        Assert.Equal(expectedMisses, cache.GetStatistics().Misses);
    }

    private string CreateSubdirectory(string name)
    {
        var path = Path.Combine(tempDirectory, name);
        _ = Directory.CreateDirectory(path);
        return path;
    }

    private static CudaSourceText SimpleKernel(string body, string path = "kernel.cs") =>
        new(
            path,
            $$"""
            using Supprocom.CSharp2CUDA;

            namespace Demo;

            public static unsafe class KernelModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(int* output)
                {
                    {{body}}
                }
            }
            """);

    private static string ParameterizedKernel(string value) =>
        $$"""
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        public static unsafe class KernelModule
        {
            [CudaParameter] public static int Factor = {{value}};

            [CudaGlobal(Name = "k")]
            public static void K(int* output)
            {
        #if ALT_BRANCH
                output[0] = Factor + 1;
        #else
                output[0] = Factor;
        #endif
            }
        }
        """;

    private static byte[] WrapEnvelope(byte[] payload)
    {
        ReadOnlySpan<byte> magic = "C2CCACHE\x01"u8;
        var buffer = new byte[magic.Length + SHA256.HashSizeInBytes + payload.Length];
        magic.CopyTo(buffer);
        _ = SHA256.HashData(payload, buffer.AsSpan(magic.Length, SHA256.HashSizeInBytes));
        payload.CopyTo(buffer.AsSpan(magic.Length + SHA256.HashSizeInBytes));
        return buffer;
    }

    private static void AssertSameResult(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.Equal(expected.Source, actual.Source);
        Assert.Equal(expected.SourceSha256, actual.SourceSha256);
        Assert.Equal(expected.RequestedOutputPath, actual.RequestedOutputPath);
        Assert.Equal(expected.EntryPoints, actual.EntryPoints);
        Assert.Equal(expected.SourceMap, actual.SourceMap);
        AssertManifestEqual(expected.Manifest, actual.Manifest);
        Assert.Equal(expected.Diagnostics.Length, actual.Diagnostics.Length);

        var index = 0;
        foreach (var expectedDiag in expected.Diagnostics)
        {
            var actualDiag = actual.Diagnostics[index++];
            Assert.Equal(expectedDiag.Id, actualDiag.Id);
            Assert.Equal(expectedDiag.Severity, actualDiag.Severity);
            Assert.Equal(
                expectedDiag.GetMessage(CultureInfo.InvariantCulture),
                actualDiag.GetMessage(CultureInfo.InvariantCulture));
            Assert.Equal(expectedDiag.Location.IsInSource, actualDiag.Location.IsInSource);
            Assert.Equal(expectedDiag.Location.SourceSpan, actualDiag.Location.SourceSpan);
            Assert.Equal(
                expectedDiag.Location.SourceTree?.FilePath,
                actualDiag.Location.SourceTree?.FilePath);
            Assert.Equal(expectedDiag.ToString(), actualDiag.ToString());
        }
    }

    private static void AssertManifestEqual(
        CudaModuleManifest expected,
        CudaModuleManifest actual)
    {
        Assert.Equal(expected.ConstantArrays, actual.ConstantArrays);
        Assert.Equal(expected.Parameters, actual.Parameters);
        Assert.Equal(expected.Kernels.Length, actual.Kernels.Length);
        var index = 0;
        foreach (var kernel in expected.Kernels)
        {
            var other = actual.Kernels[index++];
            Assert.Equal(kernel.CudaName, other.CudaName);
            Assert.Equal(kernel.ManagedName, other.ManagedName);
            Assert.Equal(kernel.Parameters, other.Parameters);
        }
        Assert.Equal(expected.DeviceFunctions.Length, actual.DeviceFunctions.Length);
        index = 0;
        foreach (var function in expected.DeviceFunctions)
        {
            var other = actual.DeviceFunctions[index++];
            Assert.Equal(function.CudaName, other.CudaName);
            Assert.Equal(function.ManagedName, other.ManagedName);
            Assert.Equal(function.ReturnType, other.ReturnType);
            Assert.Equal(function.Kind, other.Kind);
            Assert.Equal(function.Parameters, other.Parameters);
        }
        Assert.Equal(expected.Structs.Length, actual.Structs.Length);
        index = 0;
        foreach (var structure in expected.Structs)
        {
            var other = actual.Structs[index++];
            Assert.Equal(structure.CudaName, other.CudaName);
            Assert.Equal(structure.ManagedName, other.ManagedName);
            Assert.Equal(structure.Size, other.Size);
            Assert.Equal(structure.Alignment, other.Alignment);
            Assert.Equal(structure.Fields, other.Fields);
        }
    }

    private static string FormatDiagnostics(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics);

    private sealed class TestSyntaxTreeOptionsProvider : SyntaxTreeOptionsProvider
    {
        public override GeneratedKind IsGenerated(SyntaxTree tree, CancellationToken cancellationToken) =>
            GeneratedKind.NotGenerated;

        public override bool TryGetDiagnosticValue(
            SyntaxTree tree,
            string diagnosticId,
            CancellationToken cancellationToken,
            out ReportDiagnostic severity)
        {
            severity = ReportDiagnostic.Default;
            return false;
        }

        public override bool TryGetGlobalDiagnosticValue(
            string diagnosticId,
            CancellationToken cancellationToken,
            out ReportDiagnostic severity)
        {
            severity = ReportDiagnostic.Default;
            return false;
        }
    }
}
