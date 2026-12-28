using System.Collections.Immutable;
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
    private static readonly string[] AltBranchSymbols = ["ALT_BRANCH"];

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
        Assert.Throws<ArgumentOutOfRangeException>(static () => new CudaTranspilationCache(-1));
        Assert.Throws<ArgumentOutOfRangeException>(static () => new CudaTranspilationCache(-5));
        Assert.Throws<ArgumentException>(static () => new CudaTranspilationCache(256, null, readOnlyDiskCache: true));
        Assert.Throws<ArgumentException>(static () => new CudaTranspilationCache(256, "   ", readOnlyDiskCache: true));
        Assert.Throws<ArgumentException>(static () => new CudaTranspilationCache(256, " \t "));

        var disabled = new CudaTranspilationCache(maxMemoryEntries: 0);
        var sourcePath = WriteSourceFile("disabled", "kernel.cs", SimpleKernelSource("output[0] = 1;"));
        var options = new CudaTranspilationOptions { Cache = disabled };
        Assert.True(CudaTranspiler.TranspileFile(sourcePath, options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileFile(sourcePath, options: options).Succeeded);
        Assert.Equal(0, disabled.GetStatistics().MemoryHits);
        Assert.Equal(0, disabled.GetStatistics().Misses);
        Assert.NotNull(CudaTranspilationCache.Default);
    }

    [Fact]
    public void MemoryCacheHitReturnsByteIdenticalResult()
    {
        var cache = new CudaTranspilationCache();
        var sourcePath = WriteSourceFile("mem", "kernel.cs", SimpleKernelSource("int idx = 0; output[idx] = 42;"));
        var options = new CudaTranspilationOptions { Cache = cache };

        var first = CudaTranspiler.TranspileFile(sourcePath, options: options);
        var second = CudaTranspiler.TranspileFile(sourcePath, options: options);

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
        var firstWarn = FindDiagnostic(first.Diagnostics, "CS2CUDA058");
        var secondWarn = FindDiagnostic(second.Diagnostics, "CS2CUDA058");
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
        var cacheA = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var optsA = new CudaTranspilationOptions { Cache = cacheA, TranspileAttributedClassesOnly = true };
        var first = CudaTranspiler.Transpile(compA, optsA);
        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.Equal("custom_out.cu", first.RequestedOutputPath);
        _ = FindDiagnostic(first.Diagnostics, "CS2CUDA058");
        Assert.Equal(1, cacheA.GetStatistics().Misses);

        var cacheB = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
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
        var pathA = Path.GetFullPath(Path.Combine(rootDir, "a.cs"));
        var pathB = Path.GetFullPath(Path.Combine(rootDir, "b.cs"));
        var baseSource = ParameterizedKernel("1");
        long misses = 0;

        WriteText(pathA, baseSource);
        ExpectMiss(cache, pathA, ref misses);
        WriteText(pathA, ParameterizedKernel("22"));
        ExpectMiss(cache, pathA, ref misses);
        WriteText(pathB, baseSource);
        ExpectMiss(cache, pathB, ref misses);

        WriteText(pathA, baseSource);
        ExpectMiss(cache, pathA, ref misses,
            transpilationOptions: new CudaTranspilationOptions { NewLine = "\r\n", Cache = cache });
        ExpectMiss(cache, pathA, ref misses,
            transpilationOptions: new CudaTranspilationOptions { EmitLineDirectives = false, Cache = cache });
        ExpectMiss(cache, pathA, ref misses,
            transpilationOptions: new CudaTranspilationOptions { SourceRoot = rootDir, Cache = cache });
    }

    [Fact]
    public void CacheInvalidatesOnSpecializationAndCompilationOptions()
    {
        var cache = new CudaTranspilationCache();
        var sourcePath = WriteSourceFile("spec-opts", "kernel.cs", ParameterizedKernel("1"));
        long misses = 0;

        ExpectMiss(cache, sourcePath, ref misses);
        ExpectMiss(cache, sourcePath, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Demo.KernelModule.Factor"] = 5 },
            Cache = cache
        });
        ExpectMiss(cache, sourcePath, ref misses, transpilationOptions: new CudaTranspilationOptions
        {
            RequireExactMathOptions = false,
            Cache = cache
        });
        ExpectMiss(cache, sourcePath, ref misses,
            compilationOptions: new CudaFileCompilationOptions { PreprocessorSymbols = AltBranchSymbols });
        ExpectMiss(cache, sourcePath, ref misses,
            compilationOptions: new CudaFileCompilationOptions { LanguageVersion = "13.0" });
    }

    [Fact]
    public void CacheInvalidatesOnRoslynOptionsAndSupportsSyntaxTreeOptionsProvider()
    {
        var cache = new CudaTranspilationCache();
        var options = new CudaTranspilationOptions { Cache = cache };
        var baseComp = CudaTestCompiler.CreateCompilation(SimpleKernelSource("output[0] = 1;"), "opts.cs");

        Assert.True(CudaTranspiler.Transpile(baseComp, options).Succeeded);
        Assert.Equal(1, cache.GetStatistics().Misses);

        var metadataComp = baseComp.WithOptions(baseComp.Options.WithMetadataImportOptions(MetadataImportOptions.All));
        Assert.True(CudaTranspiler.Transpile(metadataComp, options).Succeeded);
        Assert.Equal(2, cache.GetStatistics().Misses);

        var checkedComp = baseComp.WithOptions(baseComp.Options.WithOverflowChecks(true));
        var checkedResult = CudaTranspiler.Transpile(checkedComp, options);
        Assert.False(checkedResult.Succeeded);
        _ = FindDiagnostic(checkedResult.Diagnostics, "CS2CUDA012");
        Assert.Equal(3, cache.GetStatistics().Misses);

        var providerComp = baseComp.WithOptions(
            baseComp.Options.WithSyntaxTreeOptionsProvider(new TestSyntaxTreeOptionsProvider()));
        Assert.True(CudaTranspiler.Transpile(providerComp, options).Succeeded);
        Assert.True(CudaTranspiler.Transpile(providerComp, options).Succeeded);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.Equal(4, cache.GetStatistics().Misses);

        var generatedComp = baseComp.WithOptions(
            baseComp.Options.WithSyntaxTreeOptionsProvider(
                new TestSyntaxTreeOptionsProvider(GeneratedKind.MarkedGenerated)));
        Assert.True(CudaTranspiler.Transpile(generatedComp, options).Succeeded);
        Assert.Equal(5, cache.GetStatistics().Misses);
    }

    [Fact]
    public void SyntaxTreeOptionsProviderDiagnosticSeverityChangesAreNotServedFromStaleCache()
    {
        var cache = new CudaTranspilationCache();
        var options = new CudaTranspilationOptions { Cache = cache };
        var source = SimpleKernelSource("int unusedLocal = 1; output[0] = 1;");
        var baseComp = CudaTestCompiler.CreateCompilation(source, "diag-provider.cs");

        var suppressedComp = baseComp.WithOptions(
            baseComp.Options.WithSyntaxTreeOptionsProvider(
                new TestSyntaxTreeOptionsProvider(GeneratedKind.NotGenerated, "CS0219", ReportDiagnostic.Suppress)));
        var suppressedResult = CudaTranspiler.Transpile(suppressedComp, options);
        Assert.True(suppressedResult.Succeeded, FormatDiagnostics(suppressedResult));
        Assert.Equal(1, cache.GetStatistics().Misses);

        var errorComp = baseComp.WithOptions(
            baseComp.Options.WithSyntaxTreeOptionsProvider(
                new TestSyntaxTreeOptionsProvider(GeneratedKind.NotGenerated, "CS0219", ReportDiagnostic.Error)));
        var errorResult = CudaTranspiler.Transpile(errorComp, options);
        Assert.False(errorResult.Succeeded);
        var errorDiag = FindDiagnostic(errorResult.Diagnostics, "CS0219");
        Assert.Equal(DiagnosticSeverity.Error, errorDiag.Severity);

        var defaultResult = CudaTranspiler.Transpile(baseComp, options);
        Assert.True(defaultResult.Succeeded, FormatDiagnostics(defaultResult));
        var warnDiag = FindDiagnostic(defaultResult.Diagnostics, "CS0219");
        Assert.Equal(DiagnosticSeverity.Warning, warnDiag.Severity);
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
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
        Assert.NotEqual(scalarIntKey, scalarUIntKey, StringComparer.Ordinal);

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
        Assert.NotEqual(intKey, uintKey, StringComparer.Ordinal);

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
        var sourcePath = WriteSourceFile("corrupt-src", "kernel.cs", SimpleKernelSource("output[0] = 7;"));
        var seedCache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var expected = CudaTranspiler.TranspileFile(sourcePath, options: new CudaTranspilationOptions { Cache = seedCache });
        Assert.True(expected.Succeeded, FormatDiagnostics(expected));

        var files = Directory.GetFiles(diskDir, "*.cu.cache");
        var fileCount = files.Length;
        Assert.Equal(1, fileCount);
        var cacheFile = files[0];
        var flipped = File.ReadAllBytes(cacheFile);
        flipped[^1] ^= 0x55;

        var corruptPayloads = new byte[][]
        {
            [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            flipped,
            WrapEnvelope(Encoding.UTF8.GetBytes("{not-valid-payload")),
            WrapEnvelope(Encoding.UTF8.GetBytes("{}"))
        };

        foreach (var corrupt in corruptPayloads)
        {
            File.WriteAllBytes(cacheFile, corrupt);
            var reader = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
            var actual = CudaTranspiler.TranspileFile(sourcePath, options: new CudaTranspilationOptions { Cache = reader });
            Assert.True(actual.Succeeded, FormatDiagnostics(actual));
            Assert.Equal(expected.Source, actual.Source);
            Assert.Equal(Sha256Hex(expected.Source), Sha256Hex(actual.Source));
            var stats = reader.GetStatistics();
            Assert.Equal(1, stats.CorruptEntriesRejected);
            Assert.Equal(0, stats.DiskHits);
            Assert.Equal(1, stats.Misses);
        }
    }

    [Fact]
    public void UnwritableDiskDirectoryFailsOpenCountsErrorsAndEmitsWarning()
    {
        _ = Directory.CreateDirectory(tempDirectory);
        var blocker = Path.Combine(tempDirectory, "regular-file");
        File.WriteAllText(blocker, "not a directory");
        var sourcePath = WriteSourceFile("unwritable-src", "kernel.cs", SimpleKernelSource("output[0] = 9;"));

        var cache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: blocker);
        var result = CudaTranspiler.TranspileFile(
            sourcePath,
            options: new CudaTranspilationOptions { Cache = cache });

        Assert.True(result.Succeeded, FormatDiagnostics(result));
        var warning = FindDiagnostic(result.Diagnostics, "CS2CUDA074");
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
        var pathA = WriteSourceFile("ro-src", "a.cs", SimpleKernelSource("output[0] = 10;"));
        var pathB = WriteSourceFile("ro-src", "b.cs", SimpleKernelSource("output[0] = 20;"));

        var writer = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var expectedA = CudaTranspiler.TranspileFile(pathA, options: new CudaTranspilationOptions { Cache = writer });
        Assert.True(expectedA.Succeeded, FormatDiagnostics(expectedA));
        Assert.True(Directory.GetFiles(diskDir, "*.cu.cache").Length == 1);

        var reader = new CudaTranspilationCache(256, diskDir, readOnlyDiskCache: true);
        var options = new CudaTranspilationOptions { Cache = reader };
        var actualA = CudaTranspiler.TranspileFile(pathA, options: options);
        var actualB = CudaTranspiler.TranspileFile(pathB, options: options);

        Assert.True(actualA.Succeeded, FormatDiagnostics(actualA));
        Assert.True(actualB.Succeeded, FormatDiagnostics(actualB));
        Assert.Equal(expectedA.Source, actualA.Source);
        Assert.True(Directory.GetFiles(diskDir, "*.cu.cache").Length == 1);
        var stats = reader.GetStatistics();
        Assert.Equal(1, stats.DiskHits);
        Assert.Equal(1, stats.Misses);
        Assert.Equal(0, stats.DiskWriteErrors);
    }

    [Fact]
    public void ConcurrentAccessProducesIdenticalOutputWithoutExceptions()
    {
        var diskDir = CreateSubdirectory("concurrent");
        var cache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var options = new CudaTranspilationOptions { Cache = cache };
        var disabledCache = new CudaTranspilationCache(maxMemoryEntries: 0);
        var paths = new[]
        {
            WriteSourceFile("conc-src", "k1.cs", SimpleKernelSource("output[0] = 1;")),
            WriteSourceFile("conc-src", "k2.cs", SimpleKernelSource("output[0] = 2;")),
            WriteSourceFile("conc-src", "k3.cs", SimpleKernelSource("output[0] = 3;")),
            WriteSourceFile("conc-src", "k4.cs", SimpleKernelSource("output[0] = 4;"))
        };
        var expected = new string[paths.Length];
        for (var i = 0; i < paths.Length; i++)
        {
            var baseline = CudaTranspiler.TranspileFile(
                paths[i],
                options: new CudaTranspilationOptions { Cache = disabledCache });
            Assert.True(baseline.Succeeded, FormatDiagnostics(baseline));
            expected[i] = Sha256Hex(baseline.Source);
        }

        const int workers = 8;
        var results = new CudaTranspilationResult[workers];
        _ = Parallel.For(0, workers, index =>
            results[index] = CudaTranspiler.TranspileFile(paths[index % paths.Length], options: options));

        for (var i = 0; i < workers; i++)
        {
            Assert.True(results[i].Succeeded, FormatDiagnostics(results[i]));
            Assert.Equal(expected[i % paths.Length], Sha256Hex(results[i].Source));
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
        var cache = new CudaTranspilationCache(maxMemoryEntries: 2);
        var options = new CudaTranspilationOptions { Cache = cache };
        var k1 = WriteSourceFile("evict", "k1.cs", SimpleKernelSource("output[0] = 1;"));
        var k2 = WriteSourceFile("evict", "k2.cs", SimpleKernelSource("output[0] = 2;"));
        var k3 = WriteSourceFile("evict", "k3.cs", SimpleKernelSource("output[0] = 3;"));
        var k4 = WriteSourceFile("evict", "k4.cs", SimpleKernelSource("output[0] = 4;"));

        Assert.True(CudaTranspiler.TranspileFile(k1, options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileFile(k2, options: options).Succeeded);
        Assert.Equal(2, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileFile(k1, options: options).Succeeded);
        Assert.Equal(1, cache.GetStatistics().MemoryHits);
        Assert.True(CudaTranspiler.TranspileFile(k3, options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileFile(k4, options: options).Succeeded);
        Assert.Equal(4, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileFile(k3, options: options).Succeeded);
        Assert.True(CudaTranspiler.TranspileFile(k4, options: options).Succeeded);
        Assert.Equal(3, cache.GetStatistics().MemoryHits);
        Assert.True(CudaTranspiler.TranspileFile(k2, options: options).Succeeded);
        Assert.Equal(5, cache.GetStatistics().Misses);
        Assert.True(CudaTranspiler.TranspileFile(k1, options: options).Succeeded);
        Assert.Equal(6, cache.GetStatistics().Misses);
    }

    [Fact]
    public void ErrorsAndNonTranspilerWarningsAreNotCached()
    {
        var diskDir = CreateSubdirectory("uncached");
        var cache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var options = new CudaTranspilationOptions { Cache = cache };

        var errorPath = WriteSourceFile("uncached-src", "err.cs", SimpleKernelSource("output[0] = missingIdentifier;"));
        Assert.False(CudaTranspiler.TranspileFile(errorPath, options: options).Succeeded);
        Assert.False(CudaTranspiler.TranspileFile(errorPath, options: options).Succeeded);

        var warningPath = WriteSourceFile("uncached-src", "warn.cs", SimpleKernelSource("int unusedLocal = 1; output[0] = 2;"));
        var warnFirst = CudaTranspiler.TranspileFile(warningPath, options: options);
        var warnSecond = CudaTranspiler.TranspileFile(warningPath, options: options);
        Assert.True(warnFirst.Succeeded, FormatDiagnostics(warnFirst));
        Assert.True(warnSecond.Succeeded, FormatDiagnostics(warnSecond));
        _ = FindDiagnostic(warnFirst.Diagnostics, "CS0219");
        _ = FindDiagnostic(warnSecond.Diagnostics, "CS0219");
        Assert.Equal(0, cache.GetStatistics().MemoryHits);
        Assert.Equal(0, cache.GetStatistics().DiskHits);
        Assert.Equal(4, cache.GetStatistics().Misses);
        Assert.False(Directory.Exists(diskDir) && Directory.GetFiles(diskDir, "*.cu.cache").Length > 0);
    }

    [Fact]
    public void ClearMemoryEmptiesMemoryCacheWithoutDeletingDiskCache()
    {
        var diskDir = CreateSubdirectory("clear");
        var cache = new CudaTranspilationCache(maxMemoryEntries: 256, diskCacheDirectory: diskDir);
        var options = new CudaTranspilationOptions { Cache = cache };
        var sourcePath = WriteSourceFile("clear-src", "kernel.cs", SimpleKernelSource("output[0] = 77;"));

        Assert.True(CudaTranspiler.TranspileFile(sourcePath, options: options).Succeeded);
        cache.ClearMemory();
        Assert.True(CudaTranspiler.TranspileFile(sourcePath, options: options).Succeeded);

        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(1, stats.DiskHits);
        Assert.Equal(0, stats.MemoryHits);
    }

    [Fact]
    public void DiskOnlyCacheUsesDiskWithoutStoringInMemory()
    {
        var diskDir = CreateSubdirectory("disk-only");
        var sourcePath = WriteSourceFile("disk-only-src", "kernel.cs", SimpleKernelSource("output[0] = 99;"));
        var cache = new CudaTranspilationCache(maxMemoryEntries: 0, diskCacheDirectory: diskDir);
        var options = new CudaTranspilationOptions { Cache = cache };

        var first = CudaTranspiler.TranspileFile(sourcePath, options: options);
        var second = CudaTranspiler.TranspileFile(sourcePath, options: options);
        Assert.True(first.Succeeded, FormatDiagnostics(first));
        Assert.True(second.Succeeded, FormatDiagnostics(second));
        Assert.Equal(first.Source, second.Source);
        Assert.True(Directory.GetFiles(diskDir, "*.cu.cache").Length == 1);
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
        string sourcePath,
        ref long expectedMisses,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? transpilationOptions = null)
    {
        var result = CudaTranspiler.TranspileFile(
            sourcePath,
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

    private string WriteSourceFile(string subDirectory, string fileName, string source)
    {
        var dir = CreateSubdirectory(subDirectory);
        var path = Path.GetFullPath(Path.Combine(dir, fileName));
        WriteText(path, source);
        return path;
    }

    private static void WriteText(string path, string content) =>
        File.WriteAllText(path, content, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

    private static string SimpleKernelSource(string body) =>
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
        """;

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

    private static Diagnostic FindDiagnostic(ImmutableArray<Diagnostic> diagnostics, string id)
    {
        foreach (var diagnostic in diagnostics)
        {
            if (string.Equals(diagnostic.Id, id, StringComparison.Ordinal))
                return diagnostic;
        }
        Assert.Fail($"Expected diagnostic {id} was not found.");
        return null!;
    }

    private static void AssertSameResult(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.Equal(expected.Source, actual.Source);
        Assert.Equal(Sha256Hex(expected.Source), Sha256Hex(actual.Source));
        Assert.Equal(expected.RequestedOutputPath, actual.RequestedOutputPath);
        AssertEntryPointsEqual(expected.EntryPoints, actual.EntryPoints);
        AssertSourceMapEqual(expected.SourceMap, actual.SourceMap);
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

    private static void AssertEntryPointsEqual(
        ImmutableArray<CudaEntryPoint> expected,
        ImmutableArray<CudaEntryPoint> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedItem in expected)
        {
            var actualItem = actual[index++];
            Assert.Equal(expectedItem.ManagedName, actualItem.ManagedName);
            Assert.Equal(expectedItem.CudaName, actualItem.CudaName);
        }
    }

    private static void AssertSourceMapEqual(
        ImmutableArray<CudaSourceMapEntry> expected,
        ImmutableArray<CudaSourceMapEntry> actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        var index = 0;
        foreach (var expectedItem in expected)
        {
            var actualItem = actual[index++];
            Assert.Equal(expectedItem.SourcePath, actualItem.SourcePath);
            Assert.Equal(expectedItem.SourceLine, actualItem.SourceLine);
            Assert.Equal(expectedItem.GeneratedLine, actualItem.GeneratedLine);
        }
    }

    private static string Sha256Hex(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string FormatDiagnostics(CudaTranspilationResult result)
    {
        var builder = new StringBuilder();
        var first = true;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (!first)
                builder.AppendLine();
            builder.Append(diagnostic.ToString());
            first = false;
        }
        return builder.ToString();
    }

    private sealed class TestSyntaxTreeOptionsProvider(
        GeneratedKind generatedKind = GeneratedKind.NotGenerated,
        string? overriddenDiagnosticId = null,
        ReportDiagnostic overriddenSeverity = ReportDiagnostic.Default) : SyntaxTreeOptionsProvider
    {
        public override GeneratedKind IsGenerated(SyntaxTree tree, CancellationToken cancellationToken) =>
            generatedKind;

        public override bool TryGetDiagnosticValue(
            SyntaxTree tree,
            string diagnosticId,
            CancellationToken cancellationToken,
            out ReportDiagnostic severity)
        {
            if (overriddenDiagnosticId is not null &&
                string.Equals(diagnosticId, overriddenDiagnosticId, StringComparison.Ordinal))
            {
                severity = overriddenSeverity;
                return true;
            }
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
