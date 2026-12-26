using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMbsTransplantTests : IDisposable
{
    private const string MultiKernelSource = """
        using Supprocom.CSharp2CUDA;

        namespace MbsWorkload;

        public struct SamplePoint
        {
            public int X;
            public int Y;
        }

        public static unsafe class WorkloadModule
        {
            [CudaConstant]
            public static readonly int[] Weights = [3, 5, 7, 11];

            [CudaDevice]
            public static int ScorePoint(SamplePoint point, int slot) =>
                point.X * Weights[slot & 3] + point.Y;

            [CudaDevice]
            public static int MixValue(int value, int bias) =>
                (value * 13) ^ bias;

            [CudaGlobal(Name = "score_points")]
            public static void ScoreKernel(SamplePoint* input, int* output, int count)
            {
                int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (i < count)
                    output[i] = ScorePoint(input[i], i);
            }

            [CudaGlobal(Name = "mix_values")]
            public static void MixKernel(int* values, int bias, int count)
            {
                int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (i < count)
                    values[i] = MixValue(values[i], bias);
            }

            [CudaGlobal(Name = "accumulate_weighted")]
            public static void AccumulateKernel(SamplePoint* input, int* output, int bias, int count)
            {
                int i = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (i < count)
                    output[i] = MixValue(ScorePoint(input[i], i), bias);
            }
        }
        """;

    private const string WarningKernelSource = """
        using Supprocom.CSharp2CUDA;

        namespace MbsWarn;

        public static unsafe class RaceKernel
        {
            [CudaGlobal(Name = "race_write")]
            public static void Run(int* output)
            {
                output[0] = 1;
            }
        }
        """;

    private static readonly Lazy<ImmutableArray<MetadataReference>> DefaultTranspilerReferences =
        new(CreateDefaultTranspilerReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    private readonly string tempDirectory = Path.Combine(
        Path.GetTempPath(),
        string.Concat("c2c-mbs-transplant-", Guid.NewGuid().ToString("N", CultureInfo.InvariantCulture)));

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
    public void TranspileSourcesAndCompilationShareIdenticalCacheKey()
    {
        var cache = new CudaTranspilationCache();
        var compOpts = new CudaFileCompilationOptions();
        var options = new CudaTranspilationOptions { Cache = cache };

        var fromSources = CudaTranspiler.TranspileSources(
            [new CudaSourceText("Kernels.cs", MultiKernelSource)],
            compOpts,
            options);

        var compilation = CreateMatchingCompilation(MultiKernelSource, "Kernels.cs", compOpts);
        var fromCompilation = CudaTranspiler.Transpile(compilation, options);

        AssertIdenticalResult(fromSources, fromCompilation);
        Assert.Equal(3, fromSources.EntryPoints.Length);
        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(1, stats.MemoryHits);
        Assert.Equal(0, stats.DiskHits);
    }

    [Fact]
    public void PreRoslynFastPathDiskHitMatchesColdMissByteForByte()
    {
        var sourceDir = CreateSubDirectory("src");
        var diskDir = CreateSubDirectory("disk");
        var sourceFile = Path.Combine(sourceDir, "Workload.cs");
        File.WriteAllText(sourceFile, MultiKernelSource, new UTF8Encoding(encoderShouldEmitUTF8Identifier: false));

        var uncached = CudaTranspiler.TranspileFile(
            sourceFile,
            options: new CudaTranspilationOptions
            {
                Cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
                {
                    MaxMemoryEntries = 0,
                    DiskCacheDirectory = null
                })
            });

        var warmCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 256,
            DiskCacheDirectory = diskDir
        });
        var warmOptions = new CudaTranspilationOptions { Cache = warmCache };
        var coldDiskPopulate = CudaTranspiler.TranspileFile(sourceFile, options: warmOptions);
        Assert.Equal(1, warmCache.GetStatistics().Misses);

        var diskOnlyCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var diskHit = CudaTranspiler.TranspileFile(
            sourceFile,
            options: new CudaTranspilationOptions { Cache = diskOnlyCache });
        var diskStats = diskOnlyCache.GetStatistics();
        Assert.Equal(1, diskStats.DiskHits);
        Assert.Equal(0, diskStats.Misses);
        Assert.Equal(0, diskStats.MemoryHits);

        var memoryHit = CudaTranspiler.TranspileFile(sourceFile, options: warmOptions);
        Assert.Equal(1, warmCache.GetStatistics().MemoryHits);

        Assert.Equal(3, uncached.Manifest.Kernels.Length);
        Assert.Equal(2, uncached.Manifest.DeviceFunctions.Length);
        Assert.True(uncached.Manifest.ConstantArrays.Length == 1);
        Assert.True(uncached.Manifest.Structs.Length == 1);
        AssertIdenticalResult(uncached, coldDiskPopulate);
        AssertIdenticalResult(uncached, diskHit);
        AssertIdenticalResult(uncached, memoryHit);
    }

    [Fact]
    public void PreRoslynFastPathDiskHitReattachesWarningLocations()
    {
        var diskDir = CreateSubDirectory("warn-disk");
        var writerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var cold = CudaTranspiler.TranspileSources(
            [new CudaSourceText("RaceKernel.cs", WarningKernelSource)],
            options: new CudaTranspilationOptions { Cache = writerCache });
        Assert.True(cold.Succeeded, FormatDiagnostics(cold.Diagnostics));
        var coldWarn = FindDiagnosticById(cold.Diagnostics, "CS2CUDA058");

        var readerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var diskHit = CudaTranspiler.TranspileSources(
            [new CudaSourceText("RaceKernel.cs", WarningKernelSource)],
            options: new CudaTranspilationOptions { Cache = readerCache });

        Assert.Equal(1, readerCache.GetStatistics().DiskHits);
        Assert.Equal(0, readerCache.GetStatistics().Misses);
        AssertIdenticalResult(cold, diskHit);

        var diskWarn = FindDiagnosticById(diskHit.Diagnostics, "CS2CUDA058");
        Assert.Equal(DiagnosticSeverity.Warning, diskWarn.Severity);
        Assert.True(diskWarn.Location.IsInSource);
        Assert.Equal(coldWarn.Location.SourceSpan, diskWarn.Location.SourceSpan);
        Assert.Equal("RaceKernel.cs", diskWarn.Location.SourceTree?.FilePath);
        var coldSpan = coldWarn.Location.GetLineSpan();
        var diskSpan = diskWarn.Location.GetLineSpan();
        Assert.True(diskSpan.IsValid);
        Assert.Equal(coldSpan.Path, diskSpan.Path);
        Assert.Equal(coldSpan.StartLinePosition, diskSpan.StartLinePosition);
        Assert.Equal(coldSpan.EndLinePosition, diskSpan.EndLinePosition);
    }

    [Fact]
    public async Task ConcurrentColdMissDeduplicatesViaSingleFlight()
    {
        const int workerCount = 8;
        var cache = new CudaTranspilationCache();
        var options = new CudaTranspilationOptions { Cache = cache };
        using var ready = new CountdownEvent(workerCount);
        using var startGate = new ManualResetEventSlim(false);

        var tasks = new Task<CudaTranspilationResult>[workerCount];
        for (var index = 0; index < workerCount; index++)
        {
            tasks[index] = Task.Run(() =>
            {
                ready.Signal();
                startGate.Wait();
                return CudaTranspiler.TranspileSources(
                    [new CudaSourceText("SingleFlight.cs", MultiKernelSource)],
                    options: options);
            });
        }

        _ = ready.Wait(TimeSpan.FromSeconds(2));
        startGate.Set();
        var results = await Task.WhenAll(tasks).ConfigureAwait(true);

        var baseline = results[0];
        Assert.True(baseline.Succeeded, FormatDiagnostics(baseline.Diagnostics));
        for (var index = 0; index < results.Length; index++)
        {
            Assert.True(results[index].Succeeded, FormatDiagnostics(results[index].Diagnostics));
            Assert.Equal(baseline.Source, results[index].Source, StringComparer.Ordinal);
            Assert.Equal(baseline.SourceSha256, results[index].SourceSha256, StringComparer.Ordinal);
        }

        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(7, stats.MemoryHits);
        Assert.Equal(0, stats.DiskHits);
    }

    [Fact]
    public async Task ConcurrentColdMissWithWarningAttachesPerCallerLocations()
    {
        const int workerCount = 4;
        var cache = new CudaTranspilationCache();
        var compOpts = new CudaFileCompilationOptions();
        var options = new CudaTranspilationOptions { Cache = cache };
        using var ready = new CountdownEvent(workerCount);
        using var startGate = new ManualResetEventSlim(false);

        var tasks = new Task<(CSharpCompilation Compilation, CudaTranspilationResult Result)>[workerCount];
        for (var index = 0; index < workerCount; index++)
        {
            tasks[index] = Task.Run(() =>
            {
                var compilation = CreateMatchingCompilation(WarningKernelSource, "ConcurrentWarn.cs", compOpts);
                ready.Signal();
                startGate.Wait();
                var result = CudaTranspiler.Transpile(compilation, options);
                return (compilation, result);
            });
        }

        _ = ready.Wait(TimeSpan.FromSeconds(2));
        startGate.Set();
        var outcomes = await Task.WhenAll(tasks).ConfigureAwait(true);

        var baseline = outcomes[0].Result;
        Assert.True(baseline.Succeeded, FormatDiagnostics(baseline.Diagnostics));
        var baselineWarn = FindDiagnosticById(baseline.Diagnostics, "CS2CUDA058");

        for (var index = 0; index < outcomes.Length; index++)
        {
            var (callerComp, result) = outcomes[index];
            Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
            Assert.Equal(baseline.Source, result.Source, StringComparer.Ordinal);
            var warn = FindDiagnosticById(result.Diagnostics, "CS2CUDA058");
            Assert.True(warn.Location.IsInSource);
            Assert.True(ReferenceEquals(warn.Location.SourceTree, callerComp.SyntaxTrees[0]));
            Assert.Equal(baselineWarn.Location.SourceSpan, warn.Location.SourceSpan);
        }

        Assert.False(ReferenceEquals(
            outcomes[0].Compilation.SyntaxTrees[0],
            outcomes[1].Compilation.SyntaxTrees[0]));

        var stats = cache.GetStatistics();
        Assert.Equal(1, stats.Misses);
        Assert.Equal(3, stats.MemoryHits);
    }

    [Fact]
    public void BinaryDiskCacheRejectsTruncatedAndCorruptedPayloads()
    {
        var diskDir = CreateSubDirectory("binary-corrupt");
        var writerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var expected = CudaTranspiler.TranspileSources(
            [new CudaSourceText("BinaryCheck.cs", MultiKernelSource)],
            options: new CudaTranspilationOptions { Cache = writerCache });
        Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));

        var files = Directory.GetFiles(diskDir, "*.cu.cache", SearchOption.AllDirectories);
        Assert.True(files.Length == 1, $"Expected 1 cache file, found {files.Length}.");
        var cachePath = files[0];
        var original = File.ReadAllBytes(cachePath);
        Assert.True(original.Length > 45, $"Expected > 45 bytes, got {original.Length}.");
        Assert.True(original.AsSpan(0, 9).SequenceEqual("C2CCACHE\x01"u8));
        Assert.Equal(2, BinaryPrimitives.ReadInt32LittleEndian(original.AsSpan(41, 4)));

        var flippedPayload = new byte[original.Length];
        original.AsSpan().CopyTo(flippedPayload);
        flippedPayload[41 + ((flippedPayload.Length - 41) / 2)] ^= 0xFF;

        AssertCorruptPayloadFailsOpen(diskDir, cachePath, expected, flippedPayload);
        AssertCorruptPayloadFailsOpen(diskDir, cachePath, expected, original[..45]);
        AssertCorruptPayloadFailsOpen(diskDir, cachePath, expected, BuildBogusBinaryEnvelope(0x7FFFFFFF));
        AssertCorruptPayloadFailsOpen(diskDir, cachePath, expected, BuildBogusBinaryEnvelope(-1));
    }

    private static void AssertCorruptPayloadFailsOpen(
        string diskDir,
        string cachePath,
        CudaTranspilationResult expected,
        byte[] corruptBytes)
    {
        File.WriteAllBytes(cachePath, corruptBytes);
        var readerCache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
        {
            MaxMemoryEntries = 0,
            DiskCacheDirectory = diskDir
        });
        var recovered = CudaTranspiler.TranspileSources(
            [new CudaSourceText("BinaryCheck.cs", MultiKernelSource)],
            options: new CudaTranspilationOptions { Cache = readerCache });

        var stats = readerCache.GetStatistics();
        Assert.Equal(1, stats.CorruptEntriesRejected);
        Assert.Equal(0, stats.DiskHits);
        Assert.Equal(1, stats.Misses);
        AssertIdenticalResult(expected, recovered);
    }

    private static byte[] BuildBogusBinaryEnvelope(int bogusCount)
    {
        const int headerLength = 9 + SHA256.HashSizeInBytes;
        Span<byte> payload = stackalloc byte[20];
        BinaryPrimitives.WriteInt32LittleEndian(payload[..4], 2);
        BinaryPrimitives.WriteInt32LittleEndian(payload.Slice(4, 4), bogusCount);
        BinaryPrimitives.WriteInt32LittleEndian(payload.Slice(8, 4), bogusCount);
        BinaryPrimitives.WriteInt32LittleEndian(payload.Slice(12, 4), bogusCount);
        BinaryPrimitives.WriteInt32LittleEndian(payload.Slice(16, 4), bogusCount);

        var envelope = new byte[headerLength + payload.Length];
        "C2CCACHE\x01"u8.CopyTo(envelope);
        _ = SHA256.HashData(payload, envelope.AsSpan(9, SHA256.HashSizeInBytes));
        payload.CopyTo(envelope.AsSpan(headerLength));
        return envelope;
    }

    private static CSharpCompilation CreateMatchingCompilation(
        string source,
        string path,
        CudaFileCompilationOptions compOpts)
    {
        var parseOptions = new CSharpParseOptions(
            LanguageVersion.CSharp14,
            preprocessorSymbols: compOpts.PreprocessorSymbols);
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8, SourceHashAlgorithm.Sha256),
            parseOptions,
            path);
        var roslynOptions = new CSharpCompilationOptions(
            compOpts.OutputKind,
            optimizationLevel: compOpts.Optimize ? OptimizationLevel.Release : OptimizationLevel.Debug,
            checkOverflow: compOpts.CheckOverflow,
            allowUnsafe: compOpts.AllowUnsafe,
            nullableContextOptions: NullableContextOptions.Enable,
            mainTypeName: compOpts.MainTypeName);
        return CSharpCompilation.Create(
            compOpts.AssemblyName,
            [tree],
            DefaultTranspilerReferences.Value,
            roslynOptions);
    }

    private static ImmutableArray<MetadataReference> CreateDefaultTranspilerReferences()
    {
        var comparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;
        var comparison = OperatingSystem.IsWindows()
            ? StringComparison.OrdinalIgnoreCase
            : StringComparison.Ordinal;
        var references = new Dictionary<string, MetadataReference>(comparer);
        var runtimeDirectory = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (string.Equals(Path.GetDirectoryName(path), runtimeDirectory, comparison))
                    references[path] = MetadataReference.CreateFromFile(path);
            }
        }

        var productPath = typeof(TranspileToCUDAAttribute).Assembly.Location;
        references[productPath] = MetadataReference.CreateFromFile(productPath);
        var builder = ImmutableArray.CreateBuilder<MetadataReference>(references.Count);
        foreach (var reference in references.Values)
            builder.Add(reference);
        return builder.MoveToImmutable();
    }

    private string CreateSubDirectory(string name)
    {
        var path = Path.Combine(tempDirectory, name);
        _ = Directory.CreateDirectory(path);
        return path;
    }

    private static Diagnostic FindDiagnosticById(ImmutableArray<Diagnostic> diagnostics, string id)
    {
        Diagnostic? match = null;
        var count = 0;
        foreach (var diagnostic in diagnostics)
        {
            if (string.Equals(diagnostic.Id, id, StringComparison.Ordinal))
            {
                match = diagnostic;
                count++;
            }
        }
        Assert.Equal(1, count);
        Assert.NotNull(match);
        return match;
    }

    private static void AssertIdenticalResult(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));
        Assert.True(actual.Succeeded, FormatDiagnostics(actual.Diagnostics));
        Assert.Equal(expected.Source, actual.Source, StringComparer.Ordinal);
        Assert.Equal(Encoding.UTF8.GetBytes(expected.Source), Encoding.UTF8.GetBytes(actual.Source));
        Assert.Equal(expected.SourceSha256, actual.SourceSha256, StringComparer.Ordinal);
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
            Assert.Equal(expectedKernel.CudaName, actualKernel.CudaName, StringComparer.Ordinal);
            Assert.Equal(expectedKernel.ManagedName, actualKernel.ManagedName, StringComparer.Ordinal);
            AssertSequenceEqual(expectedKernel.Parameters, actualKernel.Parameters);
            kernelIndex++;
        }

        Assert.Equal(expected.DeviceFunctions.Length, actual.DeviceFunctions.Length);
        var functionIndex = 0;
        foreach (var expectedFunction in expected.DeviceFunctions)
        {
            var actualFunction = actual.DeviceFunctions[functionIndex];
            Assert.Equal(expectedFunction.CudaName, actualFunction.CudaName, StringComparer.Ordinal);
            Assert.Equal(expectedFunction.ManagedName, actualFunction.ManagedName, StringComparer.Ordinal);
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
            Assert.Equal(expectedStruct.CudaName, actualStruct.CudaName, StringComparer.Ordinal);
            Assert.Equal(expectedStruct.ManagedName, actualStruct.ManagedName, StringComparer.Ordinal);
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
            Assert.Equal(expectedDiagnostic.Id, actualDiagnostic.Id, StringComparer.Ordinal);
            Assert.Equal(expectedDiagnostic.Severity, actualDiagnostic.Severity);
            Assert.Equal(
                expectedDiagnostic.GetMessage(CultureInfo.InvariantCulture),
                actualDiagnostic.GetMessage(CultureInfo.InvariantCulture),
                StringComparer.Ordinal);
            Assert.Equal(
                expectedDiagnostic.Location.GetLineSpan().Path,
                actualDiagnostic.Location.GetLineSpan().Path,
                StringComparer.Ordinal);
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
}
