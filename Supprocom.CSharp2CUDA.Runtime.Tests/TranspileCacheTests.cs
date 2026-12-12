using System.Collections.Immutable;
using Supprocom.CSharp2CUDA;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class TranspileCacheTests : IDisposable
{
    private const string Good = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class CacheKernels
        {
            [CudaGlobal(Name = "fill")]
            public static void Fill(int* values, int count)
            {
                values[0] = count;
            }
        }
        """;

    private const string Changed = Good + "\n// changed\n";

    // An unused local is warning CS0219, and the kernel module still transpiles.
    private const string Warns = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class WarnKernels
        {
            [CudaGlobal(Name = "warn")]
            public static void Warn(int* values)
            {
                int unused = 3;
                values[0] = 1;
            }
        }
        """;

    private const string Broken = "class Broken { void M() { int x = \"text\"; } }";

    private readonly TempCacheDirectory directory = new();
    private readonly List<CudaCacheEvent> cacheEvents = [];
    private readonly List<CudaStageEvent> stageEvents = [];

    public void Dispose() => directory.Dispose();

    [Fact]
    public void MissThenMemoryHitThenDiskHitFromAFreshStoreEqualAFreshTranspile()
    {
        var sources = new[] { new CudaSourceText("Cache.cs", Good) };
        var fresh = CudaTranspiler.TranspileSources(sources);
        Assert.True(fresh.Diagnostics.IsEmpty, string.Join(Environment.NewLine, fresh.Diagnostics));

        var first = NewCache().TranspileSources(sources);
        Assert.Equal(
            [CudaCacheEventKind.Miss, CudaCacheEventKind.Stored],
            cacheEvents.Select(static e => e.Kind));
        AssertEqual(fresh, first);

        var cache = NewCache();
        cacheEvents.Clear();
        _ = cache.TranspileSources(sources);
        Assert.Equal([CudaCacheEventKind.DiskHit], cacheEvents.Select(static e => e.Kind));
        cacheEvents.Clear();
        var second = cache.TranspileSources(sources);
        Assert.Equal([CudaCacheEventKind.MemoryHit], cacheEvents.Select(static e => e.Kind));
        AssertEqual(fresh, second);
        Assert.True(second.Diagnostics.IsEmpty);

        Assert.Equal([false, true, true], stageEvents.Select(static e => e.CacheHit));
        Assert.All(stageEvents, static e => Assert.Equal(CudaStage.Transpile, e.Stage));
    }

    [Fact]
    public void ParametersAndSpecializationsRoundTripAndKeyTheCache()
    {
        const string Parameterized = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class Tuned
            {
                [CudaParameter] public static int Rows = 4;
                [CudaParameter] public static double Scale = 0.5;

                [CudaGlobal(Name = "tuned")]
                public static void Kernel(double* values) { values[0] = Rows * Scale; }
            }
            """;
        var sources = new[] { new CudaSourceText("Tuned.cs", Parameterized) };
        var options = new CudaTranspilationOptions
        {
            RuntimeParameters = ["Tuned.Rows"],
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Tuned.Scale"] = 0.25 },
        };
        var fresh = CudaTranspiler.TranspileSources(sources, options: options);
        Assert.True(fresh.Diagnostics.IsEmpty, string.Join(Environment.NewLine, fresh.Diagnostics));

        _ = NewCache().TranspileSources(sources, options: options);
        cacheEvents.Clear();
        var hit = NewCache().TranspileSources(sources, options: options);
        Assert.Equal([CudaCacheEventKind.DiskHit], cacheEvents.Select(static e => e.Kind));
        AssertEqual(fresh, hit);
        Assert.Equal(2, hit.Manifest.Parameters.Length);
        AssertSequence(fresh.Manifest.Parameters, hit.Manifest.Parameters);

        cacheEvents.Clear();
        var other = new CudaTranspilationOptions
        {
            RuntimeParameters = options.RuntimeParameters,
            Specializations = new Dictionary<string, object>(StringComparer.Ordinal) { ["Tuned.Scale"] = 0.125 },
        };
        _ = NewCache().TranspileSources(sources, options: other);
        Assert.Equal(CudaCacheEventKind.Miss, cacheEvents[0].Kind);
    }

    [Fact]
    public void ADiskHitFromAFreshStoreEqualsAFreshTranspile()
    {
        var sources = new[] { new CudaSourceText("Cache.cs", Good) };
        _ = NewCache().TranspileSources(sources);
        cacheEvents.Clear();
        var hit = NewCache().TranspileSources(sources);
        Assert.Equal([CudaCacheEventKind.DiskHit], cacheEvents.Select(static e => e.Kind));
        AssertEqual(CudaTranspiler.TranspileSources(sources), hit);
    }

    [Fact]
    public void AChangedSourceIsAMiss()
    {
        var cache = NewCache();
        _ = cache.TranspileSources([new CudaSourceText("Cache.cs", Good)]);
        cacheEvents.Clear();
        _ = cache.TranspileSources([new CudaSourceText("Cache.cs", Changed)]);
        Assert.Contains(CudaCacheEventKind.Miss, cacheEvents.Select(static e => e.Kind));
        Assert.DoesNotContain(CudaCacheEventKind.DiskHit, cacheEvents.Select(static e => e.Kind));
        Assert.DoesNotContain(CudaCacheEventKind.MemoryHit, cacheEvents.Select(static e => e.Kind));
    }

    [Theory]
    [InlineData(Warns, false)]
    [InlineData(Broken, true)]
    public void AResultWithDiagnosticsIsNotStoredAndTheNextCallTranspilesAgain(string text, bool hasError)
    {
        var sources = new[] { new CudaSourceText("Cache.cs", text) };
        var cache = NewCache();
        var first = cache.TranspileSources(sources);
        Assert.False(first.Diagnostics.IsEmpty);
        Assert.Equal(!hasError, first.Succeeded);
        Assert.Equal(
            [CudaCacheEventKind.Miss, CudaCacheEventKind.NotStored],
            cacheEvents.Select(static e => e.Kind));
        Assert.Equal("has diagnostics", cacheEvents[1].Reason);
        Assert.Empty(Directory.EnumerateFiles(directory.Path, "*.c2c"));

        cacheEvents.Clear();
        var second = cache.TranspileSources(sources);
        Assert.Equal(
            [CudaCacheEventKind.Miss, CudaCacheEventKind.NotStored],
            cacheEvents.Select(static e => e.Kind));
        Assert.Equal(first.Diagnostics.Length, second.Diagnostics.Length);
        Assert.Equal([false, false], stageEvents.Select(static e => e.CacheHit));
    }

    private CudaTranspileCache NewCache() =>
        new(
            new CudaCacheStore(new CudaCacheOptions { Directory = directory.Path, Events = cacheEvents.Add }),
            new CudaRuntimeEvents(stageEvents.Add));

    private static void AssertEqual(CudaTranspilationResult expected, CudaTranspilationResult actual)
    {
        Assert.Equal(expected.Source, actual.Source);
        Assert.Equal(expected.SourceSha256, actual.SourceSha256);
        AssertSequence(expected.EntryPoints, actual.EntryPoints);
        AssertSequence(expected.SourceMap, actual.SourceMap);
        Assert.NotEmpty(actual.EntryPoints);
        Assert.NotEmpty(actual.SourceMap);
        var left = expected.Manifest;
        var right = actual.Manifest;
        Assert.Equal(left.Kernels.Length, right.Kernels.Length);
        Assert.NotEmpty(right.Kernels);
        for (var index = 0; index < left.Kernels.Length; index++)
        {
            Assert.Equal(left.Kernels[index].CudaName, right.Kernels[index].CudaName);
            Assert.Equal(left.Kernels[index].ManagedName, right.Kernels[index].ManagedName);
            AssertSequence(left.Kernels[index].Parameters, right.Kernels[index].Parameters);
        }
        Assert.Equal(left.DeviceFunctions.Length, right.DeviceFunctions.Length);
        for (var index = 0; index < left.DeviceFunctions.Length; index++)
        {
            var one = left.DeviceFunctions[index];
            var other = right.DeviceFunctions[index];
            Assert.Equal((one.CudaName, one.ManagedName, one.ReturnType, one.Kind), (other.CudaName, other.ManagedName, other.ReturnType, other.Kind));
            AssertSequence(one.Parameters, other.Parameters);
        }
        AssertSequence(left.ConstantArrays, right.ConstantArrays);
        Assert.Equal(left.Structs.Length, right.Structs.Length);
        for (var index = 0; index < left.Structs.Length; index++)
        {
            var one = left.Structs[index];
            var other = right.Structs[index];
            Assert.Equal((one.CudaName, one.ManagedName, one.Size, one.Alignment), (other.CudaName, other.ManagedName, other.Size, other.Alignment));
            AssertSequence(one.Fields, other.Fields);
        }
    }

    private static void AssertSequence<T>(ImmutableArray<T> expected, ImmutableArray<T> actual) =>
        Assert.Equal([.. expected], [.. actual]);
}
