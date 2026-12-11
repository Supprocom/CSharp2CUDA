using System.Collections.Immutable;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class CacheStoreTests : IDisposable
{
    private readonly TempCacheDirectory directory = new();
    private readonly List<CudaCacheEvent> events = [];

    public void Dispose() => directory.Dispose();

    [Fact]
    public void FirstCallMissesThenStoresThenHitsMemoryThenHitsDiskFromANewStore()
    {
        var store = NewStore();
        var key = CacheTestKeys.Key("a");
        var produced = 0;
        Func<byte[]> produce = () =>
        {
            produced++;
            return CacheTestKeys.Payload(100, 1);
        };

        var first = store.GetOrAdd(key, "test", produce);
        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.Stored], CacheTestKeys.Kinds(events));
        events.Clear();
        var second = store.GetOrAdd(key, "test", produce);
        Assert.Equal([CudaCacheEventKind.MemoryHit], CacheTestKeys.Kinds(events));
        events.Clear();
        var third = NewStore().GetOrAdd(key, "test", produce);

        Assert.Equal([CudaCacheEventKind.DiskHit], CacheTestKeys.Kinds(events));
        Assert.Equal(1, produced);
        Assert.Equal(first, second);
        Assert.Equal(first, third);
    }

    [Fact]
    public void ADifferentKeyMissesAgain()
    {
        var store = NewStore();
        var produced = 0;
        Func<byte[]> produce = () =>
        {
            produced++;
            return CacheTestKeys.Payload(10, 1);
        };

        _ = store.GetOrAdd(CacheTestKeys.Key("a"), "test", produce);
        _ = store.GetOrAdd(CacheTestKeys.Key("b"), "test", produce);

        Assert.Equal(2, produced);
    }

    [Fact]
    public void ReturnedArraysAreIndependentCopies()
    {
        var store = NewStore();
        var key = CacheTestKeys.Key("copy");

        var first = store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(10, 1));
        first[0] ^= 0xFF;
        var second = store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(10, 9));

        Assert.Equal(CacheTestKeys.Payload(10, 1), second);
    }

    [Fact]
    public void ConcurrentCallersOfOneKeyRunTheProducerOnce()
    {
        var store = NewStore();
        var key = CacheTestKeys.Key("concurrent");
        var produced = 0;
        var results = new byte[8][];

        Parallel.For(
            0,
            results.Length,
            index => results[index] = store.GetOrAdd(
                key,
                "test",
                () =>
                {
                    _ = Interlocked.Increment(ref produced);
                    Thread.Sleep(100);
                    return CacheTestKeys.Payload(50, 3);
                }));

        Assert.Equal(1, produced);
        Assert.All(results, result => Assert.Equal(CacheTestKeys.Payload(50, 3), result));
    }

    [Fact]
    public void EvictionKeepsTheNewestThreeOfFiveAndReportsTheOldestTwo()
    {
        const int payload = 1000;
        var entryBytes = 80 + payload;
        var store = NewStore(maxBytes: 3 * entryBytes, maxMemoryBytes: 0);
        var keys = new List<CudaCacheKey>();
        for (var index = 0; index < 5; index++)
        {
            var key = CacheTestKeys.Key("evict" + index);
            keys.Add(key);
            _ = store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(payload, 1));
            Thread.Sleep(40);
        }

        var remaining = new DirectoryInfo(directory.Path).GetFiles("*.c2c");
        long total = 0;
        foreach (var file in remaining)
            total += file.Length;
        Assert.Equal(3, remaining.Length);
        Assert.True(total <= 3 * entryBytes);
        Assert.False(File.Exists(Path.Combine(directory.Path, keys[0] + ".c2c")));
        Assert.False(File.Exists(Path.Combine(directory.Path, keys[1] + ".c2c")));
        Assert.True(File.Exists(Path.Combine(directory.Path, keys[4] + ".c2c")));
        var evicted = events.Where(static e => e.Kind == CudaCacheEventKind.Evicted).Select(static e => e.KeyHex).ToList();
        Assert.Equal([keys[0].ToString(), keys[1].ToString()], evicted);
        Assert.All(
            events.Where(static e => e.Kind == CudaCacheEventKind.Evicted),
            e => Assert.Equal(entryBytes, e.Bytes));
    }

    [Fact]
    public void MemoryLayerEvictionIsReported()
    {
        var store = NewStore(maxMemoryBytes: 2500);
        var keys = new[] { CacheTestKeys.Key("m0"), CacheTestKeys.Key("m1"), CacheTestKeys.Key("m2") };

        foreach (var key in keys)
            _ = store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(1000, 1));

        var memoryEvicted = events.Where(static e => e.Kind == CudaCacheEventKind.MemoryEvicted).ToList();
        Assert.True(memoryEvicted.Count == 1);
        Assert.Equal(keys[0].ToString(), memoryEvicted[0].KeyHex);
        Assert.Equal(1000, memoryEvicted[0].Bytes);
    }

    [Fact]
    public void APayloadLargerThanMaxBytesIsReturnedButNotStored()
    {
        var store = NewStore(maxBytes: 500);
        var key = CacheTestKeys.Key("big");

        var result = store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(1000, 1));

        Assert.Equal(CacheTestKeys.Payload(1000, 1), result);
        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.NotStored], CacheTestKeys.Kinds(events));
        Assert.False(string.IsNullOrEmpty(events[1].Reason));
        Assert.Empty(new DirectoryInfo(directory.Path).GetFiles("*.c2c"));
    }

    [Fact]
    public void HeldLockTimesOutNamingTheLockPath()
    {
        var store = NewStore(lockTimeout: TimeSpan.FromMilliseconds(200));
        var key = CacheTestKeys.Key("locked");
        var lockPath = Path.Combine(directory.Path, key + ".lock");
        using var held = new FileStream(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None);

        var exception = Assert.Throws<TimeoutException>(
            () => store.GetOrAdd(key, "test", () => CacheTestKeys.Payload(10, 1)));

        Assert.Contains(lockPath, exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void CompileCacheThroughTheStoreMissesOnceThenHitsMemoryThenDisk()
    {
        var identity = new CudaCompilerIdentity(12, 4, "sha", null);
        var backend = new FakeCompilerBackend(identity);
        var request = Request("source-1");

        var first = new CudaCompileCache(backend, NewStore()).Compile(request);
        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.Stored], CacheTestKeys.Kinds(events));
        events.Clear();
        var cache = new CudaCompileCache(backend, NewStore());
        var second = cache.Compile(request);
        Assert.Equal([CudaCacheEventKind.DiskHit], CacheTestKeys.Kinds(events));
        events.Clear();
        var third = cache.Compile(request);
        Assert.Equal([CudaCacheEventKind.MemoryHit], CacheTestKeys.Kinds(events));
        events.Clear();
        _ = cache.Compile(Request("source-2"));

        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.Stored], CacheTestKeys.Kinds(events));
        Assert.Equal(2, backend.CallCount);
        foreach (var image in new[] { second, third })
        {
            Assert.Equal(first.Kind, image.Kind);
            Assert.True(first.Bytes.AsSpan().SequenceEqual(image.Bytes.AsSpan()));
            Assert.Equal(first.Log, image.Log);
            Assert.Equal(first.Options, image.Options, StringComparer.Ordinal);
            Assert.Equal(first.Target.Kind, image.Target.Kind);
            Assert.Equal(first.Target.Major, image.Target.Major);
            Assert.Equal(first.Target.Minor, image.Target.Minor);
        }
    }

    [Fact]
    public void CompileCacheRaisesStageEventsWithCacheHit()
    {
        var stages = new List<CudaStageEvent>();
        var cache = new CudaCompileCache(
            new FakeCompilerBackend(new CudaCompilerIdentity(12, 4, "sha", null)),
            NewStore(),
            new CudaRuntimeEvents(stages.Add));

        _ = cache.Compile(Request("s"));
        _ = cache.Compile(Request("s"));

        Assert.Equal([false, true], new[] { stages[0].CacheHit, stages[1].CacheHit });
        Assert.All(stages, stage => Assert.Equal(CudaStage.Compile, stage.Stage));
    }

    private static CudaCompileRequest Request(string source) =>
        new() { Source = source, ProgramName = "k.cu", Target = CudaTarget.Real(8, 6) };

    private CudaCacheStore NewStore(
        long maxBytes = 1024 * 1024,
        long maxMemoryBytes = 1024 * 1024,
        TimeSpan? lockTimeout = null) =>
        new(new CudaCacheOptions
        {
            Directory = directory.Path,
            MaxBytes = maxBytes,
            MaxMemoryBytes = maxMemoryBytes,
            LockTimeout = lockTimeout ?? TimeSpan.FromSeconds(30),
            Events = events.Add,
        });
}
