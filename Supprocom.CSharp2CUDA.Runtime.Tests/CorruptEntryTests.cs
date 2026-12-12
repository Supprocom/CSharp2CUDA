using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class CorruptEntryTests : IDisposable
{
    private readonly TempCacheDirectory directory = new();
    private readonly List<CudaCacheEvent> events = [];

    public void Dispose() => directory.Dispose();

    [Fact]
    public void TruncatedEntryIsRebuiltAndReported()
    {
        var key = Seed("truncated");
        var path = EntryPath(key);
        var bytes = File.ReadAllBytes(path);
        File.WriteAllBytes(path, bytes.AsSpan(0, bytes.Length - 10).ToArray());

        AssertRebuilt(key);
    }

    [Fact]
    public void FlippedPayloadByteIsRebuiltAndReported()
    {
        var key = Seed("flipped");
        var path = EntryPath(key);
        var bytes = File.ReadAllBytes(path);
        bytes[^1] ^= 0x01;
        File.WriteAllBytes(path, bytes);

        AssertRebuilt(key);
    }

    [Fact]
    public void EntryFileUnderAnotherKeysNameIsRebuiltAndReported()
    {
        var original = Seed("original");
        var other = CacheTestKeys.Key("other");
        File.Copy(EntryPath(original), EntryPath(other));

        AssertRebuilt(other);
    }

    private static string Describe(IEnumerable<byte> bytes) => Convert.ToHexStringLower([.. bytes]);

    private CudaCacheKey Seed(string name)
    {
        var key = CacheTestKeys.Key(name);
        _ = NewStore().GetOrAdd(key, "test", () => CacheTestKeys.Payload(200, 7));
        events.Clear();
        return key;
    }

    private void AssertRebuilt(CudaCacheKey key)
    {
        var fresh = CacheTestKeys.Payload(200, 99);

        var result = NewStore().GetOrAdd(key, "test", () => fresh);

        Assert.Equal(Describe(fresh), Describe(result));
        Assert.Contains(CudaCacheEventKind.Corrupt, CacheTestKeys.Kinds(events));
        Assert.Contains(CudaCacheEventKind.Miss, CacheTestKeys.Kinds(events));
        Assert.Equal(fresh, NewStore().GetOrAdd(key, "test", () => CacheTestKeys.Payload(200, 5)));
    }

    private string EntryPath(CudaCacheKey key) => Path.Combine(directory.Path, key + ".c2c");

    private CudaCacheStore NewStore() =>
        new(new CudaCacheOptions { Directory = directory.Path, MaxMemoryBytes = 0, Events = events.Add });
}
