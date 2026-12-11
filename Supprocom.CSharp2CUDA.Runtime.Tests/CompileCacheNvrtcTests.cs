using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Nvrtc")]
public sealed class CompileCacheNvrtcTests : IDisposable
{
    private readonly TempCacheDirectory directory = new();
    private readonly List<CudaCacheEvent> events = [];

    public void Dispose() => directory.Dispose();

    [Fact]
    public void RealCompileMissesThenHitsMemoryThenHitsDiskFromANewStore()
    {
        var compiler = new CudaCompiler(CudaLibraries.Load());
        var request = new CudaCompileRequest
        {
            Source = "extern \"C\" __global__ void k(int* p) { *p = 1; }",
            ProgramName = "cached.cu",
            Target = CudaTarget.Real(8, 6),
        };

        var first = new CudaCompileCache(compiler, NewStore()).Compile(request);
        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.Stored], CacheTestKeys.Kinds(events));
        events.Clear();
        var cache = new CudaCompileCache(compiler, NewStore());
        var disk = cache.Compile(request);
        Assert.Equal([CudaCacheEventKind.DiskHit], CacheTestKeys.Kinds(events));
        events.Clear();
        var memory = cache.Compile(request);

        Assert.Equal([CudaCacheEventKind.MemoryHit], CacheTestKeys.Kinds(events));
        Assert.NotEmpty(first.Bytes);
        Assert.True(first.Bytes.AsSpan().SequenceEqual(disk.Bytes.AsSpan()));
        Assert.True(first.Bytes.AsSpan().SequenceEqual(memory.Bytes.AsSpan()));
        Assert.Equal(first.Options, disk.Options, StringComparer.Ordinal);
    }

    private CudaCacheStore NewStore() => new(new CudaCacheOptions { Directory = directory.Path, Events = events.Add });
}
