using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Gpu")]
public sealed unsafe class LinkCacheGpuTests : IDisposable
{
    private readonly TempCacheDirectory directory = new();
    private readonly List<CudaCacheEvent> events = [];

    public void Dispose() => directory.Dispose();

    [Fact]
    public void LinkIsCachedAndTheCachedCubinRuns()
    {
        var compiler = new CudaCompiler(CudaLibraries.Load());
        var device = CudaDevice.Get(0);
        var (major, minor) = device.ComputeCapability;
        using var context = CudaContext.RetainPrimary(device);
        var unitA = Compile(compiler, "__device__ int f(int x) { return x * 2 + 1; }", major, minor);
        var unitB = Compile(
            compiler,
            "extern __device__ int f(int x);\nextern \"C\" __global__ void use_f(int* output, int n) { int i = threadIdx.x; if (i < n) output[i] = f(i); }",
            major,
            minor);
        var cache = new CudaLinkCache(new CudaCacheStore(new CudaCacheOptions { Directory = directory.Path, Events = events.Add }));

        var first = cache.Link(context, [unitA, unitB], new CudaLinkOptions());
        Assert.Equal([CudaCacheEventKind.Miss, CudaCacheEventKind.Stored], CacheTestKeys.Kinds(events));
        events.Clear();
        var second = cache.Link(context, [unitA, unitB], new CudaLinkOptions());

        Assert.Equal([CudaCacheEventKind.MemoryHit], CacheTestKeys.Kinds(events));
        Assert.True(first.AsSpan().SequenceEqual(second.AsSpan()));
        using var module = CudaModule.Load(context, second.AsSpan());
        const int count = 8;
        using var output = CudaDeviceBuffer.Allocate(context, count * sizeof(int));
        var pointer = output.DevicePointer;
        var n = count;
        var arguments = stackalloc nint[2];
        arguments[0] = (nint)(&pointer);
        arguments[1] = (nint)(&n);
        module.Launch(module.GetFunction("use_f"), (1, 1, 1), (32, 1, 1), 0, new ReadOnlySpan<nint>(arguments, 2));
        module.Synchronize();
        var result = new int[count];
        output.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(result.AsSpan()));
        for (var index = 0; index < count; index++)
            Assert.Equal((index * 2) + 1, result[index]);
    }

    private static CudaCompiledImage Compile(CudaCompiler compiler, string source, int major, int minor) =>
        compiler.Compile(new CudaCompileRequest
        {
            Source = source,
            ProgramName = "unit.cu",
            Target = CudaTarget.Virtual(major, minor),
            Options = new CudaCompileOptions { Relocatable = true },
        });
}
