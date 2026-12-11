using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

internal sealed class TempCacheDirectory : IDisposable
{
    private readonly DirectoryInfo directory = Directory.CreateTempSubdirectory("c2c-cache-test-");

    public string Path => directory.FullName;

    public void Dispose() => directory.Delete(recursive: true);
}

internal sealed class FakeCompilerBackend(CudaCompilerIdentity identity) : ICudaCompilerBackend
{
    public int CallCount { get; private set; }

    public CudaCompilerIdentity Identity { get; } = identity;

    public CudaCompiledImage Compile(CudaCompileRequest request)
    {
        CallCount++;
        var bytes = System.Text.Encoding.UTF8.GetBytes("image:" + request.Source);
        return new CudaCompiledImage(
            CudaImageKind.Ptx,
            [.. bytes],
            "log:" + request.ProgramName,
            [.. CudaCompiler.BuildOptionList(request)],
            request.Target);
    }
}

internal static class CacheTestKeys
{
    public static CudaCacheKey Key(string name) => new CudaCacheKeyBuilder("test").Add("name", name).Build();

    public static byte[] Payload(int length, byte seed)
    {
        var bytes = new byte[length];
        for (var index = 0; index < length; index++)
            bytes[index] = unchecked((byte)(seed + index));
        return bytes;
    }

    public static ImmutableArray<CudaCacheEventKind> Kinds(IEnumerable<CudaCacheEvent> events)
    {
        var kinds = ImmutableArray.CreateBuilder<CudaCacheEventKind>();
        foreach (var cacheEvent in events)
            kinds.Add(cacheEvent.Kind);
        return kinds.ToImmutable();
    }
}
