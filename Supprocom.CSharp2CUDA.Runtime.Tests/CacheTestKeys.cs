namespace Supprocom.CSharp2CUDA.Runtime.Tests;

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

    public static List<CudaCacheEventKind> Kinds(IEnumerable<CudaCacheEvent> events)
    {
        var kinds = new List<CudaCacheEventKind>();
        foreach (var cacheEvent in events)
            kinds.Add(cacheEvent.Kind);
        return kinds;
    }
}
