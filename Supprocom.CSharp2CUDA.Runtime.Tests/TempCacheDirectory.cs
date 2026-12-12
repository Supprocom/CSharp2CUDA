namespace Supprocom.CSharp2CUDA.Runtime.Tests;

// Real files needed: the cache store is a filesystem cache (atomic rename, lock files, eviction); entries are a few hundred bytes, in one test-owned directory deleted in Dispose.
internal sealed class TempCacheDirectory : IDisposable
{
    private readonly DirectoryInfo directory = Directory.CreateTempSubdirectory("c2c-cache-test-");

    public string Path => directory.FullName;

    public void Dispose() => directory.Delete(recursive: true);
}
