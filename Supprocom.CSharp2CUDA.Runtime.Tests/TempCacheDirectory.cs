namespace Supprocom.CSharp2CUDA.Runtime.Tests;

internal sealed class TempCacheDirectory : IDisposable
{
    private readonly DirectoryInfo directory = Directory.CreateTempSubdirectory("c2c-cache-test-");

    public string Path => directory.FullName;

    public void Dispose() => directory.Delete(recursive: true);
}
