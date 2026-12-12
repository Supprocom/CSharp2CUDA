namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal sealed class PipelineResult(
    double compileMilliseconds,
    double linkMilliseconds,
    double loadMilliseconds,
    string compileCache,
    string linkCache,
    IReadOnlyList<int> partSizes,
    byte[] linkedCubin,
    LoadedModule module) : IDisposable
{
    public double CompileMilliseconds { get; } = compileMilliseconds;
    public double LinkMilliseconds { get; } = linkMilliseconds;
    public double LoadMilliseconds { get; } = loadMilliseconds;
    public string CompileCache { get; } = compileCache;
    public string LinkCache { get; } = linkCache;
    public IReadOnlyList<int> PartSizes { get; } = partSizes;
    public byte[] LinkedCubin { get; } = linkedCubin;
    public LoadedModule Module { get; } = module;

    public void Dispose() => Module.Dispose();
}
