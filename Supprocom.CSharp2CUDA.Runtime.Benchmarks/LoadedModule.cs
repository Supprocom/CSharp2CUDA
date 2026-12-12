namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal abstract class LoadedModule : IDisposable
{
    public abstract bool HasFunction(string name);

    public abstract void Dispose();
}
