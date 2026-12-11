namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

internal sealed class PackageModule(CudaModule module) : LoadedModule
{
    public override bool HasFunction(string name)
    {
        try
        {
            _ = module.GetFunction(name);
            return true;
        }
        catch (CudaDriverException)
        {
            return false;
        }
    }

    public override void Dispose() => module.Dispose();
}
