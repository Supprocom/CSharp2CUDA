namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// cuModuleLoadData on the linked image, as PatternResearcher does.
internal sealed unsafe class RawModule : LoadedModule
{
    private readonly nint handle;

    private RawModule(nint handle)
    {
        this.handle = handle;
    }

    internal static RawModule Load(byte[] image)
    {
        nint module;
        fixed (byte* data = image)
            CudaDriverException.Require(DriverNative.ModuleLoadData(out module, data), "cuModuleLoadData");
        return new RawModule(module);
    }

    public override bool HasFunction(string name) =>
        DriverNative.ModuleGetFunction(out _, handle, name) == 0;

    public override void Dispose() => CudaDriverException.Require(DriverNative.ModuleUnload(handle), "cuModuleUnload");
}
