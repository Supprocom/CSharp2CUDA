using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaModule : IDisposable
{
    private readonly CudaContext context;
    private readonly nint handle;
    private bool disposed;

    private CudaModule(CudaContext context, nint handle)
    {
        this.context = context;
        this.handle = handle;
    }

    public static CudaModule Load(
        CudaContext context,
        ReadOnlySpan<byte> image,
        CudaRuntimeEvents? events = null)
    {
        var timer = Stopwatch.StartNew();
        context.MakeCurrent();
        var terminated = CudaImages.EnsureTerminated(image);
        nint module;
        fixed (byte* data = terminated)
            CudaDriverException.Require(DriverNative.ModuleLoadData(out module, data), "cuModuleLoadData");
        events?.Raise(new CudaStageEvent(CudaStage.Load, "module", timer.Elapsed));
        return new CudaModule(context, module);
    }

    public CudaFunction GetFunction(string name)
    {
        context.MakeCurrent();
        CudaDriverException.Require(
            DriverNative.ModuleGetFunction(out var function, handle, name),
            "cuModuleGetFunction");
        return new CudaFunction(name, function);
    }

    public CudaGlobal GetGlobal(string name)
    {
        context.MakeCurrent();
        CudaDriverException.Require(
            DriverNative.ModuleGetGlobal(out var pointer, out var size, handle, name),
            "cuModuleGetGlobal");
        return new CudaGlobal(pointer, size);
    }

    public void Launch(
        CudaFunction function,
        (uint x, uint y, uint z) grid,
        (uint x, uint y, uint z) block,
        uint sharedBytes,
        ReadOnlySpan<nint> argumentPointers)
    {
        context.MakeCurrent();
        fixed (nint* arguments = argumentPointers)
        {
            CudaDriverException.Require(
                DriverNative.LaunchKernel(
                    function.Handle,
                    grid.x,
                    grid.y,
                    grid.z,
                    block.x,
                    block.y,
                    block.z,
                    sharedBytes,
                    0,
                    arguments,
                    0),
                "cuLaunchKernel");
        }
    }

    public void Synchronize()
    {
        context.MakeCurrent();
        CudaDriverException.Require(DriverNative.CtxSynchronize(), "cuCtxSynchronize");
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.MakeCurrent();
        CudaDriverException.Require(DriverNative.ModuleUnload(handle), "cuModuleUnload");
    }
}
