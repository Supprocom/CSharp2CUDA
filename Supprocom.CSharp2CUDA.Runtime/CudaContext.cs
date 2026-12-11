namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaContext : IDisposable
{
    private readonly CudaDevice device;
    private bool disposed;

    private CudaContext(CudaDevice device, nint handle)
    {
        this.device = device;
        Handle = handle;
    }

    internal nint Handle { get; }

    public static CudaContext RetainPrimary(CudaDevice device)
    {
        CudaDevice.EnsureInitialized();
        CudaDriverException.Require(
            DriverNative.DevicePrimaryCtxRetain(out var handle, device.Handle),
            "cuDevicePrimaryCtxRetain");
        return new CudaContext(device, handle);
    }

    public void MakeCurrent() =>
        CudaDriverException.Require(DriverNative.CtxSetCurrent(Handle), "cuCtxSetCurrent");

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        CudaDriverException.Require(
            DriverNative.DevicePrimaryCtxRelease(device.Handle),
            "cuDevicePrimaryCtxRelease");
    }
}
