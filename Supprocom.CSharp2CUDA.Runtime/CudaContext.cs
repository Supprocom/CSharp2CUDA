namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaContext : IDisposable
{
    private readonly CudaDevice device;
    private CudaDriverException? firstError;
    private bool disposed;

    private CudaContext(CudaDevice device, nint handle)
    {
        this.device = device;
        Handle = handle;
    }

    internal nint Handle { get; }
    internal CudaDevice Device => device;

    public static CudaContext RetainPrimary(CudaDevice device)
    {
        ArgumentNullException.ThrowIfNull(device);
        CudaDevice.EnsureInitialized();
        CudaDriverException.Require(
            DriverNative.DevicePrimaryCtxRetain(out var handle, device.Handle),
            "cuDevicePrimaryCtxRetain");
        return new CudaContext(device, handle);
    }

    public void MakeCurrent() =>
        Require(DriverNative.CtxSetCurrent(Handle), "cuCtxSetCurrent");

    internal void Require(int result, string operation, string log = "")
    {
        if (result == 0)
            return;
        var failure = CudaDriverException.Create(result, operation, log);
        _ = Interlocked.CompareExchange(ref firstError, failure, null);
        throw failure;
    }

    internal void RequireOnDispose(int result, string operation)
    {
        if (result != 0)
            throw CudaDriverException.Create(result, operation, string.Empty, firstError);
    }

    internal void MakeCurrentOnDispose() =>
        RequireOnDispose(DriverNative.CtxSetCurrent(Handle), "cuCtxSetCurrent");

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        RequireOnDispose(
            DriverNative.DevicePrimaryCtxRelease(device.Handle),
            "cuDevicePrimaryCtxRelease");
    }
}
