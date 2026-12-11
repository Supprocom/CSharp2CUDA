namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaContext : IDisposable
{
    private readonly CudaDevice device;
    private readonly bool owned;
    private CudaDriverException? firstError;
    private bool disposed;

    private CudaContext(CudaDevice device, nint handle, bool owned)
    {
        this.device = device;
        this.owned = owned;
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
        return new CudaContext(device, handle, false);
    }

    internal static CudaContext CreateOwned(CudaDevice device)
    {
        CudaDevice.EnsureInitialized();
        CudaDriverException.Require(DriverNative.CtxCreate(out var handle, 0, device.Handle), "cuCtxCreate");
        return new CudaContext(device, handle, true);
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
        if (owned)
            RequireOnDispose(DriverNative.CtxDestroy(Handle), "cuCtxDestroy");
        else
            RequireOnDispose(DriverNative.DevicePrimaryCtxRelease(device.Handle), "cuDevicePrimaryCtxRelease");
    }
}
