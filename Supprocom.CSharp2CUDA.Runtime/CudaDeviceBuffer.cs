namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaDeviceBuffer : IDisposable
{
    private readonly CudaContext context;
    private bool disposed;

    private CudaDeviceBuffer(CudaContext context, ulong devicePointer)
    {
        this.context = context;
        DevicePointer = devicePointer;
    }

    public ulong DevicePointer { get; }

    public static CudaDeviceBuffer Allocate(CudaContext context, ulong bytes)
    {
        context.MakeCurrent();
        CudaDriverException.Require(DriverNative.MemAlloc(out var pointer, (nuint)bytes), "cuMemAlloc");
        return new CudaDeviceBuffer(context, pointer);
    }

    public void CopyFrom(ReadOnlySpan<byte> source)
    {
        context.MakeCurrent();
        fixed (byte* data = source)
            CudaDriverException.Require(
                DriverNative.MemcpyHtoD(DevicePointer, data, (nuint)source.Length),
                "cuMemcpyHtoD");
    }

    public void CopyTo(Span<byte> destination)
    {
        context.MakeCurrent();
        fixed (byte* data = destination)
            CudaDriverException.Require(
                DriverNative.MemcpyDtoH(data, DevicePointer, (nuint)destination.Length),
                "cuMemcpyDtoH");
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.MakeCurrent();
        CudaDriverException.Require(DriverNative.MemFree(DevicePointer), "cuMemFree");
    }
}
