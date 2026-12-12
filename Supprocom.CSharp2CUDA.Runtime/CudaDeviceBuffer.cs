namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaDeviceBuffer : IDisposable
{
    private readonly CudaContext context;
    private bool disposed;

    private CudaDeviceBuffer(CudaContext context, ulong devicePointer, ulong size)
    {
        this.context = context;
        DevicePointer = devicePointer;
        Size = size;
    }

    public ulong DevicePointer { get; }

    /// <summary>Gets the allocation size in bytes.</summary>
    public ulong Size { get; }

    public static CudaDeviceBuffer Allocate(CudaContext context, ulong bytes)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.MakeCurrent();
        context.Require(DriverNative.MemAlloc(out var pointer, (nuint)bytes), "cuMemAlloc");
        return new CudaDeviceBuffer(context, pointer, bytes);
    }

    public void CopyFrom(ReadOnlySpan<byte> source)
    {
        context.MakeCurrent();
        fixed (byte* data = source)
            context.Require(
                DriverNative.MemcpyHtoD(DevicePointer, data, (nuint)source.Length),
                "cuMemcpyHtoD");
    }

    public void CopyTo(Span<byte> destination)
    {
        context.MakeCurrent();
        fixed (byte* data = destination)
            context.Require(
                DriverNative.MemcpyDtoH(data, DevicePointer, (nuint)destination.Length),
                "cuMemcpyDtoH");
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.MakeCurrentOnDispose();
        context.RequireOnDispose(DriverNative.MemFree(DevicePointer), "cuMemFree");
    }
}
