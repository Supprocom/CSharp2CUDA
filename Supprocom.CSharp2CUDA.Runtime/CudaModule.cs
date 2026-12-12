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
        ArgumentNullException.ThrowIfNull(context);
        var timer = Stopwatch.StartNew();
        context.MakeCurrent();
        var terminated = CudaImages.EnsureTerminated(image);
        nint module;
        fixed (byte* data = terminated)
            context.Require(DriverNative.ModuleLoadData(out module, data), "cuModuleLoadData");
        events?.Publish(new CudaStageEvent(CudaStage.Load, "module", timer.Elapsed));
        return new CudaModule(context, module);
    }

    public CudaFunction GetFunction(string name)
    {
        context.MakeCurrent();
        context.Require(
            DriverNative.ModuleGetFunction(out var function, handle, name),
            "cuModuleGetFunction");
        return new CudaFunction(name, function);
    }

    public CudaGlobal GetGlobal(string name)
    {
        context.MakeCurrent();
        context.Require(
            DriverNative.ModuleGetGlobal(out var pointer, out var size, handle, name),
            "cuModuleGetGlobal");
        return new CudaGlobal(pointer, size);
    }

    /// <summary>
    /// Sets a runtime-mode <c>[CudaParameter]</c> symbol. The value's size must equal the symbol's size.
    /// </summary>
    public void SetParameter<T>(string cudaName, T value)
        where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(cudaName);
        var global = GetGlobal(cudaName);
        if (global.Size != (ulong)sizeof(T))
        {
            throw new ArgumentException(
                $"Parameter '{cudaName}' is {global.Size} bytes but {typeof(T).Name} is {sizeof(T)} bytes.",
                nameof(value));
        }

        context.MakeCurrent();
        context.Require(
            DriverNative.MemcpyHtoD(global.DevicePointer, (byte*)&value, (nuint)sizeof(T)),
            "cuMemcpyHtoD");
    }

    /// <summary>
    /// Sets a runtime-mode parameter described by the manifest. The parameter must be in runtime mode and
    /// <typeparamref name="T"/> must be its CUDA type.
    /// </summary>
    public void SetParameter<T>(CudaManifestSpecialization parameter, T value)
        where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(parameter);
        if (parameter.Mode != CudaParameterMode.Runtime)
        {
            throw new InvalidOperationException(
                $"Parameter '{parameter.ManagedName}' is baked: baked parameters are compiled in.");
        }

        var expected = CudaTypeNames.For(typeof(T));
        if (!string.Equals(expected, parameter.CudaType, StringComparison.Ordinal))
        {
            throw new ArgumentException(
                $"Parameter '{parameter.ManagedName}' has CUDA type '{parameter.CudaType}' but {typeof(T).Name} is '{expected ?? "not a primitive"}'.",
                nameof(value));
        }

        SetParameter(parameter.CudaName, value);
    }

    public void Launch(
        CudaFunction function,
        (uint x, uint y, uint z) grid,
        (uint x, uint y, uint z) block,
        uint sharedBytes,
        ReadOnlySpan<nint> argumentPointers)
    {
        ArgumentNullException.ThrowIfNull(function);
        context.MakeCurrent();
        fixed (nint* arguments = argumentPointers)
        {
            context.Require(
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
        context.Require(DriverNative.CtxSynchronize(), "cuCtxSynchronize");
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.MakeCurrentOnDispose();
        context.RequireOnDispose(DriverNative.ModuleUnload(handle), "cuModuleUnload");
    }
}
