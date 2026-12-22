using System.Collections.Immutable;
using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaLinker : IDisposable
{
    private const int JitMaxRegisters = 0;
    private const int JitErrorLogBuffer = 5;
    private const int JitErrorLogBufferSizeBytes = 6;
    private const int JitOptimizationLevel = 7;
    private const int InputCubin = 0;
    private const int InputPtx = 1;
    private const int MaxLinkOptions = 4;

    private readonly CudaContext context;
    private readonly nint state;
    private readonly byte* errorLog;
    private readonly nint* optionValues;
    private readonly CudaRuntimeEvents? events;
    private readonly Stopwatch timer = Stopwatch.StartNew();
    private int inputCount;
    private bool disposed;

    private CudaLinker(
        CudaContext context,
        nint state,
        byte* errorLog,
        nint* optionValues,
        CudaRuntimeEvents? events)
    {
        this.context = context;
        this.state = state;
        this.errorLog = errorLog;
        this.optionValues = optionValues;
        this.events = events;
    }

    public static CudaLinker Create(
        CudaContext context,
        CudaLinkOptions options,
        CudaRuntimeEvents? events = null)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(options);
        context.MakeCurrent();
        var log = (byte*)NativeMemory.AllocZeroed((nuint)options.ErrorLogBytes);
        var keys = stackalloc int[MaxLinkOptions];
        // The driver writes output options such as the log size into this array for as long as the link state
        // exists, so it lives as long as the linker and not only as long as this call.
        var values = (nint*)NativeMemory.AllocZeroed(MaxLinkOptions, (nuint)sizeof(nint));
        uint count = 0;
        if (options.MaxRegisters != 0)
        {
            keys[count] = JitMaxRegisters;
            values[count++] = options.MaxRegisters;
        }
        keys[count] = JitOptimizationLevel;
        values[count++] = options.OptimizationLevel;
        keys[count] = JitErrorLogBufferSizeBytes;
        values[count++] = options.ErrorLogBytes;
        keys[count] = JitErrorLogBuffer;
        values[count++] = (nint)log;
        var result = DriverNative.LinkCreate(count, keys, values, out var state);
        if (result != 0)
        {
            var text = ReadLog(log);
            NativeMemory.Free(log);
            NativeMemory.Free(values);
            context.Require(result, "cuLinkCreate", text);
        }
        return new CudaLinker(context, state, log, values, events);
    }

    public void Add(CudaCompiledImage image)
    {
        ArgumentNullException.ThrowIfNull(image);
        context.MakeCurrent();
        var isPtx = image.Kind == CudaImageKind.Ptx;
        var data = isPtx
            ? CudaImages.TerminatePtx(image.Bytes.AsSpan())
            : image.Bytes.AsSpan().ToArray();
        var name = $"csharp2cuda-linked-{inputCount++}{(isPtx ? ".ptx" : ".cubin")}";
        fixed (byte* pointer = data)
        {
            Require(
                DriverNative.LinkAddData(
                    state,
                    isPtx ? InputPtx : InputCubin,
                    pointer,
                    (nuint)data.Length,
                    name,
                    0,
                    null,
                    null),
                "cuLinkAddData");
        }
    }

    public ImmutableArray<byte> Complete()
    {
        context.MakeCurrent();
        Require(DriverNative.LinkComplete(state, out var image, out var size), "cuLinkComplete");
        var linked = ImmutableArray.Create(new ReadOnlySpan<byte>((void*)image, checked((int)size)));
        events?.Publish(new CudaStageEvent(CudaStage.Link, "link", timer.Elapsed));
        return linked;
    }

    public void Dispose()
    {
        if (disposed)
            return;
        disposed = true;
        context.MakeCurrentOnDispose();
        var result = DriverNative.LinkDestroy(state);
        NativeMemory.Free(errorLog);
        NativeMemory.Free(optionValues);
        context.RequireOnDispose(result, "cuLinkDestroy");
    }

    private static string ReadLog(byte* log) => Marshal.PtrToStringUTF8((nint)log) ?? string.Empty;

    private void Require(int result, string operation)
    {
        if (result != 0)
            context.Require(result, operation, ReadLog(errorLog));
    }
}
