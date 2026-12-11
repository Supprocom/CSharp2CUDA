using Supprocom.CSharp2CUDA;
using Supprocom.CSharp2CUDA.Runtime;

// Exit codes: 0 the GPU result matched the CPU result; 1 it did not; 3 no usable NVRTC or GPU (the reason is printed).
const int Count = 1000;
const int Block = 128;

string reason;
CudaCompiler compiler;
CudaDevice device;
try
{
    compiler = new CudaCompiler(CudaLibraries.Load());
    if (CudaDevice.Count < 1)
    {
        Console.WriteLine("consumer-cuda-smoke: unavailable: the driver reports no device");
        return 3;
    }
    device = CudaDevice.Get(0);
}
catch (Exception exception) when (exception is CudaLibraryNotFoundException or CudaDriverException)
{
    reason = exception.Message;
    Console.WriteLine("consumer-cuda-smoke: unavailable: " + reason);
    return 3;
}

var kernelPath = Path.Combine(AppContext.BaseDirectory, "Kernel.cs");
var cacheDirectory = Path.Combine(Path.GetTempPath(), "consumer-cuda-smoke-" + Guid.NewGuid().ToString("N"));
try
{
    var store = new CudaCacheStore(new CudaCacheOptions { Directory = cacheDirectory });
    var transpiled = new CudaTranspileCache(store).TranspileSources(
        [new CudaSourceText("Kernel.cs", File.ReadAllText(kernelPath))]);
    if (!transpiled.Diagnostics.IsEmpty)
    {
        Console.WriteLine("consumer-cuda-smoke: transpile reported diagnostics: " + string.Join("; ", transpiled.Diagnostics));
        return 1;
    }

    var (major, minor) = device.ComputeCapability;
    var image = new CudaCompileCache(compiler, store).Compile(new CudaCompileRequest
    {
        Source = transpiled.Source,
        ProgramName = "smoke.cu",
        Target = CudaTarget.Real(major, minor),
        Options = new CudaCompileOptions { Math = CudaMathMode.ExactMath },
    });

    var input = new int[Count];
    var expected = new int[Count];
    for (var index = 0; index < Count; index++)
    {
        input[index] = (index * 7) - 500;
        expected[index] = (input[index] * 3) + 1;
    }

    using var context = CudaContext.RetainPrimary(device);
    using var module = CudaModule.Load(context, image.Bytes.AsSpan());
    using var buffer = CudaDeviceBuffer.Allocate(context, (ulong)(Count * sizeof(int)));
    buffer.CopyFrom(System.Runtime.InteropServices.MemoryMarshal.AsBytes(input.AsSpan()));
    ulong pointer = buffer.DevicePointer;
    int count = Count;
    var arguments = new nint[2];
    unsafe
    {
        arguments[0] = (nint)(&pointer);
        arguments[1] = (nint)(&count);
        module.Launch(
            module.GetFunction("smoke_scale"),
            ((uint)((Count + Block - 1) / Block), 1, 1),
            ((uint)Block, 1, 1),
            0,
            arguments);
    }
    module.Synchronize();
    var actual = new int[Count];
    buffer.CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(actual.AsSpan()));

    for (var index = 0; index < Count; index++)
    {
        if (actual[index] != expected[index])
        {
            Console.WriteLine($"consumer-cuda-smoke: mismatch at {index}: gpu {actual[index]}, cpu {expected[index]}");
            return 1;
        }
    }

    Console.WriteLine(
        $"consumer-cuda-smoke: ok elements={Count} device=\"{device.Name}\" target=sm_{major}{minor} source-sha256={transpiled.SourceSha256}");
    return 0;
}
finally
{
    if (Directory.Exists(cacheDirectory))
        Directory.Delete(cacheDirectory, recursive: true);
}
