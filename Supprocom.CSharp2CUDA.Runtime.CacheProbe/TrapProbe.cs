using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.Runtime.CacheProbe;

// Runs a kernel that executes a device trap and reports how the sticky error reaches Dispose. A device trap poisons
// the whole process on some drivers, so this runs in a child process of its own.
internal static class TrapProbe
{
    private const string Source = "extern \"C\" __global__ void trap_kernel() { asm(\"trap;\"); }";

    internal static int Run()
    {
        var device = CudaDevice.Get(0);
        var (major, minor) = device.ComputeCapability;
        var image = new CudaCompiler(CudaLibraries.Load()).Compile(
            new CudaCompileRequest
            {
                Source = Source,
                ProgramName = "trap.cu",
                Target = CudaTarget.Real(major, minor),
            });
        using var context = CudaContext.RetainPrimary(device);
        var module = CudaModule.Load(context, image.Bytes.AsSpan());
        module.Launch(module.GetFunction("trap_kernel"), (1, 1, 1), (1, 1, 1), 0, default);
        var first = Capture(module.Synchronize);
        Console.Out.WriteLine($"synchronize: {Describe(first)}");
        var moduleDispose = Capture(module.Dispose);
        Console.Out.WriteLine($"module-dispose: {Describe(moduleDispose)}");
        Console.Out.WriteLine($"module-dispose-inner-is-first: {first is not null && ReferenceEquals(moduleDispose?.InnerException, first)}");
        var contextDispose = Capture(context.Dispose);
        Console.Out.WriteLine($"context-dispose: {Describe(contextDispose)}");
        Console.Out.WriteLine($"context-dispose-inner-is-first: {contextDispose is null || ReferenceEquals(contextDispose.InnerException, first)}");
        return 0;
    }

    private static CudaDriverException? Capture(Action action)
    {
        try
        {
            action();
            return null;
        }
        catch (CudaDriverException exception)
        {
            return exception;
        }
    }

    private static string Describe(CudaDriverException? exception) =>
        exception is null ? "none" : $"{exception.Code} {exception.ErrorName} {exception.Operation}";
}
