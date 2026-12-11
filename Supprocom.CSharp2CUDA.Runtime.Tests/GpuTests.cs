using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Gpu")]
public sealed unsafe class GpuTests
{
    private const string VectorAddSource = """
        extern "C" __global__ void vadd(const int* a, const int* b, int* c, int n)
        {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) c[i] = a[i] + b[i];
        }
        """;

    private const string TrapSource = "extern \"C\" __global__ void trap_kernel() { asm(\"trap;\"); }";

    private const string LinkUnitA = "__device__ int f(int x) { return x * 2 + 1; }";

    private const string LinkUnitB = """
        extern __device__ int f(int x);
        extern "C" __global__ void use_f(int* output, int n)
        {
            int i = threadIdx.x;
            if (i < n) output[i] = f(i);
        }
        """;

    private const string GlobalSource = """
        __device__ int g = 42;
        extern "C" __global__ void touch() { }
        """;

    private const string TranspiledSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class EndToEnd
        {
            [CudaGlobal(Name = "scale_values")]
            private static void Kernel(float* input, float* output, int count)
            {
                int index = Cuda.BlockIdx.X * Cuda.BlockDim.X + Cuda.ThreadIdx.X;
                if (index < count)
                    output[index] = (input[index] * 1.5f + 0.25f) / 3.0f;
            }
        }
        """;

    [Fact]
    public void VectorAddProducesExactValues()
    {
        using var gpu = new GpuSession();
        var image = gpu.Compile(VectorAddSource, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        const int count = 1000;
        var a = new int[count];
        var b = new int[count];
        for (var index = 0; index < count; index++)
        {
            a[index] = index;
            b[index] = index * 3;
        }
        using var deviceA = gpu.Upload<int>(a);
        using var deviceB = gpu.Upload<int>(b);
        using var deviceC = CudaDeviceBuffer.Allocate(gpu.Context, count * sizeof(int));

        Run(module, module.GetFunction("vadd"), 4, 256, deviceA.DevicePointer, deviceB.DevicePointer, deviceC.DevicePointer, count);
        module.Synchronize();

        var result = GpuSession.Download<int>(deviceC, count);
        for (var index = 0; index < count; index++)
            Assert.Equal(index * 4, result[index]);
    }

    [Fact]
    public void LinkedRelocatableUnitsCallAcrossUnits()
    {
        using var gpu = new GpuSession();
        var unitA = gpu.Compile(LinkUnitA, CudaTargetKind.Virtual, relocatable: true);
        var unitB = gpu.Compile(LinkUnitB, CudaTargetKind.Virtual, relocatable: true);
        using var linker = CudaLinker.Create(gpu.Context, new CudaLinkOptions());
        linker.Add(unitA);
        linker.Add(unitB);
        var cubin = linker.Complete();
        using var module = CudaModule.Load(gpu.Context, cubin.AsSpan());
        const int count = 16;
        using var output = CudaDeviceBuffer.Allocate(gpu.Context, count * sizeof(int));

        RunTwo(module, module.GetFunction("use_f"), output.DevicePointer, count);
        module.Synchronize();

        var result = GpuSession.Download<int>(output, count);
        for (var index = 0; index < count; index++)
            Assert.Equal((index * 2) + 1, result[index]);
    }

    [Fact]
    public void GetGlobalReadsTheInitialValue()
    {
        using var gpu = new GpuSession();
        var image = gpu.Compile(GlobalSource, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());

        var global = module.GetGlobal("g");

        Assert.Equal(4UL, global.Size);
        var value = 0;
        gpu.Context.MakeCurrent();
        CudaDriverException.Require(
            DriverNative.MemcpyDtoH((byte*)&value, global.DevicePointer, sizeof(int)),
            "cuMemcpyDtoH");
        Assert.Equal(42, value);
    }

    [Fact]
    public void DriverErrorsCarryCodeNameAndOperation()
    {
        using var gpu = new GpuSession();
        var image = gpu.Compile(GlobalSource, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());

        var exception = Assert.Throws<CudaDriverException>(() => module.GetFunction("no_such_function"));

        Assert.NotEqual(0, exception.Code);
        Assert.Equal("CUDA_ERROR_NOT_FOUND", exception.ErrorName);
        Assert.Equal("cuModuleGetFunction", exception.Operation);
    }

    [Fact]
    public void TranspiledKernelMatchesTheCpu()
    {
        var result = CudaTranspiler.Transpile(CreateCompilation(TranspiledSource));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        const int count = 257;
        var input = new float[count];
        for (var index = 0; index < count; index++)
            input[index] = (index * 0.37f) - 11.0f;
        using var deviceInput = gpu.Upload<float>(input);
        using var deviceOutput = CudaDeviceBuffer.Allocate(gpu.Context, count * sizeof(float));

        RunScale(module, module.GetFunction("scale_values"), deviceInput.DevicePointer, deviceOutput.DevicePointer, count);
        module.Synchronize();

        var actual = GpuSession.Download<float>(deviceOutput, count);
        for (var index = 0; index < count; index++)
            Assert.Equal((input[index] * 1.5f + 0.25f) / 3.0f, actual[index]);
    }

    [Fact]
    public void StickyErrorIsPreservedAsTheInnerExceptionOfDispose()
    {
        using var gpu = new GpuSession(ownContext: true);
        var image = gpu.Compile(TrapSource, CudaTargetKind.Real);
        var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        var function = module.GetFunction("trap_kernel");
        module.Launch(function, (1, 1, 1), (1, 1, 1), 0, default);

        var first = Assert.Throws<CudaDriverException>(module.Synchronize);
        var moduleDispose = Assert.Throws<CudaDriverException>(module.Dispose);

        Assert.Same(first, moduleDispose.InnerException);
        var contextDispose = Record.Exception(gpu.Context.Dispose);
        if (contextDispose is not null)
            Assert.Same(first, contextDispose.InnerException);
    }

    private static void Run(
        CudaModule module,
        CudaFunction function,
        uint grid,
        uint block,
        ulong a,
        ulong b,
        ulong c,
        int count)
    {
        var arguments = stackalloc nint[4];
        arguments[0] = (nint)(&a);
        arguments[1] = (nint)(&b);
        arguments[2] = (nint)(&c);
        arguments[3] = (nint)(&count);
        module.Launch(function, (grid, 1, 1), (block, 1, 1), 0, new ReadOnlySpan<nint>(arguments, 4));
    }

    private static void RunTwo(CudaModule module, CudaFunction function, ulong output, int count)
    {
        var arguments = stackalloc nint[2];
        arguments[0] = (nint)(&output);
        arguments[1] = (nint)(&count);
        module.Launch(function, (1, 1, 1), (32, 1, 1), 0, new ReadOnlySpan<nint>(arguments, 2));
    }

    private static void RunScale(CudaModule module, CudaFunction function, ulong input, ulong output, int count)
    {
        var arguments = stackalloc nint[3];
        arguments[0] = (nint)(&input);
        arguments[1] = (nint)(&output);
        arguments[2] = (nint)(&count);
        module.Launch(function, (3, 1, 1), (128, 1, 1), 0, new ReadOnlySpan<nint>(arguments, 3));
    }

    private static CSharpCompilation CreateCompilation(string source)
    {
        var references = new Dictionary<string, MetadataReference>(StringComparer.Ordinal);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trusted)
        {
            foreach (var path in trusted.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }
        var corePath = typeof(Cuda).Assembly.Location;
        references[corePath] = MetadataReference.CreateFromFile(corePath);
        return CSharpCompilation.Create(
            "Supprocom.CSharp2CUDA.Runtime.Tests.Input",
            [CSharpSyntaxTree.ParseText(source, new CSharpParseOptions(LanguageVersion.CSharp14), "input.cs")],
            [.. references.Values],
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Enable));
    }

    private sealed class GpuSession : IDisposable
    {
        private readonly CudaCompiler compiler = new(CudaLibraries.Load());
        private readonly CudaDevice device = CudaDevice.Get(0);

        public GpuSession(bool ownContext = false)
        {
            Context = ownContext ? CudaContext.CreateOwned(device) : CudaContext.RetainPrimary(device);
        }

        public CudaContext Context { get; }

        public CudaCompiledImage Compile(string source, CudaTargetKind kind, bool relocatable = false)
        {
            var (major, minor) = device.ComputeCapability;
            return compiler.Compile(new CudaCompileRequest
            {
                Source = source,
                ProgramName = "gpu-test.cu",
                Target = kind == CudaTargetKind.Real ? CudaTarget.Real(major, minor) : CudaTarget.Virtual(major, minor),
                Options = new CudaCompileOptions { Relocatable = relocatable },
            });
        }

        public CudaDeviceBuffer Upload<T>(T[] values)
            where T : unmanaged
        {
            var bytes = MemoryMarshal.AsBytes(values.AsSpan());
            var buffer = CudaDeviceBuffer.Allocate(Context, (ulong)bytes.Length);
            buffer.CopyFrom(bytes);
            return buffer;
        }

        public static T[] Download<T>(CudaDeviceBuffer buffer, int count)
            where T : unmanaged
        {
            var values = new T[count];
            buffer.CopyTo(MemoryMarshal.AsBytes(values.AsSpan()));
            return values;
        }

        public void Dispose() => Context.Dispose();
    }
}
