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

    private const string ParameterSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Tuned
        {
            [CudaParameter] public static int Rows;
            [CudaParameter] public static int Scale = 3;

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                output[0] = Rows;
                output[1] = Scale;
            }
        }
        """;

    [Fact]
    public void RuntimeParameterIsSetThroughGetGlobalAndRead()
    {
        var result = CudaTranspiler.Transpile(
            CreateCompilation(ParameterSource),
            new CudaTranspilationOptions { RuntimeParameters = ["Demo.Tuned.Rows"] });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var parameter = result.Manifest.Parameters.First(static item => item.Mode == CudaParameterMode.Runtime);
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        using var output = CudaDeviceBuffer.Allocate(gpu.Context, 2 * sizeof(int));
        var kernel = module.GetFunction(result.EntryPoints[0].CudaName);

        foreach (var value in new[] { 77, 1234 })
        {
            module.SetParameter(parameter, value);
            RunTwo(module, kernel, output.DevicePointer, 2);
            module.Synchronize();

            var actual = GpuSession.Download<int>(output, 2);
            Assert.Equal(value, actual[0]);
            Assert.Equal(3, actual[1]);
        }

        module.SetParameter(parameter.CudaName, 5);
        RunTwo(module, kernel, output.DevicePointer, 2);
        module.Synchronize();
        Assert.Equal(5, GpuSession.Download<int>(output, 2)[0]);
    }

    [Fact]
    public void SetParameterRejectsSizeTypeAndBakedMisuse()
    {
        var result = CudaTranspiler.Transpile(
            CreateCompilation(ParameterSource),
            new CudaTranspilationOptions { RuntimeParameters = ["Demo.Tuned.Rows"] });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var runtime = result.Manifest.Parameters.First(static item => item.Mode == CudaParameterMode.Runtime);
        var baked = result.Manifest.Parameters.First(static item => item.Mode == CudaParameterMode.Baked);
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());

        var size = Assert.Throws<ArgumentException>(() => module.SetParameter(runtime.CudaName, 1L));
        Assert.Contains("4 bytes", size.Message, StringComparison.Ordinal);
        Assert.Contains("8 bytes", size.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => module.SetParameter(runtime, 1L));
        Assert.Throws<ArgumentException>(() => module.SetParameter(runtime, 1u));
        var bakedError = Assert.Throws<InvalidOperationException>(() => module.SetParameter(baked, 1));
        Assert.Contains("baked parameters are compiled in", bakedError.Message, StringComparison.Ordinal);
    }

    private const string ArrayParameterSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Summed
        {
            [CudaParameter] public static double[] Weights;

            [CudaGlobal]
            private static void Kernel(double* output)
            {
                double sum = 0.0;
                for (var index = 0; index < Weights.Length; index++)
                    sum += Weights[index];
                output[0] = sum;
            }
        }
        """;

    private static (CudaTranspilationResult Result, CudaManifestSpecialization Parameter) TranspileWeights()
    {
        var result = CudaTranspiler.Transpile(
            CreateCompilation(ArrayParameterSource),
            new CudaTranspilationOptions { RuntimeParameters = ["Demo.Summed.Weights"] });
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        return (result, result.Manifest.Parameters[0]);
    }

    [Fact]
    public void RuntimeArrayParameterIsSetThroughTheConvenienceOverloadAndSummed()
    {
        var (result, parameter) = TranspileWeights();
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        using var output = CudaDeviceBuffer.Allocate(gpu.Context, sizeof(double));
        var kernel = module.GetFunction(result.EntryPoints[0].CudaName);

        foreach (var count in new[] { 5, 64 })
        {
            var weights = new double[count];
            for (var index = 0; index < count; index++)
                weights[index] = (index * 0.37) - 1.0 / (index + 3);
            using var buffer = module.SetParameter<double>(parameter, weights);
            RunTwo(module, kernel, output.DevicePointer, 0);
            module.Synchronize();

            var expected = 0.0;
            foreach (var weight in weights)
                expected += weight;
            Assert.Equal(expected, GpuSession.Download<double>(output, 1)[0]);
        }
    }

    [Fact]
    public void RuntimeArrayParameterRejectsShortBuffersAndMisuse()
    {
        var (result, parameter) = TranspileWeights();
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        using var small = CudaDeviceBuffer.Allocate(gpu.Context, 4 * sizeof(double));

        var length = Assert.Throws<ArgumentException>(() => module.SetParameter<double>(parameter, small, 5));
        Assert.Contains("40 bytes", length.Message, StringComparison.Ordinal);
        Assert.Contains("32 bytes", length.Message, StringComparison.Ordinal);
        Assert.Throws<ArgumentException>(() => module.SetParameter<float>(parameter, small, 2));
        module.SetParameter<double>(parameter, small, 4);
        var baked = parameter with { Mode = CudaParameterMode.Baked };
        Assert.Throws<InvalidOperationException>(() => module.SetParameter<double>(baked, small, 1));
    }

    private const string GlobalTableSource = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class GlobalTable
        {
            [CudaConstant(Memory = CudaMemory.Global)]
            private static readonly int[] Table = [%TABLE%];

            [CudaGlobal]
            private static void Kernel(long* output, int unused)
            {
                if (Cuda.ThreadIdx.X != 0) return;
                long sum = 0;
                for (var i = 0; i < Table.Length; i++) sum += Table[i];
                output[0] = sum;
            }
        }
        """;

    [Fact]
    public void GlobalMemoryTableOver64KilobytesIsReadByAKernel()
    {
        var values = Enumerable.Range(0, 20000).Select(static index => (index * 7) % 1013 - 500).ToArray();
        var source = GlobalTableSource.Replace("%TABLE%", string.Join(", ", values.Select(static value => value.ToString(System.Globalization.CultureInfo.InvariantCulture))), StringComparison.Ordinal);
        var result = CudaTranspiler.Transpile(CreateCompilation(source), new CudaTranspilationOptions());
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var gpu = new GpuSession();
        var image = gpu.Compile(result.Source, CudaTargetKind.Real);
        using var module = CudaModule.Load(gpu.Context, image.Bytes.AsSpan());
        using var output = CudaDeviceBuffer.Allocate(gpu.Context, sizeof(long));
        RunTwo(module, module.GetFunction(result.EntryPoints[0].CudaName), output.DevicePointer, 0);
        module.Synchronize();

        Assert.Equal(values.Sum(static value => (long)value), GpuSession.Download<long>(output, 1)[0]);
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

        public GpuSession()
        {
            Context = CudaContext.RetainPrimary(device);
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
