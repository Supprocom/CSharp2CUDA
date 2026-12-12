using System.Security.Cryptography;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The device side: one retained primary context, the NVRTC compiler, and the upload, launch and download steps.</summary>
internal sealed unsafe class ParityGpu : IDisposable
{
    private const uint BlockSize = 256;

    private readonly CudaCompiler compiler = new(CudaLibraries.Load());
    private readonly CudaDevice device = CudaDevice.Get(0);

    public ParityGpu()
    {
        Context = CudaContext.RetainPrimary(device);
    }

    public CudaContext Context { get; }

    public string DeviceName
    {
        get
        {
            var (major, minor) = device.ComputeCapability;
            return $"{device.Name} (sm_{major}{minor})";
        }
    }

    public CudaModule Compile(string cudaSource, ParityOptions options)
    {
        var (major, minor) = device.ComputeCapability;
        var image = compiler.Compile(new CudaCompileRequest
        {
            Source = cudaSource,
            ProgramName = "parity.cu",
            Target = CudaTarget.Real(major, minor),
            Options = new CudaCompileOptions
            {
                Math = options.MathMode,
                ExtraOptions = options.ExtraCompilerOptions,
            },
        });
        return CudaModule.Load(Context, image.Bytes.AsSpan());
    }

    /// <summary>Uploads the columns, launches the kernel over the count, and downloads the result bits.</summary>
    public (ulong[] Results, string InputSha256) Run(
        CudaModule module,
        string kernelName,
        ParityCase parityCase,
        ulong[][] columns,
        int count)
    {
        var results = new ulong[count];
        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        var buffers = new List<CudaDeviceBuffer>();
        try
        {
            var pointers = new ulong[parityCase.Parameters.Length + 1];
            for (var parameter = 0; parameter < parityCase.Parameters.Length; parameter++)
            {
                var type = parityCase.Parameters[parameter];
                var bytes = ParityTypes.Pack(type, columns[parameter]);
                hash.AppendData(System.Text.Encoding.ASCII.GetBytes(ParityTypes.Keyword(type) + ":"));
                hash.AppendData(bytes);
                var buffer = CudaDeviceBuffer.Allocate(Context, (ulong)bytes.Length);
                buffers.Add(buffer);
                buffer.CopyFrom(bytes);
                pointers[parameter] = buffer.DevicePointer;
            }
            var output = CudaDeviceBuffer.Allocate(Context, (ulong)(count * ParityTypes.Size(parityCase.Return)));
            buffers.Add(output);
            pointers[^1] = output.DevicePointer;

            Launch(module, module.GetFunction(kernelName), pointers, count);
            module.Synchronize();

            var raw = new byte[count * ParityTypes.Size(parityCase.Return)];
            output.CopyTo(raw);
            ParityTypes.Unpack(parityCase.Return, raw).CopyTo(results, 0);
        }
        finally
        {
            DisposeAll(buffers);
        }
        return (results, Convert.ToHexStringLower(hash.GetHashAndReset()));
    }

    public void Dispose()
    {
        try
        {
            Context.Dispose();
        }
        catch (CudaDriverException)
        {
            // A device trap leaves a sticky error that surfaces when the context is released; the result is already recorded.
        }
    }

    internal static void Launch(CudaModule module, CudaFunction function, ulong[] pointers, int count)
    {
        var countBox = new int[] { count };
        var arguments = new nint[pointers.Length + 1];
        fixed (ulong* pointerValues = pointers)
        fixed (int* countValue = countBox)
        {
            for (var index = 0; index < pointers.Length; index++)
                arguments[index] = (nint)(pointerValues + index);
            arguments[^1] = (nint)countValue;
            var blocks = (uint)((count + (int)BlockSize - 1) / (int)BlockSize);
            module.Launch(function, (blocks, 1, 1), (BlockSize, 1, 1), 0, arguments);
        }
    }

    private static void DisposeAll(List<CudaDeviceBuffer> buffers)
    {
        foreach (var buffer in buffers.ToArray())
        {
            try
            {
                buffer.Dispose();
            }
            catch (CudaDriverException)
            {
                // After a device trap every driver call reports the sticky error; the buffers die with the process.
            }
        }
    }
}
