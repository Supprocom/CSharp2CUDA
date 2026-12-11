using System.Globalization;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// A private port of PatternResearcher's ResearchCudaModuleImageCache at e285deae: the cubin key and the cuLink step.
internal static unsafe class PrModuleLinker
{
    private const string SchemaId = "pattern-researcher-cuda-module-image-v1";
    private const int JitInputPtx = 1;
    private const int JitMaxRegistersOption = 0;
    private const int JitOptimizationLevelOption = 7;
    private const int JitErrorLogBufferOption = 5;
    private const int JitErrorLogBufferSizeOption = 6;
    private const int ErrorLogBytes = 16384;

    internal const int DefaultMaximumRegistersPerThread = 160;

    internal static byte[] GetOrLink(
        IReadOnlyList<byte[]> ptxModules,
        int major,
        int minor,
        string cacheDirectory,
        out bool hit)
    {
        const int optimizationLevel = 4;
        const int maximumRegistersPerThread = DefaultMaximumRegistersPerThread;
        Require(DriverNative.DriverGetVersion(out var driverVersion), "cuDriverGetVersion(module)");
        var authority = new StringBuilder(SchemaId)
            .Append('\n')
            .Append(driverVersion.ToString(CultureInfo.InvariantCulture))
            .Append('\n')
            .Append(optimizationLevel.ToString(CultureInfo.InvariantCulture))
            .Append('\n')
            .Append(maximumRegistersPerThread.ToString(CultureInfo.InvariantCulture))
            .Append('\n')
            .Append(ptxModules.Count.ToString(CultureInfo.InvariantCulture))
            .Append('\n');
        foreach (var ptx in ptxModules)
            _ = authority.Append(Convert.ToHexString(SHA256.HashData(ptx))).Append('\n');
        return PrPtxCache.GetOrCompileArtifact(
            "cubin",
            authority.ToString(),
            major,
            minor,
            () => Link(ptxModules, optimizationLevel, maximumRegistersPerThread),
            cacheDirectory,
            out hit);
    }

    private static byte[] Link(IReadOnlyList<byte[]> ptxModules, int optimizationLevel, int maximumRegistersPerThread)
    {
        nint state = 0;
        var errorLog = (byte*)Marshal.AllocHGlobal(ErrorLogBytes);
        errorLog[0] = 0;
        int[] options =
        [
            JitMaxRegistersOption,
            JitOptimizationLevelOption,
            JitErrorLogBufferOption,
            JitErrorLogBufferSizeOption,
        ];
        var optionValues = (nint*)Marshal.AllocHGlobal(options.Length * sizeof(nint));
        optionValues[0] = maximumRegistersPerThread;
        optionValues[1] = optimizationLevel;
        optionValues[2] = (nint)errorLog;
        optionValues[3] = ErrorLogBytes;
        try
        {
            fixed (int* optionKeys = options)
                RequireLinked(DriverNative.LinkCreate((uint)options.Length, optionKeys, optionValues, out state), "cuLinkCreate(module)", errorLog);
            for (var index = 0; index < ptxModules.Count; ++index)
            {
                var ptx = ptxModules[index];
                fixed (byte* data = ptx)
                {
                    RequireLinked(
                        DriverNative.LinkAddData(
                            state,
                            JitInputPtx,
                            data,
                            (nuint)ptx.Length,
                            $"pattern-research-owned-{index}.ptx",
                            0,
                            null,
                            null),
                        "cuLinkAddData(module)",
                        errorLog);
                }
            }
            RequireLinked(DriverNative.LinkComplete(state, out var image, out var imageSize), "cuLinkComplete(module)", errorLog);
            var length = checked((int)imageSize);
            var result = GC.AllocateUninitializedArray<byte>(length);
            Marshal.Copy(image, result, 0, length);
            return result;
        }
        finally
        {
            if (state != 0)
                _ = DriverNative.LinkDestroy(state);
            Marshal.FreeHGlobal((nint)optionValues);
            Marshal.FreeHGlobal((nint)errorLog);
        }
    }

    private static void Require(int result, string operation)
    {
        if (result != 0)
            throw new InvalidOperationException($"{operation} failed with CUDA result {result}.");
    }

    private static void RequireLinked(int result, string operation, byte* errorLog)
    {
        if (result == 0)
            return;
        errorLog[ErrorLogBytes - 1] = 0;
        var text = Marshal.PtrToStringUTF8((nint)errorLog)?.Trim();
        throw new InvalidOperationException(string.IsNullOrEmpty(text)
            ? $"{operation} failed with CUDA result {result}."
            : $"{operation} failed with CUDA result {result}. Linker: {text}");
    }
}
