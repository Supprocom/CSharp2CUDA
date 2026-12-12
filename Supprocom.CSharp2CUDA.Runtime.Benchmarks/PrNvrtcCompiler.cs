using System.Collections.Immutable;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime.Benchmarks;

// A private port of PatternResearcher's ResearchNvrtcCompiler.CompilePtx at e285deae. The calls are the same NVRTC calls;
// they go through this package's internal interop. The PTX keeps NVRTC's trailing NUL, as in PatternResearcher.
internal static unsafe class PrNvrtcCompiler
{
    internal const string CompilerContractId = "fixed-compiler-contract-id";

    internal static byte[] CompilePtx(
        string source,
        string name,
        int major,
        int minor,
        ImmutableArray<CudaHeader> headers)
    {
        var names = new string[headers.Length];
        var contents = new string[headers.Length];
        for (var index = 0; index < names.Length; index++)
        {
            names[index] = headers[index].Name;
            contents[index] = headers[index].Content;
        }
        using var nameStrings = new Utf8StringArray(names);
        using var contentStrings = new Utf8StringArray(contents);
        nint program;
        fixed (nint* contentPointers = contentStrings.Pointers)
        fixed (nint* namePointers = nameStrings.Pointers)
        {
            Require(
                NvrtcNative.CreateProgram(out program, source, name, names.Length, contentPointers, namePointers),
                "nvrtcCreateProgram");
        }
        try
        {
            string[] options =
            [
                $"--gpu-architecture=compute_{major}{minor}",
                "--std=c++17",
                "--fmad=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--relocatable-device-code=true",
            ];
            using var optionStrings = new Utf8StringArray(options);
            int result;
            fixed (nint* optionPointers = optionStrings.Pointers)
                result = NvrtcNative.CompileProgram(program, options.Length, optionPointers);
            if (result != 0)
                throw new InvalidOperationException($"NVRTC failed with result {result}: {GetProgramLog(program)}");
            Require(NvrtcNative.GetPtxSize(program, out var size), "nvrtcGetPTXSize");
            var ptx = GC.AllocateUninitializedArray<byte>(checked((int)size));
            fixed (byte* pointer = ptx)
                Require(NvrtcNative.GetPtx(program, pointer), "nvrtcGetPTX");
            return ptx;
        }
        finally
        {
            _ = NvrtcNative.DestroyProgram(ref program);
        }
    }

    private static string GetProgramLog(nint program)
    {
        Require(NvrtcNative.GetProgramLogSize(program, out var size), "nvrtcGetProgramLogSize");
        var bytes = new byte[checked((int)size)];
        fixed (byte* pointer = bytes)
            Require(NvrtcNative.GetProgramLog(program, pointer), "nvrtcGetProgramLog");
        return Encoding.UTF8.GetString(bytes).TrimEnd('\0');
    }

    private static void Require(int result, string operation)
    {
        if (result != 0)
            throw new InvalidOperationException($"{operation} failed with NVRTC result {result}.");
    }
}
