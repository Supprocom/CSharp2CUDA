using System.Collections.Immutable;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed unsafe class CudaCompiler
{
    private readonly CudaRuntimeEvents? events;

    public CudaCompiler(CudaLibraries libraries, CudaRuntimeEvents? events = null)
    {
        Libraries = libraries;
        this.events = events;
        SupportedArchitectures = QuerySupportedArchitectures();
    }

    public CudaLibraries Libraries { get; }
    public ImmutableArray<int> SupportedArchitectures { get; }

    public static IReadOnlyList<string> BuildOptionList(CudaCompileRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        return BuildOptions(request);
    }

    public CudaCompiledImage Compile(CudaCompileRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        RequireSupported(request.Target);
        var options = BuildOptions(request);
        var timer = Stopwatch.StartNew();
        var program = CreateProgram(request, options);
        try
        {
            RunCompiler(program, options, request.ProgramName);
            var log = ReadLog(program);
            var isReal = request.Target.Kind == CudaTargetKind.Real;
            var bytes = isReal ? ReadCubin(program, options) : ReadPtx(program, options);
            events?.Publish(new CudaStageEvent(CudaStage.Compile, request.ProgramName, timer.Elapsed));
            return new CudaCompiledImage(
                isReal ? CudaImageKind.Cubin : CudaImageKind.Ptx,
                bytes,
                log,
                options,
                request.Target);
        }
        finally
        {
            _ = NvrtcNative.DestroyProgram(ref program);
        }
    }

    private static ImmutableArray<string> BuildOptions(CudaCompileRequest request)
    {
        var target = request.Target;
        var options = request.Options;
        var list = ImmutableArray.CreateBuilder<string>();
        var prefix = target.Kind == CudaTargetKind.Real ? "sm" : "compute";
        list.Add($"--gpu-architecture={prefix}_{target.Major}{target.Minor}");
        list.Add($"--std={options.LanguageStandard}");
        if (options.Math == CudaMathMode.ExactMath)
        {
            list.Add("--fmad=false");
            list.Add("--prec-div=true");
            list.Add("--prec-sqrt=true");
        }
        if (options.Relocatable)
            list.Add("--relocatable-device-code=true");
        if (options.DeviceDebug)
            list.Add("--device-debug");
        list.AddRange(options.ExtraOptions);
        return list.ToImmutable();
    }

    private void RequireSupported(CudaTarget target)
    {
        if (!SupportedArchitectures.Contains(target.Architecture))
        {
            throw new ArgumentException(
                $"The {target.Kind} architecture {target.Major}.{target.Minor} is not supported by NVRTC "
                + $"{Libraries.Nvrtc.Major}.{Libraries.Nvrtc.Minor}. Supported architectures: "
                + $"{string.Join(", ", SupportedArchitectures)}.",
                nameof(target));
        }
    }

    private static ImmutableArray<int> QuerySupportedArchitectures()
    {
        Require(NvrtcNative.GetNumSupportedArchs(out var count), "nvrtcGetNumSupportedArchs", 0, []);
        var architectures = new int[count];
        fixed (int* pointer = architectures)
            Require(NvrtcNative.GetSupportedArchs(pointer), "nvrtcGetSupportedArchs", 0, []);
        return [.. architectures];
    }

    private static nint CreateProgram(CudaCompileRequest request, ImmutableArray<string> options)
    {
        var names = new string[request.Headers.Length];
        var contents = new string[request.Headers.Length];
        for (var index = 0; index < names.Length; index++)
        {
            names[index] = request.Headers[index].Name;
            contents[index] = request.Headers[index].Content;
        }
        using var nameStrings = new Utf8StringArray(names);
        using var contentStrings = new Utf8StringArray(contents);
        nint program;
        fixed (nint* contentPointers = contentStrings.Pointers)
        fixed (nint* namePointers = nameStrings.Pointers)
        {
            Require(
                NvrtcNative.CreateProgram(
                    out program,
                    request.Source,
                    request.ProgramName,
                    names.Length,
                    contentPointers,
                    namePointers),
                "nvrtcCreateProgram",
                0,
                options);
        }
        return program;
    }

    private static void RunCompiler(nint program, ImmutableArray<string> options, string programName)
    {
        using var optionStrings = new Utf8StringArray(options);
        fixed (nint* pointers = optionStrings.Pointers)
        {
            Require(
                NvrtcNative.CompileProgram(program, options.Length, pointers),
                $"nvrtcCompileProgram({programName})",
                program,
                options);
        }
    }

    private static ImmutableArray<byte> ReadPtx(nint program, ImmutableArray<string> options)
    {
        Require(NvrtcNative.GetPtxSize(program, out var size), "nvrtcGetPTXSize", program, options);
        var buffer = new byte[checked((int)size)];
        fixed (byte* pointer = buffer)
            Require(NvrtcNative.GetPtx(program, pointer), "nvrtcGetPTX", program, options);
        var length = buffer.Length > 0 && buffer[^1] == 0 ? buffer.Length - 1 : buffer.Length;
        return [.. buffer.AsSpan(0, length)];
    }

    private static ImmutableArray<byte> ReadCubin(nint program, ImmutableArray<string> options)
    {
        Require(NvrtcNative.GetCubinSize(program, out var size), "nvrtcGetCUBINSize", program, options);
        var buffer = new byte[checked((int)size)];
        fixed (byte* pointer = buffer)
            Require(NvrtcNative.GetCubin(program, pointer), "nvrtcGetCUBIN", program, options);
        return [.. buffer];
    }

    private static string ReadLog(nint program)
    {
        if (program == 0 || NvrtcNative.GetProgramLogSize(program, out var size) != 0 || size == 0)
            return string.Empty;
        var buffer = new byte[checked((int)size)];
        fixed (byte* pointer = buffer)
        {
            if (NvrtcNative.GetProgramLog(program, pointer) != 0)
                return string.Empty;
        }
        return Encoding.UTF8.GetString(buffer).TrimEnd('\0');
    }

    private static void Require(int result, string operation, nint program, ImmutableArray<string> options)
    {
        if (result == 0)
            return;
        var name = Marshal.PtrToStringUTF8(NvrtcNative.GetErrorString(result)) ?? "unknown";
        throw new CudaCompileException(operation, ReadLog(program), options, result, name);
    }
}
