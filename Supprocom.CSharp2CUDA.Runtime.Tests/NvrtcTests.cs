using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

[Trait("Category", "Nvrtc")]
public sealed class NvrtcTests
{
    private const string VectorKernel =
        "extern \"C\" __global__ void k(int* p) { *p = 1; }";

    private static readonly byte[] ElfMagic = [0x7F, (byte)'E', (byte)'L', (byte)'F'];

    private static readonly string[] MathNoneOptions = ["--gpu-architecture=sm_86", "--std=c++17"];

    private static readonly string[] EveryOption =
    [
        "--gpu-architecture=compute_75",
        "--std=c++14",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "--relocatable-device-code=true",
        "--device-debug",
        "-lineinfo",
    ];

    private static readonly string[] DefaultOptions =
    [
        "--gpu-architecture=sm_86",
        "--std=c++17",
        "--fmad=false",
        "--prec-div=true",
        "--prec-sqrt=true",
    ];

    [Fact]
    public void LoadReportsVersionHashesAndBuiltins()
    {
        var libraries = CudaLibraries.Load();

        Assert.Equal(12, libraries.Nvrtc.Major);
        Assert.Equal(4, libraries.Nvrtc.Minor);
        Assert.Equal(64, libraries.Nvrtc.FileSha256.Length);
        Assert.All(libraries.Nvrtc.FileSha256, static character => Assert.True(char.IsAsciiHexDigitLower(character)));
        Assert.NotNull(libraries.Nvrtc.BuiltinsPath);
        Assert.EndsWith("libnvrtc-builtins.so.12.4", libraries.Nvrtc.BuiltinsPath, StringComparison.Ordinal);
        Assert.Equal(64, libraries.Nvrtc.BuiltinsSha256?.Length);
    }

    [Fact]
    public void LoadIsIdempotentAndRejectsConflictingOptions()
    {
        var first = CudaLibraries.Load();

        Assert.Same(first, CudaLibraries.Load());
        var exception = Assert.Throws<InvalidOperationException>(
            static () => CudaLibraries.Load(new CudaLibraryOptions { LoadDriver = false }));
        Assert.Contains("LoadDriver=False", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void SearchedNamesIsPopulated()
    {
        var libraries = CudaLibraries.Load();

        Assert.NotEmpty(libraries.SearchedNames);
        Assert.Contains("libnvrtc.so.12", libraries.SearchedNames, StringComparer.Ordinal);
    }

    [Fact]
    public void MissingOverrideThrowsNamingEveryCandidate()
    {
        var candidates = CudaLibraries.NvrtcCandidates("/nonexistent/csharp2cuda/libnvrtc.so.99");
        var missing = candidates.RemoveRange(1, candidates.Length - 1);

        var exception = Assert.Throws<CudaLibraryNotFoundException>(
            () => CudaLibraries.LoadFirst("NVRTC", missing));

        Assert.Equal("/nonexistent/csharp2cuda/libnvrtc.so.99", candidates[0]);
        Assert.Equal(missing, exception.SearchedNames);
        Assert.Contains("/nonexistent/csharp2cuda/libnvrtc.so.99", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void VirtualTargetProducesPtx()
    {
        var image = NewCompiler().Compile(Request(CudaTarget.Virtual(8, 6)));

        Assert.Equal(CudaImageKind.Ptx, image.Kind);
        Assert.Contains(".target sm_86", Encoding.ASCII.GetString(image.Bytes.AsSpan()), StringComparison.Ordinal);
    }

    [Fact]
    public void RealTargetProducesCubin()
    {
        var image = NewCompiler().Compile(Request(CudaTarget.Real(8, 6)));

        Assert.Equal(CudaImageKind.Cubin, image.Kind);
        Assert.NotEmpty(image.Bytes);
        Assert.Equal(ElfMagic, image.Bytes.AsSpan()[..4].ToArray());
        Assert.Equal(DefaultOptions, image.Options, StringComparer.Ordinal);
    }

    [Fact]
    public void DefaultOptionListIsExact()
    {
        Assert.Equal(DefaultOptions, CudaCompiler.BuildOptionList(Request(CudaTarget.Real(8, 6))));
    }

    [Fact]
    public void VirtualTargetUsesComputeArchitecture()
    {
        var list = CudaCompiler.BuildOptionList(Request(CudaTarget.Virtual(8, 6)));

        Assert.Equal("--gpu-architecture=compute_86", list[0]);
    }

    [Fact]
    public void MathNoneOmitsExactMathOptions()
    {
        var list = CudaCompiler.BuildOptionList(
            Request(CudaTarget.Real(8, 6), new CudaCompileOptions { Math = CudaMathMode.None }));

        Assert.Equal(MathNoneOptions, list);
    }

    [Fact]
    public void LanguageStandardIsUsed()
    {
        var list = CudaCompiler.BuildOptionList(
            Request(CudaTarget.Real(8, 6), new CudaCompileOptions { LanguageStandard = "c++20" }));

        Assert.Equal("--std=c++20", list[1]);
    }

    [Fact]
    public void RelocatableAddsRdcAfterMath()
    {
        var list = CudaCompiler.BuildOptionList(
            Request(CudaTarget.Real(8, 6), new CudaCompileOptions { Relocatable = true }));

        Assert.Equal(Defaults("--relocatable-device-code=true"), list);
    }

    [Fact]
    public void DeviceDebugAddsDebugOption()
    {
        var list = CudaCompiler.BuildOptionList(
            Request(CudaTarget.Real(8, 6), new CudaCompileOptions { DeviceDebug = true }));

        Assert.Equal(Defaults("--device-debug"), list);
    }

    [Fact]
    public void ExtraOptionsAreAppendedLast()
    {
        var list = CudaCompiler.BuildOptionList(
            Request(CudaTarget.Real(8, 6), new CudaCompileOptions { ExtraOptions = ["-lineinfo", "-DX=1"] }));

        Assert.Equal(Defaults("-lineinfo", "-DX=1"), list);
    }

    [Fact]
    public void EveryOptionTogetherKeepsTheFixedOrder()
    {
        var options = new CudaCompileOptions
        {
            LanguageStandard = "c++14",
            Relocatable = true,
            DeviceDebug = true,
            ExtraOptions = ["-lineinfo"],
        };

        var list = CudaCompiler.BuildOptionList(Request(CudaTarget.Virtual(7, 5), options));

        Assert.Equal(EveryOption, list);
    }

    [Fact]
    public void SyntaxErrorThrowsWithLog()
    {
        var request = Request(CudaTarget.Real(8, 6), source: "extern \"C\" __global__ void k( { ");

        var exception = Assert.Throws<CudaCompileException>(() => NewCompiler().Compile(request));

        Assert.NotEmpty(exception.Log);
        Assert.Equal(DefaultOptions, exception.Options, StringComparer.Ordinal);
        Assert.NotEqual(0, exception.ResultCode);
    }

    [Fact]
    public void UnsupportedRealArchitectureNamesTheSupportedList()
    {
        var compiler = NewCompiler();

        var exception = Assert.Throws<ArgumentException>(
            () => compiler.Compile(Request(CudaTarget.Real(9, 9))));

        Assert.Contains("Supported architectures", exception.Message, StringComparison.Ordinal);
        Assert.Contains("86", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void UnsupportedVirtualArchitectureThrows()
    {
        var compiler = NewCompiler();

        Assert.Throws<ArgumentException>(() => compiler.Compile(Request(CudaTarget.Virtual(9, 9))));
    }

    [Fact]
    public void HighestVirtualIsTheLastSupportedArchitecture()
    {
        var compiler = NewCompiler();
        var highest = CudaTarget.HighestVirtual(compiler);

        Assert.Equal(CudaTargetKind.Virtual, highest.Kind);
        Assert.Contains((highest.Major * 10) + highest.Minor, compiler.SupportedArchitectures);
        Assert.Contains(86, compiler.SupportedArchitectures);
    }

    [Fact]
    public void InMemoryHeaderIsUsable()
    {
        var request = new CudaCompileRequest
        {
            Source = "#include \"h.cuh\"\nextern \"C\" __global__ void k(int* p) { *p = VALUE; }",
            ProgramName = "header.cu",
            Headers = [new CudaHeader("h.cuh", "#define VALUE 7")],
            Target = CudaTarget.Virtual(8, 6),
        };

        var image = NewCompiler().Compile(request);

        Assert.Contains("7", Encoding.ASCII.GetString(image.Bytes.AsSpan()), StringComparison.Ordinal);
    }

    [Fact]
    public void StageEventIsRaisedForCompile()
    {
        var events = new List<CudaStageEvent>();
        var compiler = new CudaCompiler(CudaLibraries.Load(), new CudaRuntimeEvents(events.Add));

        _ = compiler.Compile(Request(CudaTarget.Virtual(8, 6)));

        Assert.True(events.Count == 1);
        var stageEvent = events[0];
        Assert.Equal(CudaStage.Compile, stageEvent.Stage);
        Assert.Equal("test.cu", stageEvent.Name);
        Assert.False(stageEvent.CacheHit);
    }

    private static string[] Defaults(params string[] extra) => [.. DefaultOptions, .. extra];

    private static CudaCompiler NewCompiler() => new(CudaLibraries.Load());

    private static CudaCompileRequest Request(
        CudaTarget target,
        CudaCompileOptions? options = null,
        string source = VectorKernel) =>
        new()
        {
            Source = source,
            ProgramName = "test.cu",
            Target = target,
            Options = options ?? new CudaCompileOptions(),
        };
}
