using System.Collections.Immutable;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class CompileCacheKeyTests
{
    private sealed record Spec(
        string Source,
        string ProgramName,
        ImmutableArray<CudaHeader> Headers,
        CudaCompileOptions Options,
        CudaTarget Target,
        CudaCompilerIdentity Identity)
    {
        public CudaCacheKey Key() =>
            CudaCompileCache.ComputeKey(
                new CudaCompileRequest
                {
                    Source = Source,
                    ProgramName = ProgramName,
                    Headers = Headers,
                    Options = Options,
                    Target = Target,
                },
                Identity);
    }

    private static Spec Baseline() =>
        new(
            "kernel",
            "k.cu",
            [new CudaHeader("a.h", "A"), new CudaHeader("b.h", "B")],
            new CudaCompileOptions { ExtraOptions = ["-x", "-y"] },
            CudaTarget.Real(8, 6),
            new CudaCompilerIdentity(12, 4, "file-sha", "builtins-sha"));

    [Fact]
    public void UnchangedInputsGiveAnEqualKey()
    {
        Assert.Equal(Baseline().Key(), Baseline().Key());
        Assert.Equal(64, Baseline().Key().ToString().Length);
        Assert.Equal(32, Baseline().Key().Bytes.Length);
    }

    [Theory]
    [InlineData("source")]
    [InlineData("program-name")]
    [InlineData("header-name")]
    [InlineData("header-content")]
    [InlineData("header-order")]
    [InlineData("header-added")]
    [InlineData("math")]
    [InlineData("standard")]
    [InlineData("relocatable")]
    [InlineData("device-debug")]
    [InlineData("extra-option")]
    [InlineData("extra-option-order")]
    [InlineData("target-kind")]
    [InlineData("target-architecture")]
    [InlineData("target-minor")]
    [InlineData("nvrtc-major")]
    [InlineData("nvrtc-minor")]
    [InlineData("nvrtc-file-sha")]
    [InlineData("builtins-sha")]
    [InlineData("builtins-absent")]
    public void ChangingOneInputChangesTheKey(string input)
    {
        var baseline = Baseline();

        Assert.NotEqual(baseline.Key(), Change(baseline, input).Key());
    }

    private static Spec Change(Spec spec, string input) =>
        input switch
        {
            "source" => spec with { Source = "kernel2" },
            "program-name" => spec with { ProgramName = "other.cu" },
            "header-name" => spec with { Headers = [new CudaHeader("c.h", "A"), spec.Headers[1]] },
            "header-content" => spec with { Headers = [new CudaHeader("a.h", "A2"), spec.Headers[1]] },
            "header-order" => spec with { Headers = [spec.Headers[1], spec.Headers[0]] },
            "header-added" => spec with { Headers = spec.Headers.Add(new CudaHeader("c.h", "C")) },
            "math" => spec with { Options = Options(spec, math: CudaMathMode.None) },
            "standard" => spec with { Options = Options(spec, standard: "c++20") },
            "relocatable" => spec with { Options = Options(spec, relocatable: true) },
            "device-debug" => spec with { Options = Options(spec, debug: true) },
            "extra-option" => spec with { Options = Options(spec, extras: ["-x", "-z"]) },
            "extra-option-order" => spec with { Options = Options(spec, extras: ["-y", "-x"]) },
            "target-kind" => spec with { Target = CudaTarget.Virtual(8, 6) },
            "target-architecture" => spec with { Target = CudaTarget.Real(7, 5) },
            "target-minor" => spec with { Target = CudaTarget.Real(8, 0) },
            "nvrtc-major" => spec with { Identity = spec.Identity with { NvrtcMajor = 13 } },
            "nvrtc-minor" => spec with { Identity = spec.Identity with { NvrtcMinor = 5 } },
            "nvrtc-file-sha" => spec with { Identity = spec.Identity with { NvrtcFileSha256 = "other" } },
            "builtins-sha" => spec with { Identity = spec.Identity with { BuiltinsSha256 = "other" } },
            "builtins-absent" => spec with { Identity = spec.Identity with { BuiltinsSha256 = null } },
            _ => throw new ArgumentOutOfRangeException(nameof(input)),
        };

    private static CudaCompileOptions Options(
        Spec spec,
        CudaMathMode? math = null,
        string? standard = null,
        bool? relocatable = null,
        bool? debug = null,
        ImmutableArray<string>? extras = null) =>
        new()
        {
            Math = math ?? spec.Options.Math,
            LanguageStandard = standard ?? spec.Options.LanguageStandard,
            Relocatable = relocatable ?? spec.Options.Relocatable,
            DeviceDebug = debug ?? spec.Options.DeviceDebug,
            ExtraOptions = extras ?? spec.Options.ExtraOptions,
        };
}
