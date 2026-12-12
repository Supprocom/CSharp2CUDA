using System.Collections.Immutable;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class LinkCacheKeyTests
{
    private sealed record Spec(
        ImmutableArray<CudaCompiledImage> Images,
        CudaLinkOptions Options,
        CudaLinkIdentity Identity)
    {
        public CudaCacheKey Key() => CudaLinkCache.ComputeKey(Images, Options, Identity);
    }

    private static CudaCompiledImage Image(CudaImageKind kind, byte seed) =>
        new(kind, [seed, 2, 3], string.Empty, [], CudaTarget.Virtual(8, 6));

    private static Spec Baseline() =>
        new(
            [Image(CudaImageKind.Ptx, 1), Image(CudaImageKind.Ptx, 2)],
            new CudaLinkOptions { MaxRegisters = 32, OptimizationLevel = 4 },
            new CudaLinkIdentity(8, 6, 12040, "driver-sha"));

    [Fact]
    public void UnchangedInputsGiveAnEqualKey()
    {
        Assert.Equal(Baseline().Key(), Baseline().Key());
    }

    [Fact]
    public void ErrorLogBytesDoesNotChangeTheOutputSoItIsNotInTheKey()
    {
        var spec = Baseline();

        var other = spec with { Options = new CudaLinkOptions { MaxRegisters = 32, ErrorLogBytes = 99 } };

        Assert.Equal(spec.Key(), other.Key());
    }

    [Theory]
    [InlineData("image-bytes")]
    [InlineData("image-kind")]
    [InlineData("image-order")]
    [InlineData("image-added")]
    [InlineData("image-removed")]
    [InlineData("max-registers")]
    [InlineData("optimization-level")]
    [InlineData("capability-major")]
    [InlineData("capability-minor")]
    [InlineData("driver-version")]
    [InlineData("driver-sha")]
    public void ChangingOneInputChangesTheKey(string input)
    {
        var baseline = Baseline();

        Assert.NotEqual(baseline.Key(), Change(baseline, input).Key());
    }

    private static Spec Change(Spec spec, string input) =>
        input switch
        {
            "image-bytes" => spec with { Images = [Image(CudaImageKind.Ptx, 9), spec.Images[1]] },
            "image-kind" => spec with { Images = [Image(CudaImageKind.Cubin, 1), spec.Images[1]] },
            "image-order" => spec with { Images = [spec.Images[1], spec.Images[0]] },
            "image-added" => spec with { Images = spec.Images.Add(Image(CudaImageKind.Ptx, 3)) },
            "image-removed" => spec with { Images = [spec.Images[0]] },
            "max-registers" => spec with { Options = new CudaLinkOptions { MaxRegisters = 64, OptimizationLevel = 4 } },
            "optimization-level" => spec with { Options = new CudaLinkOptions { MaxRegisters = 32, OptimizationLevel = 3 } },
            "capability-major" => spec with { Identity = spec.Identity with { CapabilityMajor = 9 } },
            "capability-minor" => spec with { Identity = spec.Identity with { CapabilityMinor = 0 } },
            "driver-version" => spec with { Identity = spec.Identity with { DriverVersion = 12050 } },
            "driver-sha" => spec with { Identity = spec.Identity with { DriverFileSha256 = "other" } },
            _ => throw new ArgumentOutOfRangeException(nameof(input)),
        };
}
