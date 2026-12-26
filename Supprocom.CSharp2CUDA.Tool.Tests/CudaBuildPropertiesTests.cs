using Supprocom.CSharp2CUDA.Compiler;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CudaBuildPropertiesTests
{
    private static readonly string[] KeptCompilerVisibleProperties =
    [
        "TranspileToCUDA",
        "TranspileToCUDAOutputPath",
        "SupprocomCSharp2CUDASourceRoot",
        CudaBuildProperties.RequireExactMathOptionsName,
        CudaBuildProperties.CacheDirectoryName,
        "DesignTimeBuild"
    ];

    private static readonly string[] RemovedCompilerVisibleProperties =
    [
        "SupprocomCSharp2CUDANewLine",
        "SupprocomCSharp2CUDAEmitLineDirectives",
        "SupprocomCSharp2CUDAMaxInlineArrayLength",
        "SupprocomCSharp2CUDARequireExternalDefinitions",
        "SupprocomCSharp2CUDARuntimeParameters",
        "SupprocomCSharp2CUDASpecializations",
        "SupprocomCSharp2CUDAEntryPointNames"
    ];

    private static TestAnalyzerConfigOptions Properties(params (string Name, string Value)[] values) =>
        new(values.ToDictionary(static item => "build_property." + item.Name, static item => item.Value, StringComparer.Ordinal));

    private static CudaTranspilationOptions Create(params (string Name, string Value)[] values)
    {
        Assert.True(
            CudaBuildProperties.TryCreateOptions(Properties(values), null, false, out var options, out var error),
            error);
        Assert.Null(error);
        return options!;
    }

    private static string Fail(string name, string value)
    {
        Assert.False(
            CudaBuildProperties.TryCreateOptions(Properties((name, value)), null, false, out var options, out var error));
        Assert.Null(options);
        Assert.NotNull(error);
        Assert.Contains("'" + name + "'", error, StringComparison.Ordinal);
        return error;
    }

    [Fact]
    public void NoPropertiesGiveTheDefaults()
    {
        var options = Create();
        var defaults = new CudaTranspilationOptions();

        Assert.Equal(defaults.RequireExactMathOptions, options.RequireExactMathOptions);
        Assert.True(options.RequireExactMathOptions);
        Assert.Null(options.SourceRoot);
        Assert.Null(options.Cache);
    }

    [Fact]
    public void EmptyAndWhitespacePropertiesGiveTheDefaults()
    {
        var options = Create(
            (CudaBuildProperties.RequireExactMathOptionsName, " "),
            (CudaBuildProperties.CacheDirectoryName, "   "));

        Assert.True(options.RequireExactMathOptions);
        Assert.Null(options.Cache);
    }

    [Theory]
    [InlineData("true", true)]
    [InlineData("True", true)]
    [InlineData("false", false)]
    [InlineData(" FALSE ", false)]
    public void RequireExactMathOptionsAcceptsTrueAndFalse(string value, bool expected) =>
        Assert.Equal(expected, Create((CudaBuildProperties.RequireExactMathOptionsName, value)).RequireExactMathOptions);

    [Theory]
    [InlineData("off")]
    [InlineData("0")]
    [InlineData("yes")]
    [InlineData("1")]
    [InlineData("maybe")]
    public void RequireExactMathOptionsRejectsOtherValues(string value) =>
        Assert.Contains("'" + value + "'", Fail(CudaBuildProperties.RequireExactMathOptionsName, value), StringComparison.Ordinal);

    [Fact]
    public void CacheDirectoryResolvesAbsoluteAndRelativePaths()
    {
        var sourceRoot = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "c2c-props-root"));
        var absolutePath = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "c2c-props-abs"));

        Assert.True(CudaBuildProperties.TryCreateOptions(
            Properties((CudaBuildProperties.CacheDirectoryName, ".cuda-cache")),
            sourceRoot,
            false,
            out var relativeOptions,
            out var relativeError));
        Assert.Null(relativeError);
        Assert.Equal(
            Path.GetFullPath(Path.Combine(sourceRoot, ".cuda-cache")),
            CudaBuildProperties.GetDiskCacheDirectory(relativeOptions!.Cache),
            StringComparer.Ordinal);

        Assert.True(CudaBuildProperties.TryCreateOptions(
            Properties((CudaBuildProperties.CacheDirectoryName, absolutePath)),
            sourceRoot,
            false,
            out var absoluteOptions,
            out var absoluteError));
        Assert.Null(absoluteError);
        Assert.Equal(
            absolutePath,
            CudaBuildProperties.GetDiskCacheDirectory(absoluteOptions!.Cache),
            StringComparer.Ordinal);
    }

    [Fact]
    public void OnlyKeptPropertiesAreCompilerVisibleInTheTargets()
    {
        var directory = AppContext.BaseDirectory;
        string? targets = null;
        for (var current = new DirectoryInfo(directory); current is not null; current = current.Parent)
        {
            var candidate = Path.Combine(current.FullName, "Supprocom.CSharp2CUDA", "build", "Supprocom.CSharp2CUDA.targets");
            if (File.Exists(candidate))
            {
                targets = candidate;
                break;
            }
        }

        Assert.NotNull(targets);
        var text = File.ReadAllText(targets);
        foreach (var name in KeptCompilerVisibleProperties)
            Assert.Contains("<CompilerVisibleProperty Include=\"" + name + "\" />", text, StringComparison.Ordinal);
        foreach (var name in RemovedCompilerVisibleProperties)
            Assert.DoesNotContain(name, text, StringComparison.Ordinal);
    }

    [Fact]
    public void SourceRootAndAttributedFlagArePassedThrough()
    {
        Assert.True(CudaBuildProperties.TryCreateOptions(Properties(), "/root", true, out var options, out _));

        Assert.Equal("/root", options!.SourceRoot);
    }
}
