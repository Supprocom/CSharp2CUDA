using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaTranspileSourcesTests
{
    private const string TrivialSource = """
        using Supprocom.CSharp2CUDA;

        public static class Trivial
        {
            [CudaDevice]
            public static int Identity(int value)
            {
                return value;
            }
        }
        """;

    [Theory]
    [InlineData("Geometry")]
    [InlineData("Graph")]
    [InlineData("Matrix")]
    [InlineData("Probability")]
    [InlineData("Scalar")]
    [InlineData("SequencePath")]
    [InlineData("Statistics")]
    [InlineData("Transport")]
    [InlineData("Vector")]
    public void TranspileSourcesMatchesTranspileFilesForTheGoldenCatalogs(string catalog)
    {
        var path = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory,
            "Golden",
            $"{catalog}Module.cs"));

        var fromFiles = CudaTranspiler.TranspileFile(path);
        var fromSources = CudaTranspiler.TranspileSources(
            [new CudaSourceText(path, File.ReadAllText(path))]);

        AssertSameOutput(fromFiles, fromSources);
    }

    [Fact]
    public void TranspileSourcesMatchesTranspileFilesForASingleFileInput()
    {
        var path = GetInputPath("ManualKernel.cs");

        var fromFiles = CudaTranspiler.TranspileFile(path);
        var fromSources = CudaTranspiler.TranspileSources(
            [new CudaSourceText(path, File.ReadAllText(path))]);

        AssertSameOutput(fromFiles, fromSources);
    }

    [Fact]
    public void TranspileSourcesMatchesTranspileFilesForAMultiFileInput()
    {
        var paths = new[]
        {
            GetInputPath("ManualHelper.cs"),
            GetInputPath("ManualMultiFileKernel.cs")
        };

        var fromFiles = CudaTranspiler.TranspileFiles(paths);
        var fromSources = CudaTranspiler.TranspileSources(
            paths.Select(static path => new CudaSourceText(path, File.ReadAllText(path))));

        AssertSameOutput(fromFiles, fromSources);
    }

    [Fact]
    public void TranspileSourcesAcceptsAnUppercaseCSharpExtension()
    {
        var result = CudaTranspiler.TranspileSources(
            [new CudaSourceText("/memory/Trivial.CS", TrivialSource)]);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__device__ int Identity(int value)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSourcesRejectsNullSources()
    {
        // "!" on purpose: the argument check is under test.
        Assert.Throws<ArgumentNullException>(() => CudaTranspiler.TranspileSources(null!));
    }

    [Fact]
    public void TranspileSourcesRejectsANullSource()
    {
        // "!" on purpose: the argument check is under test.
        Assert.Throws<ArgumentNullException>(() => CudaTranspiler.TranspileSources([null!]));
    }

    [Fact]
    public void TranspileSourcesRejectsANullPath()
    {
        // "!" on purpose: the argument check is under test.
        Assert.Throws<ArgumentNullException>(() =>
            CudaTranspiler.TranspileSources([new CudaSourceText(null!, TrivialSource)]));
    }

    [Fact]
    public void TranspileSourcesRejectsNullText()
    {
        // "!" on purpose: the argument check is under test.
        Assert.Throws<ArgumentNullException>(() =>
            CudaTranspiler.TranspileSources([new CudaSourceText("/memory/Trivial.cs", null!)]));
    }

    [Theory]
    [InlineData("")]
    [InlineData("   ")]
    public void TranspileSourcesRejectsAnEmptyOrWhitespacePath(string path)
    {
        Assert.Throws<ArgumentException>(() =>
            CudaTranspiler.TranspileSources([new CudaSourceText(path, TrivialSource)]));
    }

    [Theory]
    [InlineData("/memory/Trivial.txt")]
    [InlineData("/memory/Trivial")]
    [InlineData("/memory/Trivial.cs.txt")]
    public void TranspileSourcesRejectsANonCSharpPath(string path)
    {
        var exception = Assert.Throws<ArgumentException>(() =>
            CudaTranspiler.TranspileSources([new CudaSourceText(path, TrivialSource)]));

        Assert.Contains(".cs file", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSourcesRejectsDuplicatePaths()
    {
        var exception = Assert.Throws<ArgumentException>(() =>
            CudaTranspiler.TranspileSources(
            [
                new CudaSourceText("/memory/Trivial.cs", TrivialSource),
                new CudaSourceText("/memory/Trivial.cs", TrivialSource)
            ]));

        Assert.Contains("more than once", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileSourcesRejectsZeroSources()
    {
        Assert.Throws<ArgumentException>(() => CudaTranspiler.TranspileSources([]));
    }

    [Fact]
    public void TranspileSourcesKeepsTheGivenPathAsTheSyntaxTreePath()
    {
        const string path = "relative/dir/Trivial.cs";

        var result = CudaTranspiler.TranspileSources(
            [new CudaSourceText(path, TrivialSource)]);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.NotEmpty(result.SourceMap);
        Assert.All(
            result.SourceMap,
            static entry => Assert.Equal(path, entry.SourcePath));
    }

    private static void AssertSameOutput(
        CudaTranspilationResult expected,
        CudaTranspilationResult actual)
    {
        Assert.True(expected.Succeeded, FormatDiagnostics(expected.Diagnostics));
        Assert.True(actual.Succeeded, FormatDiagnostics(actual.Diagnostics));
        Assert.NotEmpty(expected.Source);
        Assert.Equal(expected.Source, actual.Source);
        AssertSequence(expected.SourceMap, actual.SourceMap);
        AssertSequence(expected.EntryPoints, actual.EntryPoints);
    }

    private static void AssertSequence<T>(ImmutableArray<T> expected, ImmutableArray<T> actual) =>
        Assert.Equal((IEnumerable<T>)expected, (IEnumerable<T>)actual);

    private static string GetInputPath(string name) =>
        Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "FileInputs", name));

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
