using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compiler;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CudaAnalyzerDesignTimeTests
{
    // A rooted path that is never touched on disk; the analyzer only maps source paths relative to it.
    private static readonly string VirtualRoot = Path.GetFullPath(Path.DirectorySeparatorChar.ToString());

    [Fact]
    public async Task DesignTimeBuildReportsCudaSemanticErrorsWithoutPayload()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Kernel
            {
                [CudaGlobal]
                private static object Run() => new object();
            }
            """;

        var diagnostics = await AnalyzeAsync(source).ConfigureAwait(true);

        Assert.Contains(diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA007", StringComparison.Ordinal));
        Assert.DoesNotContain(diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS2CUDA023", StringComparison.Ordinal));
    }

    [Fact]
    public async Task DesignTimeBuildValidatesValidMarkerWithoutRequiringPayloadPath()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Kernel
            {
                [CudaGlobal]
                private static void Run(int* output)
                {
                    output[0] = 1;
                }
            }
            """;

        var diagnostics = await AnalyzeAsync(source).ConfigureAwait(true);

        Assert.DoesNotContain(diagnostics, static diagnostic =>
            diagnostic.Severity == DiagnosticSeverity.Error);
    }

    // 0.3.6 read such a value as false without a word.
    [Theory]
    [InlineData("yes")]
    [InlineData("1")]
    public async Task ATranspileToCudaValueThatIsNotABooleanIsWarnedAbout(string value)
    {
        var diagnostics = await AnalyzeAsync("internal static class Plain { }", value).ConfigureAwait(true);

        var matching = diagnostics
            .Where(static item => string.Equals(item.Id, "CS2CUDA051", StringComparison.Ordinal))
            .ToArray();
        Assert.True(matching is [_], $"CS2CUDA051 was reported {matching.Length} times.");
        var diagnostic = matching[0];
        Assert.Equal(DiagnosticSeverity.Warning, diagnostic.Severity);
        Assert.Contains(
            "'" + value + "'",
            diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture),
            StringComparison.Ordinal);
    }

    [Fact]
    public async Task AnOutputPathWithoutTheEntireProjectIsWarnedAbout()
    {
        var diagnostics = await AnalyzeAsync("internal static class Plain { }", "false", "cuda/whole.cu").ConfigureAwait(true);

        var matching = diagnostics
            .Where(static item => string.Equals(item.Id, "CS2CUDA063", StringComparison.Ordinal))
            .ToArray();
        Assert.True(matching is [_], $"CS2CUDA063 was reported {matching.Length} times.");
        Assert.Contains(
            "'cuda/whole.cu'",
            matching[0].GetMessage(System.Globalization.CultureInfo.InvariantCulture),
            StringComparison.Ordinal);
    }

    private static async Task<ImmutableArray<Diagnostic>> AnalyzeAsync(
        string source,
        string entireProject = "false",
        string outputPath = "")
    {
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            Path.Combine(VirtualRoot, "DesignTimeKernel.cs"));
        var references = new Dictionary<string, MetadataReference>(
            StringComparer.OrdinalIgnoreCase);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }
        references[typeof(Cuda).Assembly.Location] =
            MetadataReference.CreateFromFile(typeof(Cuda).Assembly.Location);
        var compilation = CSharpCompilation.Create(
            "DesignTimeInput",
            [tree],
            references.Values,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                allowUnsafe: true));
        var globalOptions = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["build_property.SupprocomCSharp2CUDAEnabled"] = "true",
            ["build_property.TranspileToCUDA"] = entireProject,
            ["build_property.TranspileToCUDAOutputPath"] = outputPath,
            ["build_property.DesignTimeBuild"] = "true",
            ["build_property.IsCrossTargetingBuild"] = "false",
            ["build_property.SupprocomCSharp2CUDASourceRoot"] = VirtualRoot
        };
        var analyzerOptions = new AnalyzerOptions(
            [],
            new TestAnalyzerConfigOptionsProvider(globalOptions));
        return await compilation.WithAnalyzers(
                [new CudaTranspilationAnalyzer()],
                analyzerOptions)
            .GetAnalyzerDiagnosticsAsync().ConfigureAwait(false);
    }
}
