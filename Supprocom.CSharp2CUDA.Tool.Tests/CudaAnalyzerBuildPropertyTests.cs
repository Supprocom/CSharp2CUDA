using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compiler;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CudaAnalyzerBuildPropertyTests
{
    // A rooted path that is never touched on disk; the analyzer only maps source paths relative to it.
    private static readonly string VirtualRoot = Path.GetFullPath(Path.DirectorySeparatorChar.ToString());

    private const string Source = """
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        internal static unsafe class Layout
        {
            [CudaParameter] public static int Rows = 128;

            [CudaGlobal]
            private static void Run(int* output) { output[0] = Rows; }
        }
        """;

    private sealed record Outcome(ImmutableArray<Diagnostic> Diagnostics, string? Payload);

    [Fact]
    public async Task WithoutTheNewPropertiesTheOutputIsUnchanged()
    {
        var outcome = await AnalyzeAsync();

        Assert.DoesNotContain(outcome.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
        Assert.NotNull(outcome.Payload);
        Assert.Contains("= 128);", outcome.Payload, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__", outcome.Payload, StringComparison.Ordinal);
        Assert.DoesNotContain("\r\n", outcome.Payload, StringComparison.Ordinal);
        Assert.Contains("#line", outcome.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task SpecializationsBakeAValue()
    {
        var outcome = await AnalyzeAsync((CudaBuildProperties.SpecializationsName, "Demo.Layout.Rows=int:64"));

        Assert.DoesNotContain(outcome.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
        Assert.Contains("= 64);", outcome.Payload, StringComparison.Ordinal);
        Assert.DoesNotContain("= 128);", outcome.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task RuntimeParametersEmitAConstantSymbol()
    {
        var outcome = await AnalyzeAsync((CudaBuildProperties.RuntimeParametersName, "Demo.Layout.Rows"));

        Assert.DoesNotContain(outcome.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
        Assert.Contains("__constant__", outcome.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EntryPointNamesRenameAKernel()
    {
        var outcome = await AnalyzeAsync((CudaBuildProperties.EntryPointNamesName, "Demo.Layout.Run(int*)=renamed_kernel"));

        Assert.DoesNotContain(outcome.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
        Assert.Contains("renamed_kernel(", outcome.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task NewLineAndLineDirectivePropertiesReachTheTranspiler()
    {
        var crlf = await AnalyzeAsync((CudaBuildProperties.NewLineName, "crlf"));
        var plain = await AnalyzeAsync((CudaBuildProperties.EmitLineDirectivesName, "false"));

        Assert.Contains("\r\n", crlf.Payload, StringComparison.Ordinal);
        Assert.DoesNotContain("#line", plain.Payload, StringComparison.Ordinal);
    }

    [Fact]
    public async Task MaxInlineArrayLengthAndRequireExternalDefinitionsReachTheTranspiler()
    {
        var zero = await AnalyzeAsync((CudaBuildProperties.MaxInlineArrayLengthName, "0"));
        var external = await AnalyzeAsync(ExternalSource, (CudaBuildProperties.RequireExternalDefinitionsName, "true"));
        var relaxed = await AnalyzeAsync(ExternalSource, (CudaBuildProperties.RequireExternalDefinitionsName, "false"));

        // A non-positive limit is rejected by the transpiler itself and surfaces as CS2CUDA023.
        Assert.Contains(zero.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA023", StringComparison.Ordinal));
        Assert.Null(zero.Payload);
        Assert.Contains(external.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA047", StringComparison.Ordinal));
        Assert.DoesNotContain(relaxed.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
    }

    [Fact]
    public async Task RequireExactMathOptionsFalseRemovesTheGuardFromThePayload()
    {
        var byDefault = await AnalyzeAsync();
        var explicitTrue = await AnalyzeAsync((CudaBuildProperties.RequireExactMathOptionsName, "true"));
        var relaxed = await AnalyzeAsync((CudaBuildProperties.RequireExactMathOptionsName, "false"));

        Assert.Contains("__USE_FAST_MATH__", byDefault.Payload, StringComparison.Ordinal);
        Assert.Contains("__USE_FAST_MATH__", explicitTrue.Payload, StringComparison.Ordinal);
        Assert.DoesNotContain(relaxed.Diagnostics, static item => item.Severity == DiagnosticSeverity.Error);
        Assert.NotNull(relaxed.Payload);
        Assert.DoesNotContain("__USE_FAST_MATH__", relaxed.Payload, StringComparison.Ordinal);
    }

    private const string ExternalSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        namespace Demo;

        [TranspileToCUDA]
        public static unsafe class Layout
        {
            [CudaExternal]
            public static int Shared(int value) { throw new NotSupportedException(); }

            [CudaGlobal]
            public static void Run(int* output) { output[0] = Shared(1); }
        }
        """;

    [Theory]
    [InlineData(CudaBuildProperties.SpecializationsName, "Demo.Layout.Rows=int:many", "Demo.Layout.Rows=int:many")]
    [InlineData(CudaBuildProperties.SpecializationsName, "Demo.Layout.Rows=quad:1", "Demo.Layout.Rows=quad:1")]
    [InlineData(CudaBuildProperties.EntryPointNamesName, "Demo.Layout.Run(int*)", "Demo.Layout.Run(int*)")]
    [InlineData(CudaBuildProperties.NewLineName, "cr", "cr")]
    [InlineData(CudaBuildProperties.EmitLineDirectivesName, "maybe", "maybe")]
    [InlineData(CudaBuildProperties.MaxInlineArrayLengthName, "lots", "lots")]
    [InlineData(CudaBuildProperties.RequireExternalDefinitionsName, "perhaps", "perhaps")]
    [InlineData(CudaBuildProperties.RequireExactMathOptionsName, "sometimes", "sometimes")]
    public async Task AMalformedPropertyIsReportedAsCs2Cuda023AndNothingIsTranspiled(string name, string value, string entry)
    {
        var outcome = await AnalyzeAsync((name, value));

        var diagnostics = outcome.Diagnostics.Where(static item => string.Equals(item.Id, "CS2CUDA023", StringComparison.Ordinal)).ToList();
        Assert.True(diagnostics.Count is 1, "Expected exactly one CS2CUDA023 diagnostic.");
        var diagnostic = diagnostics[0];
        Assert.Equal(DiagnosticSeverity.Error, diagnostic.Severity);
        var message = diagnostic.GetMessage(System.Globalization.CultureInfo.InvariantCulture);
        Assert.Contains("'" + name + "'", message, StringComparison.Ordinal);
        Assert.Contains("'" + entry + "'", message, StringComparison.Ordinal);
        Assert.Null(outcome.Payload);
    }

    [Fact]
    public async Task AMalformedPropertyIsAlsoReportedInADesignTimeBuild()
    {
        var outcome = await AnalyzeAsync(Source, designTime: true, (CudaBuildProperties.SpecializationsName, "broken"));

        Assert.Contains(outcome.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA023", StringComparison.Ordinal));
    }

    private static Task<Outcome> AnalyzeAsync(params (string Name, string Value)[] properties) =>
        AnalyzeAsync(Source, designTime: false, properties);

    private static Task<Outcome> AnalyzeAsync(string source, params (string Name, string Value)[] properties) =>
        AnalyzeAsync(source, designTime: false, properties);

    private static async Task<Outcome> AnalyzeAsync(
        string source,
        bool designTime,
        params (string Name, string Value)[] properties)
    {
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            Path.Combine(VirtualRoot, "BuildPropertyKernel.cs"));
        var references = new Dictionary<string, MetadataReference>(StringComparer.OrdinalIgnoreCase);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }

        references[typeof(Cuda).Assembly.Location] = MetadataReference.CreateFromFile(typeof(Cuda).Assembly.Location);
        var compilation = CSharpCompilation.Create(
            "BuildPropertyInput",
            [tree],
            references.Values,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                allowUnsafe: true));
        // Real file needed: the analyzer writes its payload to the path named by a build property, so the test owns this one directory and deletes it in finally.
        var directory = Path.Combine(Path.GetTempPath(), "c2c-build-properties-" + Guid.NewGuid().ToString("N"));
        var payloadPath = Path.Combine(directory, "Supprocom.CSharp2CUDA.payload");
        try
        {
            var globalOptions = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["build_property.SupprocomCSharp2CUDAEnabled"] = "true",
                ["build_property.TranspileToCUDA"] = "false",
                ["build_property.DesignTimeBuild"] = designTime ? "true" : "false",
                ["build_property.IsCrossTargetingBuild"] = "false",
                ["build_property.SupprocomCSharp2CUDASourceRoot"] = VirtualRoot,
                ["build_property.SupprocomCSharp2CUDAIntermediatePayloadPath"] = payloadPath
            };
            foreach (var (name, value) in properties)
                globalOptions["build_property." + name] = value;
            var analyzerOptions = new AnalyzerOptions([], new TestAnalyzerConfigOptionsProvider(globalOptions));
            var diagnostics = await compilation
                .WithAnalyzers([new CudaTranspilationAnalyzer()], analyzerOptions)
                .GetAnalyzerDiagnosticsAsync().ConfigureAwait(false);
            var payload = File.Exists(payloadPath) ? await File.ReadAllTextAsync(payloadPath).ConfigureAwait(false) : null;
            return new Outcome(diagnostics, payload);
        }
        finally
        {
            if (Directory.Exists(directory))
                Directory.Delete(directory, recursive: true);
        }
    }
}
