using System.Collections.Immutable;
using System.Globalization;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compiler;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CudaBuildCacheIntegrationTests
{
    private const string CachePropertyName = "SupprocomCSharp2CUDACacheDirectory";

    private const string KernelSource = """
        using System;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            internal sealed class CudaNameAttribute : Attribute
            {
                public CudaNameAttribute(string name)
                {
                    Name = name;
                }

                public string Name { get; }
            }

            [CudaName("uint3")]
            internal struct CudaUint3
            {
                public uint x;
                public uint y;
                public uint z;

                public CudaUint3(uint x, uint y, uint z)
                {
                    this.x = x;
                    this.y = y;
                    this.z = z;
                }
            }

            internal static class CudaCalls
            {
                [CudaName("threadIdx")]
                public static CudaUint3 threadIdx => default;
            }
        }

        namespace Demo
        {
            [TranspileToCUDA]
            public static unsafe class CachedKernel
            {
                [CudaGlobal]
                public static void Fill(int* output)
                {
                    output[(int)threadIdx.x] = 7;
                }
            }
        }
        """;

    private sealed record AnalyzerOutcome(ImmutableArray<Diagnostic> Diagnostics, string? Payload);

    [Fact]
    public void CacheDirectoryPropertySupportsAbsoluteRelativeAndBlankValues()
    {
        var sourceRoot = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "c2c-root-" + Guid.NewGuid().ToString("N")));
        var absoluteCache = Path.GetFullPath(Path.Combine(Path.GetTempPath(), "c2c-abs-" + Guid.NewGuid().ToString("N")));

        var absent = CreateOptions(sourceRoot);
        var blank = CreateOptions(sourceRoot, (CachePropertyName, "   "));
        var absolute = CreateOptions(sourceRoot, (CachePropertyName, absoluteCache));
        var relative = CreateOptions(sourceRoot, (CachePropertyName, ".cuda-cache"));

        Assert.Null(absent.Cache);
        Assert.Null(blank.Cache);
        Assert.NotNull(absolute.Cache);
        Assert.Equal(absoluteCache, CudaBuildProperties.GetDiskCacheDirectory(absolute.Cache), StringComparer.Ordinal);
        Assert.NotNull(relative.Cache);
        Assert.Equal(
            Path.GetFullPath(Path.Combine(sourceRoot, ".cuda-cache")),
            CudaBuildProperties.GetDiskCacheDirectory(relative.Cache),
            StringComparer.Ordinal);
    }

    [Fact]
    public async Task AnalyzerPopulatesDiskCacheAndProducesByteIdenticalPayloadOnSecondRun()
    {
        var root = Path.Combine(Path.GetTempPath(), "c2c-analyzer-cache-" + Guid.NewGuid().ToString("N"));
        var cacheDir = Path.Combine(root, "cache");
        var payloadPath = Path.Combine(root, "Supprocom.CSharp2CUDA.payload");
        try
        {
            var compilation = CreateCompilation(root);
            var first = await RunAnalyzerAsync(compilation, root, payloadPath, cacheDir, designTime: false)
                .ConfigureAwait(true);

            Assert.DoesNotContain(first.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.NotNull(first.Payload);
            Assert.True(Directory.Exists(cacheDir));
            var cacheFiles = Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories).ToArray();
            Assert.NotEmpty(cacheFiles);

            var second = await RunAnalyzerAsync(compilation, root, payloadPath, cacheDir, designTime: false)
                .ConfigureAwait(true);

            Assert.DoesNotContain(second.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.NotNull(second.Payload);
            Assert.Equal(first.Payload, second.Payload, StringComparer.Ordinal);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task DesignTimeBuildDoesNotWriteNewCacheFiles()
    {
        var root = Path.Combine(Path.GetTempPath(), "c2c-designtime-cache-" + Guid.NewGuid().ToString("N"));
        var cacheDir = Path.Combine(root, "empty-cache");
        var payloadPath = Path.Combine(root, "Supprocom.CSharp2CUDA.payload");
        Directory.CreateDirectory(cacheDir);
        try
        {
            var compilation = CreateCompilation(root);
            var outcome = await RunAnalyzerAsync(compilation, root, payloadPath, cacheDir, designTime: true)
                .ConfigureAwait(true);

            Assert.DoesNotContain(outcome.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.Null(outcome.Payload);
            Assert.Empty(Directory.EnumerateFiles(cacheDir, "*", SearchOption.AllDirectories));
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task ChangingRequireExactMathOptionsInvalidatesDiskCacheEntry()
    {
        var root = Path.Combine(Path.GetTempPath(), "c2c-option-cache-" + Guid.NewGuid().ToString("N"));
        var cacheDir = Path.Combine(root, "cache");
        var payloadPath = Path.Combine(root, "Supprocom.CSharp2CUDA.payload");
        try
        {
            var compilation = CreateCompilation(root);
            var strict = await RunAnalyzerAsync(
                compilation,
                root,
                payloadPath,
                cacheDir,
                designTime: false,
                (CudaBuildProperties.RequireExactMathOptionsName, "true")).ConfigureAwait(true);
            var relaxed = await RunAnalyzerAsync(
                compilation,
                root,
                payloadPath,
                cacheDir,
                designTime: false,
                (CudaBuildProperties.RequireExactMathOptionsName, "false")).ConfigureAwait(true);

            Assert.DoesNotContain(strict.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.DoesNotContain(relaxed.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.Contains("__USE_FAST_MATH__", strict.Payload, StringComparison.Ordinal);
            Assert.NotNull(relaxed.Payload);
            Assert.DoesNotContain("__USE_FAST_MATH__", relaxed.Payload, StringComparison.Ordinal);
            Assert.NotEqual(strict.Payload, relaxed.Payload, StringComparer.Ordinal);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task UnwritableCacheDirReportsCs2Cuda074WarningAndSucceeds()
    {
        var root = Path.Combine(Path.GetTempPath(), "c2c-unwritable-cache-" + Guid.NewGuid().ToString("N"));
        var blockedCachePath = Path.Combine(root, "not-a-directory");
        var payloadPath = Path.Combine(root, "Supprocom.CSharp2CUDA.payload");
        Directory.CreateDirectory(root);
        await File.WriteAllTextAsync(blockedCachePath, "blocker", new UTF8Encoding(false)).ConfigureAwait(true);
        try
        {
            var compilation = CreateCompilation(root);
            var outcome = await RunAnalyzerAsync(compilation, root, payloadPath, blockedCachePath, designTime: false)
                .ConfigureAwait(true);

            Assert.DoesNotContain(outcome.Diagnostics, static d => d.Severity == DiagnosticSeverity.Error);
            Assert.NotNull(outcome.Payload);
            var warnings = outcome.Diagnostics
                .Where(static d => string.Equals(d.Id, "CS2CUDA074", StringComparison.Ordinal))
                .ToArray();
            Assert.True(warnings.Length is 1, "Expected exactly one CS2CUDA074 warning.");
            Assert.Equal(DiagnosticSeverity.Warning, warnings[0].Severity);
            var expectedPrefix = $"The cache directory '{Path.GetFullPath(blockedCachePath)}' cannot be used: ";
            Assert.StartsWith(expectedPrefix, warnings[0].GetMessage(CultureInfo.InvariantCulture), StringComparison.Ordinal);
        }
        finally
        {
            if (Directory.Exists(root))
                Directory.Delete(root, recursive: true);
        }
    }

    private static CudaTranspilationOptions CreateOptions(
        string sourceRoot,
        params (string Name, string Value)[] properties)
    {
        var map = properties.ToDictionary(
            static item => "build_property." + item.Name,
            static item => item.Value,
            StringComparer.Ordinal);
        Assert.True(
            CudaBuildProperties.TryCreateOptions(
                new TestAnalyzerConfigOptions(map),
                sourceRoot,
                transpileAttributedClassesOnly: false,
                out var options,
                out var error),
            error);
        Assert.Null(error);
        return options!;
    }

    private static CSharpCompilation CreateCompilation(string sourceRoot)
    {
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(KernelSource, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            Path.Combine(sourceRoot, "CachedKernel.cs"));
        var references = new Dictionary<string, MetadataReference>(StringComparer.OrdinalIgnoreCase);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }
        references[typeof(Cuda).Assembly.Location] = MetadataReference.CreateFromFile(typeof(Cuda).Assembly.Location);
        return CSharpCompilation.Create(
            "BuildCacheIntegrationInput",
            [tree],
            references.Values,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                allowUnsafe: true));
    }

    private static async Task<AnalyzerOutcome> RunAnalyzerAsync(
        CSharpCompilation compilation,
        string sourceRoot,
        string payloadPath,
        string cacheDirectory,
        bool designTime,
        params (string Name, string Value)[] extraProperties)
    {
        var globalOptions = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["build_property.SupprocomCSharp2CUDAEnabled"] = "true",
            ["build_property.TranspileToCUDA"] = "false",
            ["build_property.DesignTimeBuild"] = designTime ? "true" : "false",
            ["build_property.IsCrossTargetingBuild"] = "false",
            ["build_property.SupprocomCSharp2CUDASourceRoot"] = sourceRoot,
            ["build_property.SupprocomCSharp2CUDAIntermediatePayloadPath"] = payloadPath,
            ["build_property." + CachePropertyName] = cacheDirectory
        };
        foreach (var (name, value) in extraProperties)
            globalOptions["build_property." + name] = value;
        var analyzerOptions = new AnalyzerOptions([], new TestAnalyzerConfigOptionsProvider(globalOptions));
        var diagnostics = await compilation
            .WithAnalyzers([new CudaTranspilationAnalyzer()], analyzerOptions)
            .GetAnalyzerDiagnosticsAsync().ConfigureAwait(false);
        var payload = File.Exists(payloadPath)
            ? await File.ReadAllTextAsync(payloadPath).ConfigureAwait(false)
            : null;
        return new AnalyzerOutcome(diagnostics, payload);
    }
}
