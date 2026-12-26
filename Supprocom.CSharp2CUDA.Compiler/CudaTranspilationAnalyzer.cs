using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Diagnostics;

namespace Supprocom.CSharp2CUDA.Compiler;

#pragma warning disable RS1041 // This product targets the .NET 10 Roslyn host exclusively.
[DiagnosticAnalyzer(LanguageNames.CSharp)]
public sealed class CudaTranspilationAnalyzer : DiagnosticAnalyzer
{
#pragma warning restore RS1041
    private const string PropertyPrefix = "build_property.";
    private const string EnabledProperty = PropertyPrefix + "SupprocomCSharp2CUDAEnabled";
    private const string EntireProjectProperty = PropertyPrefix + "TranspileToCUDA";
    private const string ProjectOutputPathProperty =
        PropertyPrefix + "TranspileToCUDAOutputPath";
    private const string IntermediatePayloadPathProperty =
        PropertyPrefix + "SupprocomCSharp2CUDAIntermediatePayloadPath";
    private const string SourceRootProperty =
        PropertyPrefix + "SupprocomCSharp2CUDASourceRoot";
    private const string DesignTimeBuildProperty = PropertyPrefix + "DesignTimeBuild";
    private const string CrossTargetingBuildProperty = PropertyPrefix + "IsCrossTargetingBuild";

    public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics =>
        CudaDiagnostics.All;

    public override void Initialize(AnalysisContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        context.EnableConcurrentExecution();
        context.ConfigureGeneratedCodeAnalysis(
            GeneratedCodeAnalysisFlags.Analyze |
            GeneratedCodeAnalysisFlags.ReportDiagnostics);
        context.RegisterCompilationAction(AnalyzeCompilation);
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Design", "CA1031:Do not catch general exception types", Justification = "The analyzer boundary must report CS2CUDA023 instead of an unhandled AD0001 compiler crash.")]
    private static void AnalyzeCompilation(CompilationAnalysisContext context)
    {
        var globalOptions = context.Options.AnalyzerConfigOptionsProvider.GlobalOptions;
        if (!GetBoolean(globalOptions, EnabledProperty) ||
            GetBoolean(globalOptions, CrossTargetingBuildProperty) ||
            context.Compilation is not CSharpCompilation compilation)
        {
            return;
        }

        try
        {
            // As in earlier 0.3 releases a value that is not a boolean reads as false; the warning names it.
            var requested = GetProperty(globalOptions, EntireProjectProperty);
            if (!string.IsNullOrWhiteSpace(requested) && !bool.TryParse(requested, out _))
            {
                context.ReportDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.UnreadEntireProjectValue,
                    Location.None,
                    requested));
            }

            var entireProject = GetBoolean(globalOptions, EntireProjectProperty);
            var designTimeBuild = GetBoolean(globalOptions, DesignTimeBuildProperty);
            if (!CudaBuildProperties.TryCreateOptions(
                    globalOptions,
                    GetProperty(globalOptions, SourceRootProperty),
                    !entireProject,
                    out var options,
                    out var configurationError))
            {
                context.ReportDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.BuildFailure,
                    Location.None,
                    configurationError));
                return;
            }

            if (designTimeBuild && options!.Cache is { Options.DiskCacheDirectory: not null })
                options = WithReadOnlyDiskCache(options);

            ReportUnusedProjectOutputPath(context, globalOptions, entireProject);
            if (!entireProject && !CudaTranspiler.HasAttributedTranslationUnit(compilation))
                return;
            Transpile(
                context,
                globalOptions,
                compilation,
                options!,
                entireProject,
                designTimeBuild);
        }
        catch (Exception exception)
        {
            context.ReportDiagnostic(Diagnostic.Create(
                CudaDiagnostics.BuildFailure,
                Location.None,
                exception.Message));
        }
    }

    private static CudaTranspilationOptions WithReadOnlyDiskCache(CudaTranspilationOptions options)
    {
        var cache = options.Cache!;
        return new CudaTranspilationOptions
        {
            SourceRoot = options.SourceRoot,
            NewLine = options.NewLine,
            EmitLineDirectives = options.EmitLineDirectives,
            MaxInlineArrayLength = options.MaxInlineArrayLength,
            RequireExternalDefinitions = options.RequireExternalDefinitions,
            RequireExactMathOptions = options.RequireExactMathOptions,
            RuntimeParameters = options.RuntimeParameters,
            Specializations = options.Specializations,
            EntryPointNames = options.EntryPointNames,
            TranspileAttributedClassesOnly = options.TranspileAttributedClassesOnly,
            Cache = new CudaTranspilationCache(new CudaTranspilationCacheOptions
            {
                MaxMemoryEntries = cache.Options.MaxMemoryEntries,
                DiskCacheDirectory = cache.Options.DiskCacheDirectory,
                ReadOnlyDiskCache = true
            })
        };
    }

    private static void ReportUnusedProjectOutputPath(
        CompilationAnalysisContext context,
        AnalyzerConfigOptions globalOptions,
        bool entireProject)
    {
        var projectOutputPath = GetProperty(globalOptions, ProjectOutputPathProperty);
        if (!entireProject && !string.IsNullOrWhiteSpace(projectOutputPath))
        {
            context.ReportDiagnostic(Diagnostic.Create(
                CudaDiagnostics.UnusedProjectOutputPath,
                Location.None,
                projectOutputPath));
        }
    }

    private static void Transpile(
        CompilationAnalysisContext context,
        AnalyzerConfigOptions globalOptions,
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        bool entireProject,
        bool designTimeBuild)
    {
        var before = options.Cache?.GetStatistics();
        var result = CudaTranspiler.Transpile(
            compilation,
            options);
        var reportedCacheUnavailable = false;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (string.Equals(diagnostic.Id, CudaDiagnostics.CacheUnavailable.Id, StringComparison.Ordinal))
                reportedCacheUnavailable = true;
            if (diagnostic.Id.StartsWith("CS2CUDA", StringComparison.Ordinal))
                context.ReportDiagnostic(diagnostic);
        }
        if (!reportedCacheUnavailable && options.Cache is { } cache && before is not null)
        {
            var after = cache.GetStatistics();
            if (after.DiskReadErrors > before.DiskReadErrors ||
                after.DiskWriteErrors > before.DiskWriteErrors)
            {
                context.ReportDiagnostic(Diagnostic.Create(
                    CudaDiagnostics.CacheUnavailable,
                    Location.None,
                    cache.Options.DiskCacheDirectory ?? string.Empty,
                    cache.LastDiskError ?? "I/O error"));
            }
        }
        if (designTimeBuild || !result.Succeeded || string.IsNullOrEmpty(result.Source))
            return;

        var relativePath = entireProject
            ? GetProperty(globalOptions, ProjectOutputPathProperty)
            : result.RequestedOutputPath;
        if (string.IsNullOrWhiteSpace(relativePath))
            relativePath = compilation.AssemblyName + ".cu";
        if (!CudaOutputPath.TryNormalize(relativePath, out var normalizedPath))
        {
            context.ReportDiagnostic(Diagnostic.Create(
                CudaDiagnostics.InvalidOutputPath,
                Location.None,
                relativePath));
            return;
        }

        var payloadPath = GetRequiredProperty(
            globalOptions,
            IntermediatePayloadPathProperty);
        WritePayload(payloadPath, normalizedPath, result.Source);
    }

    [System.Diagnostics.CodeAnalysis.SuppressMessage("MicrosoftCodeAnalysisCorrectness", "RS1035:Do not use APIs banned for analyzers", Justification = "The build-only analyzer intentionally atomically stages an MSBuild-owned payload; the design-time gate returns before this method.")]
    private static void WritePayload(string payloadPath, string relativePath, string source)
    {
        payloadPath = Path.GetFullPath(payloadPath);
        Directory.CreateDirectory(Path.GetDirectoryName(payloadPath)!);
        var temporaryPath = payloadPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(
                temporaryPath,
                relativePath + "\n" + source,
                new UTF8Encoding(false));
            File.Move(temporaryPath, payloadPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }

    private static string GetRequiredProperty(
        AnalyzerConfigOptions options,
        string name)
    {
        var value = GetProperty(options, name);
        if (string.IsNullOrWhiteSpace(value))
            throw new InvalidOperationException($"Compiler property '{name}' is missing.");
        return value;
    }

    private static string? GetProperty(AnalyzerConfigOptions options, string name) =>
        options.TryGetValue(name, out var value) ? value : null;

    private static bool GetBoolean(AnalyzerConfigOptions options, string name) =>
        bool.TryParse(GetProperty(options, name), out var value) && value;
}
