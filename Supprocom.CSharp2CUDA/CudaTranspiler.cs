using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.Compilation;

namespace Supprocom.CSharp2CUDA;

public static class CudaTranspiler
{
    private const int MaxCachedReferences = 1024;
    private const int MaxCachedSyntaxTrees = 512;
    private const int MaxCachedBaseCompilations = 16;
    private const int ParallelParseThreshold = 4;

    private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;
    private static readonly StringComparison PathComparison = OperatingSystem.IsWindows()
        ? StringComparison.OrdinalIgnoreCase
        : StringComparison.Ordinal;

    private static readonly ConcurrentDictionary<string, MetadataReference> ImmutableReferenceCache = new(PathComparer);
    private static readonly ConcurrentDictionary<ReferenceFileKey, MetadataReference> ReferenceCache = new();
    private static readonly BoundedCache<SyntaxTreeKey, SyntaxTree> SyntaxTreeCache = new(MaxCachedSyntaxTrees);
    private static readonly BoundedCache<BaseCompilationKey, CSharpCompilation> BaseCompilationCache = new(MaxCachedBaseCompilations);

    private static readonly string? ProductAssemblyPath =
        string.IsNullOrWhiteSpace(typeof(TranspileToCUDAAttribute).Assembly.Location)
            ? null
            : Path.GetFullPath(typeof(TranspileToCUDAAttribute).Assembly.Location);
    private static readonly string? ProductAssemblyFileName =
        ProductAssemblyPath is null ? null : Path.GetFileName(ProductAssemblyPath);

    private static readonly HashSet<string> MinimalCoreAssemblyNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "System.Private.CoreLib",
        "System.Runtime",
        "System.Numerics.Vectors",
        "System.Runtime.CompilerServices.Unsafe",
        "System.Memory",
        "System.Runtime.InteropServices",
        "System.Collections",
        "System.Linq",
        "System.Console",
        "System.Threading",
        "System.Buffers",
        "System.Numerics",
        "System.Text.RegularExpressions",
        "System.Private.Uri",
        "Supprocom.CSharp2CUDA.Functions",
        "netstandard",
        "mscorlib"
    };

    private const string DefaultAssemblyName = "Supprocom.CSharp2CUDA.Input";

    private static readonly CSharpCompilationOptions DefaultRoslynOptions = new(
        OutputKind.DynamicallyLinkedLibrary,
        optimizationLevel: OptimizationLevel.Release,
        checkOverflow: false,
        allowUnsafe: true,
        nullableContextOptions: NullableContextOptions.Enable,
        concurrentBuild: true);

    private static readonly CSharpParseOptions DefaultParseOptions = new(LanguageVersion.CSharp14);
    private static readonly string DefaultParseOptionsKey =
        CudaTranspilationCacheKey.ComputeParseOptionsKey(DefaultParseOptions);

    private static readonly Lazy<ImmutableArray<string>> DefaultReferencePaths =
        new(ComputeDefaultReferencePaths, LazyThreadSafetyMode.ExecutionAndPublication);
    private static readonly Lazy<HashSet<string>> DefaultReferencePathSet =
        new(CreateDefaultReferencePathSet, LazyThreadSafetyMode.ExecutionAndPublication);
    private static readonly Lazy<byte[]?> DefaultReferenceKeyBytes =
        new(ComputeDefaultReferenceKeyBytes, LazyThreadSafetyMode.ExecutionAndPublication);
    private static readonly Lazy<DefaultCompilationBundle> MinimalBundle =
        new(CreateMinimalBundle, LazyThreadSafetyMode.ExecutionAndPublication);
    private static readonly Lazy<DefaultCompilationBundle> FullBundle =
        new(CreateFullBundle, LazyThreadSafetyMode.ExecutionAndPublication);

    private const string TranspileAttributeName =
        "Supprocom.CSharp2CUDA.TranspileToCUDAAttribute";

    public static CudaTranspilationResult TranspileFiles(
        IEnumerable<string> sourcePaths,
        CudaFileCompilationOptions? compilationOptions = null,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(sourcePaths);
        compilationOptions ??= new CudaFileCompilationOptions();
        ValidateFileCompilationOptions(compilationOptions);

        var paths = ResolveSourcePaths(sourcePaths);
        var sources = new List<CudaTranspilationCacheKey.SourceInput>(paths.Count);
        foreach (ref readonly var path in CollectionsMarshal.AsSpan(paths))
        {
            using var stream = File.OpenRead(path);
            var text = SourceText.From(
                stream,
                encoding: null,
                checksumAlgorithm: SourceHashAlgorithm.Sha256);
            sources.Add(new CudaTranspilationCacheKey.SourceInput(path, text));
        }

        return TranspileSourceInputs(sources, compilationOptions, options);
    }

    private static CudaTranspilationResult TranspileSourceInputs(
        List<CudaTranspilationCacheKey.SourceInput> sources,
        CudaFileCompilationOptions compilationOptions,
        CudaTranspilationOptions? options)
    {
        options ??= new CudaTranspilationOptions();
        ValidateOptions(options);

        var parseOptions = CreateParseOptions(compilationOptions);
        var resolvedReferences = ResolveReferencePaths(compilationOptions);
        var cache = options.Cache ?? CudaTranspilationCache.Default;
        var cacheEnabled = cache.MaxMemoryEntries > 0 || cache.DiskCacheDirectory is not null;
        if (cacheEnabled)
        {
            var precomputedReferenceBytes = resolvedReferences.UseDefaultReferenceKeyBytes
                ? DefaultReferenceKeyBytes.Value
                : null;
            if (CudaTranspilationCacheKey.TryComputeForSources(
                sources,
                parseOptions,
                DefaultAssemblyName,
                DefaultRoslynOptions,
                resolvedReferences.CacheKeyReferencePaths,
                options,
                out var cacheKey,
                precomputedReferenceBytes))
            {
                var result = cache.GetOrCompute(
                    cacheKey,
                    () => ParseCachedSourceInputs(sources, parseOptions),
                    () => ComputeForSourceInputs(
                        sources,
                        parseOptions,
                        resolvedReferences.ExtraReferencePaths,
                        options),
                    out var diskError);
                if (diskError is not null && cache.DiskCacheDirectory is { } diskDirectory)
                    return AppendCacheWarning(result, diskDirectory, diskError);
                return result;
            }
        }

        var (uncachedResult, _) = ComputeForSourceInputs(
            sources,
            parseOptions,
            resolvedReferences.ExtraReferencePaths,
            options);
        return uncachedResult;
    }

    private static (CudaTranspilationResult Result, ImmutableArray<SyntaxTree> Trees) ComputeForSourceInputs(
        List<CudaTranspilationCacheKey.SourceInput> sources,
        CSharpParseOptions parseOptions,
        ImmutableArray<string> extraReferencePaths,
        CudaTranspilationOptions options)
    {
        ImmutableArray<SyntaxTree> trees = [];
        if (!MinimalBundle.IsValueCreated)
        {
            Parallel.Invoke(
                () => trees = ParseCachedSourceInputs(sources, parseOptions),
                static () => _ = MinimalBundle.Value);
        }
        else
        {
            trees = ParseCachedSourceInputs(sources, parseOptions);
        }

        var minimalCompilation = CreateCompilationFromBundle(
            MinimalBundle.Value,
            trees,
            extraReferencePaths);
        var result = TranspileUncached(
            minimalCompilation,
            options,
            precomputedAnalysis: null,
            out var hasMissingReferenceError);
        if (hasMissingReferenceError)
        {
            var fullCompilation = CreateCompilationFromBundle(
                FullBundle.Value,
                trees,
                extraReferencePaths);
            result = TranspileUncached(
                fullCompilation,
                options,
                precomputedAnalysis: null,
                out _);
        }
        return (result, trees);
    }

    private static ImmutableArray<SyntaxTree> ParseCachedSourceInputs(
        List<CudaTranspilationCacheKey.SourceInput> sources,
        CSharpParseOptions parseOptions)
    {
        var parseOptionsKey = ReferenceEquals(parseOptions, DefaultParseOptions)
            ? DefaultParseOptionsKey
            : CudaTranspilationCacheKey.ComputeParseOptionsKey(parseOptions);
        if (sources.Count >= ParallelParseThreshold)
        {
            var parsed = new SyntaxTree[sources.Count];
            _ = Parallel.For(0, sources.Count, index =>
                parsed[index] = ParseCachedSourceInput(sources[index], parseOptions, parseOptionsKey));
            return ImmutableCollectionsMarshal.AsImmutableArray(parsed);
        }

        var syntaxTrees = ImmutableArray.CreateBuilder<SyntaxTree>(sources.Count);
        foreach (ref readonly var source in CollectionsMarshal.AsSpan(sources))
            syntaxTrees.Add(ParseCachedSourceInput(source, parseOptions, parseOptionsKey));
        return syntaxTrees.MoveToImmutable();
    }

    private static SyntaxTree ParseCachedSourceInput(
        CudaTranspilationCacheKey.SourceInput source,
        CSharpParseOptions parseOptions,
        string parseOptionsKey)
    {
        var key = new SyntaxTreeKey(
            CudaTranspilationCacheKey.ComputeSourceTextSha256(source.Text),
            source.Path,
            source.Text.Encoding?.WebName ?? string.Empty,
            parseOptionsKey);
        if (SyntaxTreeCache.TryGet(key, out var cached))
            return cached;
        var parsed = CSharpSyntaxTree.ParseText(source.Text, parseOptions, source.Path);
        SyntaxTreeCache.Set(key, parsed);
        return parsed;
    }

    private static CSharpCompilation CreateCompilationFromBundle(
        DefaultCompilationBundle bundle,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ImmutableArray<string> extraReferencePaths)
    {
        if (extraReferencePaths.IsEmpty)
            return bundle.BaseCompilation.AddSyntaxTrees(syntaxTrees);

        var addedReferences = ImmutableArray.CreateBuilder<MetadataReference>();
        var addedReferenceKeys = ImmutableArray.CreateBuilder<ReferenceFileKey>();
        foreach (var path in extraReferencePaths)
        {
            if (!bundle.ReferencePathSet.Contains(path))
            {
                addedReferences.Add(GetCachedReference(path, out var referenceKey));
                addedReferenceKeys.Add(referenceKey);
            }
        }

        if (addedReferences.Count == 0)
            return bundle.BaseCompilation.AddSyntaxTrees(syntaxTrees);

        var baseCompilation = GetOrCreateExtendedBaseCompilation(
            bundle,
            addedReferences.ToImmutable(),
            addedReferenceKeys.ToImmutable());
        return baseCompilation.AddSyntaxTrees(syntaxTrees);
    }

    private static CSharpCompilation GetOrCreateExtendedBaseCompilation(
        DefaultCompilationBundle bundle,
        ImmutableArray<MetadataReference> addedReferences,
        ImmutableArray<ReferenceFileKey> addedReferenceKeys)
    {
        var key = new BaseCompilationKey(
            bundle.Kind,
            BuildAddedReferencesKey(addedReferenceKeys));
        if (BaseCompilationCache.TryGet(key, out var cached))
            return cached;
        var created = bundle.BaseCompilation.AddReferences(addedReferences);
        BaseCompilationCache.Set(key, created);
        return created;
    }

    private static string BuildAddedReferencesKey(ImmutableArray<ReferenceFileKey> referenceKeys)
    {
        if (referenceKeys.Length == 1)
        {
            var single = referenceKeys[0];
            return string.Create(
                CultureInfo.InvariantCulture,
                $"{single.Path}\0{single.Length}\0{single.LastWriteTimeUtcTicks}");
        }

        var builder = new StringBuilder();
        foreach (var key in referenceKeys)
        {
            _ = builder
                .Append(key.Path)
                .Append('\0')
                .Append(key.Length.ToString(CultureInfo.InvariantCulture))
                .Append('\0')
                .Append(key.LastWriteTimeUtcTicks.ToString(CultureInfo.InvariantCulture))
                .Append('\n');
        }
        return builder.ToString();
    }

    private static List<string> ResolveSourcePaths(IEnumerable<string> sourcePaths)
    {
        var paths = new List<string>();
        var uniquePaths = new HashSet<string>(PathComparer);
        foreach (var sourcePath in sourcePaths)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath, nameof(sourcePaths));
            var path = Path.GetFullPath(sourcePath);
            if (!string.Equals(Path.GetExtension(path), ".cs", StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException(
                    $"Source path '{path}' must identify a .cs file.",
                    nameof(sourcePaths));
            }
            if (!uniquePaths.Add(path))
            {
                throw new ArgumentException(
                    $"Source path '{path}' is specified more than once.",
                    nameof(sourcePaths));
            }
            if (!File.Exists(path))
                throw new FileNotFoundException("The C# source file does not exist.", path);
            paths.Add(path);
        }

        if (paths.Count == 0)
            throw new ArgumentException("At least one C# source file is required.", nameof(sourcePaths));
        return paths;
    }

    private static CSharpParseOptions CreateParseOptions(CudaFileCompilationOptions compilationOptions) =>
        compilationOptions.PreprocessorSymbols.Count == 0
            ? DefaultParseOptions
            : new CSharpParseOptions(
                LanguageVersion.CSharp14,
                preprocessorSymbols: compilationOptions.PreprocessorSymbols);

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(compilation);
        options ??= new CudaTranspilationOptions();
        ValidateOptions(options);

        var cache = options.Cache ?? CudaTranspilationCache.Default;
        var cacheEnabled = cache.MaxMemoryEntries > 0 || cache.DiskCacheDirectory is not null;
        if (!cacheEnabled)
            return TranspileUncached(compilation, options, precomputedAnalysis: null);

        CudaCompilationAnalysis? precomputedAnalysis = null;
        if (compilation.Options.SyntaxTreeOptionsProvider is not null)
        {
            var analysis = CudaCompilationAnalysis.Analyze(compilation);
            if (!analysis.VisibleCompilerDiagnostics.IsEmpty)
                return TranspileUncached(compilation, options, analysis);
            precomputedAnalysis = analysis;
        }

        if (CudaTranspilationCacheKey.TryCompute(compilation, options, out var cacheKey))
        {
            var result = cache.GetOrCompute(
                cacheKey,
                () => compilation.SyntaxTrees,
                () => (TranspileUncached(compilation, options, precomputedAnalysis), compilation.SyntaxTrees),
                out var diskError);
            if (diskError is not null && cache.DiskCacheDirectory is { } diskDirectory)
                return AppendCacheWarning(result, diskDirectory, diskError);
            return result;
        }
        return TranspileUncached(compilation, options, precomputedAnalysis);
    }

    private static CudaTranspilationResult AppendCacheWarning(
        CudaTranspilationResult result,
        string diskDirectory,
        string diskError)
    {
        var warning = Diagnostic.Create(CudaDiagnostics.CacheUnavailable, Location.None, diskDirectory, diskError);
        return new CudaTranspilationResult(
            result.Source,
            result.Diagnostics.Add(warning),
            requestedOutputPath: result.RequestedOutputPath,
            entryPoints: result.EntryPoints);
    }

    private static CudaTranspilationResult TranspileUncached(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis? precomputedAnalysis = null) =>
        TranspileUncached(
            compilation,
            options,
            precomputedAnalysis,
            out _);

    private static CudaTranspilationResult TranspileUncached(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis? precomputedAnalysis,
        out bool hasMissingReferenceError)
    {
        if (precomputedAnalysis is not null)
            return TranspileWithPrecomputedAnalysis(compilation, options, precomputedAnalysis, out hasMissingReferenceError);

        var parseDiagnostics = CudaCompilationAnalysis.GetVisibleParseDiagnostics(
            compilation,
            out var hasParseErrors,
            out var hasMissingReferenceParseError);
        if (hasParseErrors)
        {
            hasMissingReferenceError = hasMissingReferenceParseError;
            return CreateEarlyErrorResult(parseDiagnostics, compilation.Options.CheckOverflow);
        }

        if (compilation.Options.CheckOverflow)
        {
            var compilerDiagnostics = CudaCompilationAnalysis.GetVisibleCompilerDiagnostics(
                compilation,
                out _,
                out hasMissingReferenceError);
            return CreateEarlyErrorResult(compilerDiagnostics, appendCheckedOverflow: true);
        }

        return TranspileConcurrently(compilation, options, out hasMissingReferenceError);
    }

    private static CudaTranspilationResult TranspileWithPrecomputedAnalysis(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis analysis,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        var diagnostics = analysis.VisibleCompilerDiagnostics.ToBuilder();
        if (compilation.Options.CheckOverflow)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.CheckedOverflowCompilation,
                Location.None));
        }
        if (analysis.HasCompilerErrors || compilation.Options.CheckOverflow)
        {
            hasMissingReferenceError = analysis.HasMissingReferenceError;
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        }

        return RunTranspilationPipeline(analysis.Compilation, options, analysis, diagnostics);
    }

    private static CudaTranspilationResult CreateEarlyErrorResult(
        ImmutableArray<Diagnostic> compilerDiagnostics,
        bool appendCheckedOverflow)
    {
        if (!appendCheckedOverflow)
            return new CudaTranspilationResult(string.Empty, compilerDiagnostics);

        var diagnostics = compilerDiagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.CheckedOverflowCompilation,
            Location.None));
        return new CudaTranspilationResult(string.Empty, diagnostics);
    }

    private static CudaTranspilationResult TranspileConcurrently(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        var modelAnalysis = CudaCompilationAnalysis.CreateForModels(compilation);

        ImmutableArray<Diagnostic> visibleCompilerDiagnostics = [];
        var hasCompilerErrors = false;
        var compilerMissingReference = false;
        CudaTranspilationResult? transpilerResult = null;
        Exception? transpilerException = null;

        Parallel.Invoke(
            () => visibleCompilerDiagnostics = CudaCompilationAnalysis.GetVisibleCompilerDiagnostics(
                compilation,
                out hasCompilerErrors,
                out compilerMissingReference),
            () =>
            {
                try
                {
                    var c2cDiagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
                    transpilerResult = RunTranspilationPipeline(
                        compilation,
                        options,
                        modelAnalysis,
                        c2cDiagnostics);
                }
#pragma warning disable CA1031 // Speculative transpilation runs concurrently with Roslyn diagnostics; errors are discarded when compiler errors exist and rethrown otherwise.
                catch (Exception ex)
                {
                    transpilerException = ex;
                }
#pragma warning restore CA1031
            });

        if (hasCompilerErrors)
        {
            hasMissingReferenceError = compilerMissingReference;
            return new CudaTranspilationResult(string.Empty, visibleCompilerDiagnostics);
        }

        if (Volatile.Read(ref transpilerException) is { } capturedException)
            ExceptionDispatchInfo.Capture(capturedException).Throw();

        return MergeCompilerDiagnostics(visibleCompilerDiagnostics, transpilerResult!);
    }

    private static CudaTranspilationResult RunTranspilationPipeline(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis analysis,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        var markedMethods = MarkedMethods.CudaMarkedMethodTranspiler.FindMarkedMethods(
            compilation,
            attribute,
            validateInvalidTargets: true,
            diagnostics,
            compilationAnalysis: analysis);
        if (TryHandleMarkedMethods(compilation, markedMethods, attribute, options, analysis, diagnostics) is { } markedResult)
            return markedResult;
        var selection = FindTranslationUnits(
            compilation,
            attribute,
            options.TranspileAttributedClassesOnly,
            analysis,
            diagnostics);
        if (selection.Units.Count == 0)
            return EmptyUnitsResult(options, diagnostics);
        return EmitClassUnits(compilation, selection, options, diagnostics, analysis);
    }

    private static CudaTranspilationResult MergeCompilerDiagnostics(
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        CudaTranspilationResult transpilerResult)
    {
        if (visibleCompilerDiagnostics.IsEmpty)
            return transpilerResult;

        var c2cDiagnostics = transpilerResult.Diagnostics;
        ImmutableArray<Diagnostic> mergedDiagnostics;
        if (c2cDiagnostics.IsEmpty)
        {
            mergedDiagnostics = visibleCompilerDiagnostics;
        }
        else
        {
            var merged = ImmutableArray.CreateBuilder<Diagnostic>(
                visibleCompilerDiagnostics.Length + c2cDiagnostics.Length);
            merged.AddRange(visibleCompilerDiagnostics);
            merged.AddRange(c2cDiagnostics);
            mergedDiagnostics = merged.MoveToImmutable();
        }

        return new CudaTranspilationResult(
            transpilerResult.Source,
            mergedDiagnostics,
            requestedOutputPath: transpilerResult.RequestedOutputPath,
            entryPoints: transpilerResult.EntryPoints);
    }

    private static CudaTranspilationResult EmptyUnitsResult(
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        if (options.TranspileAttributedClassesOnly)
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        diagnostics.Add(Diagnostic.Create(CudaDiagnostics.MissingTranslationUnit, Location.None));
        return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
    }

    private static CudaTranspilationResult EmitClassUnits(
        CSharpCompilation compilation,
        TranslationUnitSelection selection,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        CudaCompilationAnalysis analysis)
    {
        var plan = CudaEmissionPlan.Create(
            compilation,
            selection.Units,
            selection.Structures,
            options,
            diagnostics,
            compilationAnalysis: analysis);
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());

        var emitter = new CudaModuleEmitter(plan, options);
        var emission = emitter.Emit();

        var completedDiagnostics = diagnostics.ToImmutable();
        var failed = completedDiagnostics.Any(static diagnostic =>
            diagnostic.Severity == DiagnosticSeverity.Error);
        return new CudaTranspilationResult(
            failed ? string.Empty : emission.Source,
            completedDiagnostics,
            requestedOutputPath: selection.RequestedOutputPath,
            entryPoints: failed ? [] : emission.EntryPoints);
    }

    private static CudaTranspilationResult? TryHandleMarkedMethods(
        CSharpCompilation compilation,
        List<MethodDeclarationSyntax> markedMethods,
        INamedTypeSymbol? attribute,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis analysis,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (markedMethods.Count == 0)
            return null;
        if (HasAttributedClass(compilation, attribute, analysis))
        {
            foreach (ref readonly var markedMethod in CollectionsMarshal.AsSpan(markedMethods))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.InvalidTranslationUnit,
                    markedMethod.Identifier.GetLocation(),
                    markedMethod.Identifier.ValueText));
            }
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        }
        if (diagnostics.Any(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());
        return MarkedMethods.CudaMarkedMethodTranspiler.Transpile(
            compilation,
            markedMethods,
            options,
            diagnostics,
            compilationAnalysis: analysis);
    }

    private static bool HasAttributedClass(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        CudaCompilationAnalysis analysis)
    {
        if (attribute is null)
            return false;
        foreach (var tree in compilation.SyntaxTrees)
        {
            SemanticModel? model = null;
            foreach (var node in tree.GetRoot().DescendantNodes())
            {
                if (node is not ClassDeclarationSyntax candidate || candidate.AttributeLists.Count == 0)
                    continue;
                model ??= analysis.GetSemanticModel(tree);
                if (model.GetDeclaredSymbol(candidate) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }
        }
        return false;
    }

    internal static bool HasAttributedTranslationUnit(CSharpCompilation compilation)
    {
        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        if (attribute is null)
            return false;

        foreach (var tree in compilation.SyntaxTrees)
        {
            SemanticModel? model = null;
            foreach (var node in tree.GetRoot().DescendantNodes())
            {
                if (node is not (TypeDeclarationSyntax { AttributeLists.Count: > 0 } or
                    MethodDeclarationSyntax { AttributeLists.Count: > 0 }))
                {
                    continue;
                }
                model ??= compilation.GetSemanticModel(tree);
                if (model.GetDeclaredSymbol(node) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }
        }

        return false;
    }

    private static void ValidateOptions(CudaTranspilationOptions options)
    {
        if (options.SourceRoot is not null &&
            (string.IsNullOrWhiteSpace(options.SourceRoot) ||
             !Path.IsPathFullyQualified(options.SourceRoot)))
        {
            throw new ArgumentException(
                "SourceRoot must be a fully qualified path when it is specified.",
                nameof(options));
        }
        if (options.Specializations is null)
        {
            throw new ArgumentException("Specializations must not be null.", nameof(options));
        }
    }

    private static void ReportNonClassMember(
        MemberDeclarationSyntax member,
        SemanticModel model,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (!attributedClassesOnly && member is not InterfaceDeclarationSyntax)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                member.GetLocation(),
                member.Kind().ToString()));
            return;
        }

        if (attribute is null ||
            (member.AttributeLists.Count == 0 && !IsPartialTypeDeclaration(member)))
        {
            return;
        }

        var declaredSymbol = model.GetDeclaredSymbol(member);
        if (declaredSymbol is not null && GetMarker(declaredSymbol, attribute) is not null)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTranslationUnit,
                member.GetLocation(),
                declaredSymbol.Name));
        }
    }

    private static bool IsPartialTypeDeclaration(MemberDeclarationSyntax member) =>
        member is TypeDeclarationSyntax typeDeclaration &&
        typeDeclaration.Modifiers.Any(SyntaxKind.PartialKeyword);

    private static TranslationUnitSelection FindTranslationUnits(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        CudaCompilationAnalysis analysis,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var units = new List<ClassDeclarationSyntax>();
        var structures = new List<TypeDeclarationSyntax>();
        string? requestedOutputPath = null;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var root = tree.GetRoot();
            var model = analysis.GetSemanticModel(tree);
            if (attributedClassesOnly)
                ValidateNestedTranslationUnitMarkers(root, model, attribute, diagnostics);

            foreach (var member in EnumerateTopLevelMembers(root))
            {
                if (!attributedClassesOnly && TryGetStructDeclaration(member, out var structure))
                {
                    structures.Add(structure);
                    continue;
                }

                if (member is not ClassDeclarationSyntax candidate)
                {
                    ReportNonClassMember(member, model, attribute, attributedClassesOnly, diagnostics);
                    continue;
                }

                TrySelectClassUnit(
                    candidate,
                    model,
                    attribute,
                    attributedClassesOnly,
                    units,
                    diagnostics,
                    ref requestedOutputPath);
            }
        }

        return new TranslationUnitSelection(units, structures, requestedOutputPath);
    }

    private static void TrySelectClassUnit(
        ClassDeclarationSyntax candidate,
        SemanticModel model,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        List<ClassDeclarationSyntax> units,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        ref string? requestedOutputPath)
    {
        if (attributedClassesOnly &&
            (attribute is null ||
             (candidate.AttributeLists.Count == 0 &&
              !candidate.Modifiers.Any(SyntaxKind.PartialKeyword))))
        {
            return;
        }

        if (model.GetDeclaredSymbol(candidate) is not INamedTypeSymbol symbol)
            return;
        if (!attributedClassesOnly)
        {
            units.Add(candidate);
            return;
        }

        var marker = GetMarker(symbol, attribute);
        if (marker is null)
            return;
        units.Add(candidate);
        ValidateRequestedOutputPath(
            marker,
            candidate,
            diagnostics,
            ref requestedOutputPath);
    }

    private static bool TryGetStructDeclaration(
        MemberDeclarationSyntax member,
        out TypeDeclarationSyntax structure)
    {
        if (member is TypeDeclarationSyntax
            {
                RawKind: (int)SyntaxKind.StructDeclaration or (int)SyntaxKind.RecordStructDeclaration
            } declaration)
        {
            structure = declaration;
            return true;
        }
        structure = null!;
        return false;
    }

    private static void ValidateNestedTranslationUnitMarkers(
        SyntaxNode root,
        SemanticModel model,
        INamedTypeSymbol? attribute,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (attribute is null)
            return;

        foreach (var node in root.DescendantNodes())
        {
            if (node is not ClassDeclarationSyntax candidate || candidate.Parent is not TypeDeclarationSyntax)
                continue;
            if (candidate.AttributeLists.Count == 0 && !candidate.Modifiers.Any(SyntaxKind.PartialKeyword))
                continue;
            if (model.GetDeclaredSymbol(candidate) is not INamedTypeSymbol nestedSymbol)
                continue;
            if (GetMarker(nestedSymbol, attribute) is null)
                continue;

            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidTranslationUnit,
                candidate.Identifier.GetLocation(),
                candidate.Identifier.ValueText));
        }
    }

    private static AttributeData? GetMarker(ISymbol symbol, INamedTypeSymbol? attribute)
    {
        if (attribute is null)
            return null;
        foreach (var item in symbol.GetAttributes())
        {
            if (SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute))
                return item;
        }
        return null;
    }

    private static IEnumerable<MemberDeclarationSyntax> EnumerateTopLevelMembers(
        SyntaxNode root)
    {
        if (root is not CompilationUnitSyntax compilationUnit)
            yield break;

        foreach (var member in EnumerateMembers(compilationUnit.Members))
            yield return member;
    }

    private static IEnumerable<MemberDeclarationSyntax> EnumerateMembers(
        SyntaxList<MemberDeclarationSyntax> members)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                foreach (var nested in EnumerateMembers(namespaceDeclaration.Members))
                    yield return nested;
            }
            else
            {
                yield return member;
            }
        }
    }

    private static void ValidateRequestedOutputPath(
        AttributeData marker,
        ClassDeclarationSyntax candidate,
        ImmutableArray<Diagnostic>.Builder diagnostics,
        ref string? requestedOutputPath)
    {
        if (marker.ConstructorArguments.Length == 0)
            return;

        var argument = marker.ConstructorArguments[0];
        var path = argument.Value as string;
        var location = marker.ApplicationSyntaxReference?.GetSyntax().GetLocation() ??
            candidate.Identifier.GetLocation();
        if (argument.IsNull)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidOutputPath,
                location,
                "null"));
            return;
        }
        if (string.IsNullOrEmpty(path))
            return;
        if (!CudaOutputPath.TryNormalize(path, out var normalizedPath))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidOutputPath,
                location,
                path));
            return;
        }

        if (requestedOutputPath is null)
        {
            requestedOutputPath = normalizedPath;
        }
        else if (!StringComparer.OrdinalIgnoreCase.Equals(
            requestedOutputPath,
            normalizedPath))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ConflictingOutputPaths,
                location,
                normalizedPath,
                requestedOutputPath));
        }
    }

    private static void ValidateFileCompilationOptions(CudaFileCompilationOptions options)
    {
        ArgumentNullException.ThrowIfNull(options.MetadataReferencePaths, nameof(options));
        ArgumentNullException.ThrowIfNull(options.PreprocessorSymbols, nameof(options));
    }

    private static ResolvedReferences ResolveReferencePaths(CudaFileCompilationOptions options)
    {
        var defaultPaths = DefaultReferencePaths.Value;
        if (options.MetadataReferencePaths.Count == 0)
            return new ResolvedReferences(defaultPaths, [], UseDefaultReferenceKeyBytes: true);

        var defaultPathSet = DefaultReferencePathSet.Value;
        var seenExtra = new HashSet<string>(PathComparer);
        var extraPaths = ImmutableArray.CreateBuilder<string>();
        List<string>? cacheKeyPaths = null;

        foreach (var referencePath in options.MetadataReferencePaths)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(referencePath, nameof(options));
            var path = Path.GetFullPath(referencePath);
            if (!File.Exists(path))
                throw new FileNotFoundException("The metadata reference does not exist.", path);
            if (ProductAssemblyFileName is not null &&
                string.Equals(
                    Path.GetFileName(path),
                    ProductAssemblyFileName,
                    StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            if (!seenExtra.Add(path))
                continue;

            extraPaths.Add(path);
            if (!defaultPathSet.Contains(path))
            {
                cacheKeyPaths ??= [.. defaultPaths];
                cacheKeyPaths.Add(path);
            }
        }

        if (cacheKeyPaths is null)
            return new ResolvedReferences(defaultPaths, extraPaths.ToImmutable(), UseDefaultReferenceKeyBytes: true);
        return new ResolvedReferences(cacheKeyPaths, extraPaths.ToImmutable(), UseDefaultReferenceKeyBytes: false);
    }

    private static ImmutableArray<string> ComputeDefaultReferencePaths()
    {
        var paths = new Dictionary<string, string>(PathComparer);
        var runtimeDirectory = Path.GetDirectoryName(typeof(object).Assembly.Location)!;
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (string.Equals(Path.GetDirectoryName(path), runtimeDirectory, PathComparison))
                {
                    var fullPath = Path.GetFullPath(path);
                    paths[fullPath] = fullPath;
                }
            }
        }

        if (ProductAssemblyPath is not null)
            paths[ProductAssemblyPath] = ProductAssemblyPath;
        return paths.Values.ToImmutableArray();
    }

    private static HashSet<string> CreateDefaultReferencePathSet() =>
        new(DefaultReferencePaths.Value, PathComparer);

    private static byte[]? ComputeDefaultReferenceKeyBytes() =>
        CudaTranspilationCacheKey.TrySerializeReferencePaths(DefaultReferencePaths.Value, out var bytes)
            ? bytes
            : null;

    private static DefaultCompilationBundle CreateMinimalBundle()
    {
        var minimalPaths = ImmutableArray.CreateBuilder<string>();
        foreach (var path in DefaultReferencePaths.Value)
        {
            if ((ProductAssemblyPath is not null && PathComparer.Equals(path, ProductAssemblyPath)) ||
                MinimalCoreAssemblyNames.Contains(Path.GetFileNameWithoutExtension(path)))
            {
                minimalPaths.Add(path);
            }
        }

        return CreateCompilationBundle("minimal", minimalPaths.ToImmutable());
    }

    private static DefaultCompilationBundle CreateFullBundle() =>
        CreateCompilationBundle("full", DefaultReferencePaths.Value);

    private static DefaultCompilationBundle CreateCompilationBundle(
        string kind,
        ImmutableArray<string> referencePaths)
    {
        var references = ImmutableArray.CreateBuilder<MetadataReference>(referencePaths.Length);
        foreach (var path in referencePaths)
            references.Add(GetCachedReference(path));
        var baseCompilation = CSharpCompilation.Create(
            DefaultAssemblyName,
            syntaxTrees: null,
            references.MoveToImmutable(),
            DefaultRoslynOptions);
        return new DefaultCompilationBundle(
            kind,
            new HashSet<string>(referencePaths, PathComparer),
            baseCompilation);
    }

    private static MetadataReference GetCachedReference(string fullPath) =>
        GetCachedReference(fullPath, out _);

    private static MetadataReference GetCachedReference(string fullPath, out ReferenceFileKey fileKey)
    {
        if (ImmutableReferenceCache.TryGetValue(fullPath, out var immutableCached))
        {
            fileKey = new ReferenceFileKey(fullPath, Length: -1, LastWriteTimeUtcTicks: 0);
            return immutableCached;
        }

        fullPath = Path.GetFullPath(fullPath);
        if (ImmutableReferenceCache.TryGetValue(fullPath, out immutableCached))
        {
            fileKey = new ReferenceFileKey(fullPath, Length: -1, LastWriteTimeUtcTicks: 0);
            return immutableCached;
        }

        if (CudaTranspilationCacheKey.IsImmutableReferencePath(fullPath))
        {
            fileKey = new ReferenceFileKey(fullPath, Length: -1, LastWriteTimeUtcTicks: 0);
            return ImmutableReferenceCache.GetOrAdd(fullPath, CreateMetadataReferenceFromFile);
        }

        var info = new FileInfo(fullPath);
        if (!info.Exists)
            throw new FileNotFoundException("The metadata reference does not exist.", fullPath);

        fileKey = new ReferenceFileKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
        if (ReferenceCache.TryGetValue(fileKey, out var cached))
            return cached;

        var created = MetadataReference.CreateFromFile(fullPath);
        if (ReferenceCache.Count >= MaxCachedReferences)
            ReferenceCache.Clear();
        return ReferenceCache.GetOrAdd(fileKey, created);
    }

    private static MetadataReference CreateMetadataReferenceFromFile(string fullPath)
    {
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("The metadata reference does not exist.", fullPath);
        return MetadataReference.CreateFromFile(fullPath);
    }

    private sealed record DefaultCompilationBundle(
        string Kind,
        HashSet<string> ReferencePathSet,
        CSharpCompilation BaseCompilation);

    private readonly record struct ResolvedReferences(
        IReadOnlyList<string> CacheKeyReferencePaths,
        ImmutableArray<string> ExtraReferencePaths,
        bool UseDefaultReferenceKeyBytes);

    private readonly record struct ReferenceFileKey(
        string Path,
        long Length,
        long LastWriteTimeUtcTicks);

    private readonly record struct SyntaxTreeKey(
        string ContentSha256,
        string Path,
        string EncodingName,
        string ParseOptionsKey);

    private readonly record struct BaseCompilationKey(
        string BundleKind,
        string ReferencesKey);

    private sealed class BoundedCache<TKey, TValue>(int maxEntries)
        where TKey : notnull
    {
        private readonly Lock gate = new();
        private readonly Dictionary<TKey, LinkedListNode<CacheItem>> entries = [];
        private readonly LinkedList<CacheItem> lruOrder = new();

        public bool TryGet(TKey key, out TValue value)
        {
            lock (gate)
            {
                if (entries.TryGetValue(key, out var node))
                {
                    lruOrder.Remove(node);
                    lruOrder.AddFirst(node);
                    value = node.Value.Value;
                    return true;
                }
            }
            value = default!;
            return false;
        }

        public void Set(TKey key, TValue value)
        {
            lock (gate)
            {
                if (entries.TryGetValue(key, out var existing))
                {
                    existing.Value = new CacheItem(key, value);
                    lruOrder.Remove(existing);
                    lruOrder.AddFirst(existing);
                    return;
                }
                while (entries.Count >= maxEntries && lruOrder.Last is { } oldest)
                {
                    lruOrder.RemoveLast();
                    _ = entries.Remove(oldest.Value.Key);
                }
                var node = new LinkedListNode<CacheItem>(new CacheItem(key, value));
                lruOrder.AddFirst(node);
                entries[key] = node;
            }
        }

        private readonly record struct CacheItem(TKey Key, TValue Value);
    }

    private sealed record TranslationUnitSelection(
        List<ClassDeclarationSyntax> Units,
        List<TypeDeclarationSyntax> Structures,
        string? RequestedOutputPath);
}
