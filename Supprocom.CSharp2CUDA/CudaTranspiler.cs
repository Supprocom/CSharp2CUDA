using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA.FastPath;

namespace Supprocom.CSharp2CUDA;

public static class CudaTranspiler
{
    private const int MaxCachedReferences = 1024;
    private const int MaxCachedSyntaxTrees = 512;
    private const int MaxCachedBaseCompilations = 16;
    private const int ParallelParseThreshold = 4;
    private const int ParallelDiagnosticsThreshold = 4;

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
    private static readonly Lazy<bool> DefaultReferencesIncludeFunctions =
        new(ComputeDefaultReferencesIncludeFunctions, LazyThreadSafetyMode.ExecutionAndPublication);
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
        if (options.Specializations.Count == 0 &&
            FastPathTranspiler.TryInspectExtraReferencePaths(
                extraReferencePaths,
                DefaultReferencesIncludeFunctions.Value,
                out var hasFunctionsReference,
                out var externalPublicNamespaces) &&
            FastPathTranspiler.TryTranspileSources(
                sources,
                options,
                hasFunctionsReference,
                externalPublicNamespaces) is { } fastResult)
        {
            return (fastResult, ImmutableArray<SyntaxTree>.Empty);
        }

        var trees = ParseCachedSourceInputs(sources, parseOptions);
        var minimalCompilation = CreateCompilationFromBundle(
            MinimalBundle.Value,
            trees,
            extraReferencePaths);
        var result = TranspileUncached(
            minimalCompilation,
            options,
            precomputedCompilerDiagnostics: null,
            allowFastPath: false,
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
                precomputedCompilerDiagnostics: null,
                allowFastPath: false,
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
        foreach (var path in extraReferencePaths)
        {
            if (!bundle.ReferencePathSet.Contains(path))
                addedReferences.Add(GetCachedReference(path));
        }

        if (addedReferences.Count == 0)
            return bundle.BaseCompilation.AddSyntaxTrees(syntaxTrees);

        var baseCompilation = GetOrCreateExtendedBaseCompilation(
            bundle,
            addedReferences.ToImmutable());
        return baseCompilation.AddSyntaxTrees(syntaxTrees);
    }

    private static CSharpCompilation GetOrCreateExtendedBaseCompilation(
        DefaultCompilationBundle bundle,
        ImmutableArray<MetadataReference> addedReferences)
    {
        if (CudaTranspilationCacheKey.TryComputeReferencesKey(addedReferences, out var addedKey))
        {
            var key = new BaseCompilationKey(bundle.Kind, addedKey);
            if (BaseCompilationCache.TryGet(key, out var cached))
                return cached;
            var created = bundle.BaseCompilation.AddReferences(addedReferences);
            BaseCompilationCache.Set(key, created);
            return created;
        }
        return bundle.BaseCompilation.AddReferences(addedReferences);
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

        ImmutableArray<Diagnostic>? compilerDiagnostics = null;
        if (compilation.Options.SyntaxTreeOptionsProvider is not null)
        {
            if (options.Specializations.Count == 0 &&
                !compilation.Options.CheckOverflow &&
                FastPathTranspiler.TryTranspileCompilation(compilation, options) is { } fastResult)
            {
                return ReturnWithOptionalCache(compilation, options, fastResult);
            }

            var visibleDiagnostics = GetAllVisibleCompilerDiagnostics(compilation);
            if (!visibleDiagnostics.IsEmpty)
                return TranspileUncached(compilation, options, visibleDiagnostics);
            compilerDiagnostics = visibleDiagnostics;
        }

        return ReturnWithOptionalCache(compilation, options, precomputedResult: null, compilerDiagnostics);
    }

    private static CudaTranspilationResult ReturnWithOptionalCache(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaTranspilationResult? precomputedResult,
        ImmutableArray<Diagnostic>? compilerDiagnostics = null)
    {
        var cache = options.Cache ?? CudaTranspilationCache.Default;
        var cacheEnabled = cache.MaxMemoryEntries > 0 || cache.DiskCacheDirectory is not null;
        if (cacheEnabled &&
            CudaTranspilationCacheKey.TryCompute(compilation, options, out var cacheKey))
        {
            var result = cache.GetOrCompute(
                cacheKey,
                () => compilation.SyntaxTrees,
                () => (precomputedResult ?? TranspileUncached(compilation, options, compilerDiagnostics), compilation.SyntaxTrees),
                out var diskError);
            if (diskError is not null && cache.DiskCacheDirectory is { } diskDirectory)
                return AppendCacheWarning(result, diskDirectory, diskError);
            return result;
        }
        return precomputedResult ?? TranspileUncached(compilation, options, compilerDiagnostics);
    }

    internal static CudaTranspilationResult TranspileViaRoslynForTesting(
        CSharpCompilation compilation,
        CudaTranspilationOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(compilation);
        options ??= new CudaTranspilationOptions();
        ValidateOptions(options);
        return TranspileUncached(
            compilation,
            options,
            precomputedCompilerDiagnostics: null,
            allowFastPath: false,
            out _);
    }

    private static ImmutableArray<Diagnostic> GetVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        Dictionary<SyntaxTree, SemanticModel> semanticModels)
    {
        if (compilation.Options.SyntaxTreeOptionsProvider is not null ||
            compilation.Options.OutputKind is not OutputKind.DynamicallyLinkedLibrary and not OutputKind.NetModule)
        {
            return GetAllVisibleCompilerDiagnostics(compilation);
        }

        ImmutableArray<Diagnostic>.Builder? builder = null;
        if (AppendVisibleDiagnostics(compilation.GetParseDiagnostics(), ref builder))
            return builder is null ? [] : builder.ToImmutable();
        if (AppendVisibleDiagnostics(compilation.GetDeclarationDiagnostics(), ref builder))
            return builder is null ? [] : builder.ToImmutable();

        AppendMethodBodyDiagnostics(compilation, semanticModels, ref builder);
        return builder is null ? [] : builder.ToImmutable();
    }

    private static void AppendMethodBodyDiagnostics(
        CSharpCompilation compilation,
        Dictionary<SyntaxTree, SemanticModel> semanticModels,
        ref ImmutableArray<Diagnostic>.Builder? builder)
    {
        var syntaxTrees = compilation.SyntaxTrees;
        if (syntaxTrees.Length < ParallelDiagnosticsThreshold)
        {
            foreach (var tree in syntaxTrees)
            {
                var model = GetSemanticModel(compilation, semanticModels, tree);
                _ = AppendVisibleDiagnostics(model.GetMethodBodyDiagnostics(), ref builder);
            }
            return;
        }

        var models = new SemanticModel[syntaxTrees.Length];
        for (var i = 0; i < syntaxTrees.Length; i++)
            models[i] = GetSemanticModel(compilation, semanticModels, syntaxTrees[i]);

        var perTreeDiagnostics = new ImmutableArray<Diagnostic>[syntaxTrees.Length];
        _ = Parallel.For(0, syntaxTrees.Length, index =>
            perTreeDiagnostics[index] = models[index].GetMethodBodyDiagnostics());

        foreach (var treeDiagnostics in perTreeDiagnostics)
            _ = AppendVisibleDiagnostics(treeDiagnostics, ref builder);
    }

    private static bool AppendVisibleDiagnostics(
        ImmutableArray<Diagnostic> source,
        ref ImmutableArray<Diagnostic>.Builder? destination)
    {
        var hasError = false;
        foreach (var diagnostic in source)
        {
            if (diagnostic.Severity == DiagnosticSeverity.Hidden)
                continue;
            destination ??= ImmutableArray.CreateBuilder<Diagnostic>();
            destination.Add(diagnostic);
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                hasError = true;
        }
        return hasError;
    }

    private static ImmutableArray<Diagnostic> GetAllVisibleCompilerDiagnostics(CSharpCompilation compilation)
    {
        var all = compilation.GetDiagnostics();
        if (all.IsEmpty)
            return all;
        var builder = ImmutableArray.CreateBuilder<Diagnostic>(all.Length);
        foreach (var diagnostic in all)
        {
            if (diagnostic.Severity != DiagnosticSeverity.Hidden)
                builder.Add(diagnostic);
        }
        return builder.Count == all.Length ? all : builder.ToImmutable();
    }

    private static SemanticModel GetSemanticModel(
        CSharpCompilation compilation,
        Dictionary<SyntaxTree, SemanticModel> semanticModels,
        SyntaxTree tree)
    {
        if (!semanticModels.TryGetValue(tree, out var model))
        {
            model = compilation.GetSemanticModel(tree);
            semanticModels[tree] = model;
        }
        return model;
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
        ImmutableArray<Diagnostic>? precomputedCompilerDiagnostics = null) =>
        TranspileUncached(
            compilation,
            options,
            precomputedCompilerDiagnostics,
            allowFastPath: true,
            out _);

    private static CudaTranspilationResult TranspileUncached(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>? precomputedCompilerDiagnostics,
        bool allowFastPath,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        if (allowFastPath &&
            precomputedCompilerDiagnostics is null &&
            options.Specializations.Count == 0 &&
            !compilation.Options.CheckOverflow &&
            FastPathTranspiler.TryTranspileCompilation(compilation, options) is { } fastResult)
        {
            return fastResult;
        }

        var semanticModels = new Dictionary<SyntaxTree, SemanticModel>(compilation.SyntaxTrees.Length);
        var diagnostics = (precomputedCompilerDiagnostics ??
            GetVisibleCompilerDiagnostics(compilation, semanticModels)).ToBuilder();
        if (compilation.Options.CheckOverflow)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.CheckedOverflowCompilation,
                Location.None));
        }
        if (HasCompilerErrors(diagnostics, out hasMissingReferenceError))
            return new CudaTranspilationResult(string.Empty, diagnostics.ToImmutable());

        var attribute = compilation.GetTypeByMetadataName(TranspileAttributeName);
        var markedMethods = MarkedMethods.CudaMarkedMethodTranspiler.FindMarkedMethods(
            compilation,
            attribute,
            validateInvalidTargets: true,
            diagnostics);
        if (TryHandleMarkedMethods(compilation, markedMethods, attribute, options, semanticModels, diagnostics) is { } markedResult)
            return markedResult;
        var selection = FindTranslationUnits(
            compilation,
            attribute,
            options.TranspileAttributedClassesOnly,
            semanticModels,
            diagnostics);
        if (selection.Units.Count == 0)
            return EmptyUnitsResult(options, diagnostics);
        return EmitClassUnits(compilation, selection, options, diagnostics);
    }

    private static bool HasCompilerErrors(
        ImmutableArray<Diagnostic>.Builder diagnostics,
        out bool hasMissingReferenceError)
    {
        var hasError = false;
        hasMissingReferenceError = false;
        foreach (var diagnostic in diagnostics)
        {
            if (diagnostic.Severity != DiagnosticSeverity.Error)
                continue;
            hasError = true;
            if (IsMissingReferenceDiagnostic(diagnostic.Id))
                hasMissingReferenceError = true;
        }
        return hasError;
    }

    private static bool IsMissingReferenceDiagnostic(string diagnosticId) =>
        diagnosticId is "CS0012" or "CS0103" or "CS0234" or "CS0246" or "CS0518" or "CS0656" or "CS1061" or "CS1069" or "CS1705";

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
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var plan = CudaEmissionPlan.Create(compilation, selection.Units, selection.Structures, options, diagnostics);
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
        Dictionary<SyntaxTree, SemanticModel> semanticModels,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        if (markedMethods.Count == 0)
            return null;
        if (HasAttributedClass(compilation, attribute, semanticModels))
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
            diagnostics);
    }

    private static bool HasAttributedClass(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        Dictionary<SyntaxTree, SemanticModel> semanticModels)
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
                model ??= GetSemanticModel(compilation, semanticModels, tree);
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
        Dictionary<SyntaxTree, SemanticModel> semanticModels,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var units = new List<ClassDeclarationSyntax>();
        var structures = new List<TypeDeclarationSyntax>();
        string? requestedOutputPath = null;

        foreach (var tree in compilation.SyntaxTrees)
        {
            var root = tree.GetRoot();
            var model = GetSemanticModel(compilation, semanticModels, tree);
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

    private static bool ComputeDefaultReferencesIncludeFunctions() =>
        FastPathTranspiler.HasFunctionsReferenceInPaths(DefaultReferencePaths.Value);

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

    private static MetadataReference GetCachedReference(string fullPath)
    {
        if (ImmutableReferenceCache.TryGetValue(fullPath, out var immutableCached))
            return immutableCached;

        fullPath = Path.GetFullPath(fullPath);
        if (ImmutableReferenceCache.TryGetValue(fullPath, out immutableCached))
            return immutableCached;

        if (CudaTranspilationCacheKey.IsImmutableReferencePath(fullPath))
            return ImmutableReferenceCache.GetOrAdd(fullPath, CreateMetadataReferenceFromFile);

        var info = new FileInfo(fullPath);
        if (!info.Exists)
            throw new FileNotFoundException("The metadata reference does not exist.", fullPath);

        var key = new ReferenceFileKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
        if (ReferenceCache.TryGetValue(key, out var cached))
            return cached;

        var created = MetadataReference.CreateFromFile(fullPath);
        if (ReferenceCache.Count >= MaxCachedReferences)
            ReferenceCache.Clear();
        return ReferenceCache.GetOrAdd(key, created);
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
