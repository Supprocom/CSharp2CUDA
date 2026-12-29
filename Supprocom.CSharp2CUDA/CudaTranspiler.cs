using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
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
    private const int MaxCachedReferenceReuseCompilations = 8;
    private const int ParallelParseThreshold = 4;
    private const int ParallelReferenceLoadThreshold = 4;
    private const int ParallelMetadataPreloadThreshold = 8;
    private const int BundleMetadataPreloadThreshold = 8;
    private const int ReferenceReuseMinReferenceCount = 16;
    private const int PrunedReferenceMinCount = 40;
    private const int PrunedReferenceMinReduction = 20;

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
    private static readonly CompilationReferenceReuseCache ReferenceReuseCache = new(MaxCachedReferenceReuseCompilations);

    private static readonly string? RuntimeDirectory =
        string.IsNullOrWhiteSpace(typeof(object).Assembly.Location)
            ? null
            : Path.GetDirectoryName(Path.GetFullPath(typeof(object).Assembly.Location));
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
        "System.Threading",
        "System.Buffers",
        "System.Numerics",
        "Supprocom.CSharp2CUDA.Functions"
    };

    private static readonly HashSet<string> PrunedCoreAssemblyNames = new(
        MinimalCoreAssemblyNames,
        StringComparer.OrdinalIgnoreCase)
    {
        "System.Threading.Tasks",
        "System.Net.Http",
        "System.IO",
        "System.Console",
        "System.Runtime.Extensions",
        "System.Reflection",
        "netstandard",
        "mscorlib",
        "Supprocom.CSharp2CUDA"
    };

    private static readonly HashSet<string> PrunedAllowedUsingRoots = new(StringComparer.OrdinalIgnoreCase)
    {
        "System",
        "System.Buffers",
        "System.Collections",
        "System.Collections.Generic",
        "System.IO",
        "System.Linq",
        "System.Net.Http",
        "System.Numerics",
        "System.Reflection",
        "System.Runtime",
        "System.Runtime.CompilerServices",
        "System.Runtime.InteropServices",
        "System.Runtime.Versioning",
        "System.Threading",
        "System.Threading.Tasks",
        "Supprocom.CSharp2CUDA",
        "Supprocom.CSharp2CUDA.Functions"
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
    private static readonly Lazy<string> DefaultParseOptionsKey =
        new(
            static () => CudaTranspilationCacheKey.ComputeParseOptionsKey(DefaultParseOptions),
            LazyThreadSafetyMode.ExecutionAndPublication);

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

    internal const string TranspileAttributeName =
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
        options ??= new CudaTranspilationOptions();
        ValidateOptions(options);

        var cache = options.Cache ?? CudaTranspilationCache.Default;
        var cacheEnabled = cache.MaxMemoryEntries > 0 || cache.DiskCacheDirectory is not null;
        if (!cacheEnabled)
            return TranspileFilesUncached(paths, compilationOptions, options);

        var sources = ReadCachedSourceInputs(paths);
        return TranspileCachedSourceInputs(sources, compilationOptions, options, cache);
    }

    private static CudaTranspilationResult TranspileFilesUncached(
        List<string> paths,
        CudaFileCompilationOptions compilationOptions,
        CudaTranspilationOptions options)
    {
        var parseOptions = CreateParseOptions(compilationOptions);
        var extraReferencePaths = ResolveExtraReferencePathsOnly(compilationOptions);

        ImmutableArray<SyntaxTree> trees = [];
        if (!MinimalBundle.IsValueCreated)
        {
            Parallel.Invoke(
                () => trees = ReadAndParseUncachedFiles(paths, parseOptions),
                static () => _ = MinimalBundle.Value);
        }
        else
        {
            trees = ReadAndParseUncachedFiles(paths, parseOptions);
        }

        return TranspileBundleTrees(trees, extraReferencePaths, options);
    }

    private static ImmutableArray<SyntaxTree> ReadAndParseUncachedFiles(
        List<string> paths,
        CSharpParseOptions parseOptions)
    {
        if (paths.Count == 1)
            return [ReadAndParseUncachedFile(paths[0], parseOptions)];

        var parsed = new SyntaxTree[paths.Count];
        _ = Parallel.For(0, paths.Count, index =>
            parsed[index] = ReadAndParseUncachedFile(paths[index], parseOptions));
        return ImmutableCollectionsMarshal.AsImmutableArray(parsed);
    }

    private static SyntaxTree ReadAndParseUncachedFile(
        string path,
        CSharpParseOptions parseOptions)
    {
        using var stream = File.OpenRead(path);
        var text = SourceText.From(stream, encoding: null);
        return CSharpSyntaxTree.ParseText(text, parseOptions, path);
    }

    private static List<CudaTranspilationCacheKey.SourceInput> ReadCachedSourceInputs(List<string> paths)
    {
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
        return sources;
    }

    private static CudaTranspilationResult TranspileCachedSourceInputs(
        List<CudaTranspilationCacheKey.SourceInput> sources,
        CudaFileCompilationOptions compilationOptions,
        CudaTranspilationOptions options,
        CudaTranspilationCache cache)
    {
        var parseOptions = CreateParseOptions(compilationOptions);
        var resolvedReferences = ResolveReferencePaths(compilationOptions);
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

        return (TranspileBundleTrees(trees, extraReferencePaths, options), trees);
    }

    private static CudaTranspilationResult TranspileBundleTrees(
        ImmutableArray<SyntaxTree> trees,
        ImmutableArray<string> extraReferencePaths,
        CudaTranspilationOptions options)
    {
        var minimalCompilation = CreateCompilationFromBundle(
            MinimalBundle.Value,
            trees,
            extraReferencePaths);
        var result = TranspileUncached(
            minimalCompilation,
            options,
            precomputedAnalysis: null,
            allowReferenceReuse: false,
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
                allowReferenceReuse: false,
                out _);
        }
        return result;
    }

    private static ImmutableArray<SyntaxTree> ParseCachedSourceInputs(
        List<CudaTranspilationCacheKey.SourceInput> sources,
        CSharpParseOptions parseOptions)
    {
        var parseOptionsKey = ReferenceEquals(parseOptions, DefaultParseOptions)
            ? DefaultParseOptionsKey.Value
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

        var addedReferences = ImmutableArray.CreateBuilder<MetadataReference>(extraReferencePaths.Length);
        var addedReferenceKeys = ImmutableArray.CreateBuilder<ReferenceFileKey>(extraReferencePaths.Length);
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
            allowReferenceReuse: true,
            out _);

    private static CudaTranspilationResult TranspileUncached(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis? precomputedAnalysis,
        bool allowReferenceReuse,
        out bool hasMissingReferenceError)
    {
        if (precomputedAnalysis is not null)
            return TranspileWithPrecomputedAnalysis(compilation, options, precomputedAnalysis, out hasMissingReferenceError);

        var hasEarlyErrors = compilation.Options.CheckOverflow ||
            CudaCompilationAnalysis.HasParseErrors(compilation);
        if (!hasEarlyErrors &&
            allowReferenceReuse &&
            TryCreatePrunedCompilation(compilation, out var pruned))
        {
            var prunedPrepared = PrepareCompilationForReferenceReuse(pruned);
            var prunedResult = TranspilePrepared(
                prunedPrepared,
                options,
                hasEarlyErrors: false,
                out var prunedHasMissingReferenceError);
            if (!HasErrorOrUnusedUsingDiagnostic(prunedResult, prunedHasMissingReferenceError))
            {
                hasMissingReferenceError = false;
                return prunedResult;
            }
        }

        if (allowReferenceReuse)
            compilation = PrepareCompilationForReferenceReuse(compilation);

        return TranspilePrepared(compilation, options, hasEarlyErrors, out hasMissingReferenceError);
    }

    private static CudaTranspilationResult TranspilePrepared(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        bool hasEarlyErrors,
        out bool hasMissingReferenceError)
    {
        if (hasEarlyErrors)
        {
            var compilerDiagnostics = CudaCompilationAnalysis.GetVisibleCompilerDiagnostics(
                compilation,
                out _,
                out hasMissingReferenceError);
            return CreateEarlyErrorResult(compilerDiagnostics, compilation.Options.CheckOverflow);
        }

        if (compilation.SyntaxTrees.Length >= 8)
        {
            if (CudaCompilationAnalysis.TryAnalyzeSinglePass(compilation) is { } singlePassAnalysis)
            {
                return TranspileWithPrecomputedAnalysis(
                    singlePassAnalysis.Compilation,
                    options,
                    singlePassAnalysis,
                    out hasMissingReferenceError);
            }

            return TranspileSequentially(compilation, options, out hasMissingReferenceError);
        }

        return TranspileConcurrently(compilation, options, out hasMissingReferenceError);
    }

    private static CSharpCompilation CreatePipelineCompilation(CSharpCompilation compilation) =>
        compilation.Options.NullableContextOptions == NullableContextOptions.Disable
            ? compilation
            : compilation.WithOptions(
                compilation.Options.WithNullableContextOptions(NullableContextOptions.Disable));

    private static bool HasErrorOrUnusedUsingDiagnostic(
        CudaTranspilationResult result,
        bool hasMissingReferenceError)
    {
        if (hasMissingReferenceError)
            return true;

        foreach (var diagnostic in result.Diagnostics)
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error ||
                diagnostic.Id is "CS8019" or "CS8933")
            {
                return true;
            }
        }

        return false;
    }

    private static bool TryCreatePrunedCompilation(
        CSharpCompilation compilation,
        out CSharpCompilation pruned)
    {
        pruned = null!;
        var externalReferences = compilation.ExternalReferences;
        if (RuntimeDirectory is null ||
            externalReferences.Length < PrunedReferenceMinCount ||
            compilation.SyntaxTrees.IsEmpty ||
            compilation.ScriptCompilationInfo is not null ||
            compilation.Options.OutputKind != OutputKind.DynamicallyLinkedLibrary ||
            !compilation.Options.Usings.IsEmpty ||
            !HasOnlyRegularSyntaxTrees(compilation.SyntaxTrees))
        {
            return false;
        }

        if (!TryFilterReferencesForPruning(externalReferences, out var keptReferences))
            return false;

        if (!AreUsingsCompatibleWithPrunedReferences(compilation.SyntaxTrees))
            return false;

        pruned = CSharpCompilation.Create(
            compilation.AssemblyName,
            compilation.SyntaxTrees,
            keptReferences,
            compilation.Options);
        return true;
    }

    private static bool TryFilterReferencesForPruning(
        ImmutableArray<MetadataReference> externalReferences,
        out ImmutableArray<MetadataReference> keptReferences)
    {
        keptReferences = [];
        var kept = ImmutableArray.CreateBuilder<MetadataReference>(PrunedCoreAssemblyNames.Count + 8);
        foreach (var reference in externalReferences)
        {
            if (reference is not PortableExecutableReference pe ||
                !pe.Properties.Aliases.IsEmpty ||
                pe.Properties.EmbedInteropTypes)
            {
                return false;
            }

            if (TryGetRuntimeAssemblyName(pe, out var assemblyName))
            {
                if (PrunedCoreAssemblyNames.Contains(assemblyName))
                    kept.Add(ReuseCachedExecutableReference(pe));
                continue;
            }

            kept.Add(ReuseCachedExecutableReference(pe));
        }

        if (externalReferences.Length - kept.Count < PrunedReferenceMinReduction)
            return false;

        keptReferences = kept.Count == kept.Capacity ? kept.MoveToImmutable() : kept.ToImmutable();
        return true;
    }

    private static MetadataReference ReuseCachedExecutableReference(PortableExecutableReference reference)
    {
        if (reference.Properties.Kind != MetadataImageKind.Assembly ||
            string.IsNullOrEmpty(reference.FilePath))
        {
            return reference;
        }

        var fullPath = Path.GetFullPath(reference.FilePath);
        if (ImmutableReferenceCache.TryGetValue(fullPath, out var immutableCached))
            return immutableCached;

        if (IsImmutableRuntimeOrProductPath(fullPath))
        {
            if (File.Exists(fullPath))
                return ImmutableReferenceCache.GetOrAdd(fullPath, CreateTrustedMetadataReferenceFromFile);
            return reference;
        }

        var info = new FileInfo(fullPath);
        if (!info.Exists)
            return reference;

        var fileKey = new ReferenceFileKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
        if (ReferenceCache.TryGetValue(fileKey, out var cached))
            return cached;

        if (ReferenceCache.Count >= MaxCachedReferences)
            ReferenceCache.Clear();
        return ReferenceCache.GetOrAdd(fileKey, static key => MetadataReference.CreateFromFile(key.Path));
    }

    private static bool TryGetRuntimeAssemblyName(
        PortableExecutableReference reference,
        out string assemblyName)
    {
        var filePath = reference.FilePath;
        if (RuntimeDirectory is null || string.IsNullOrEmpty(filePath))
        {
            assemblyName = string.Empty;
            return false;
        }

        var directory = Path.GetDirectoryName(Path.GetFullPath(filePath));
        if (string.IsNullOrEmpty(directory) || !PathComparer.Equals(directory, RuntimeDirectory))
        {
            assemblyName = string.Empty;
            return false;
        }

        assemblyName = Path.GetFileNameWithoutExtension(filePath);
        return true;
    }

    private static bool AreUsingsCompatibleWithPrunedReferences(ImmutableArray<SyntaxTree> syntaxTrees)
    {
        DeclaredSymbols? declared = null;
        foreach (var tree in syntaxTrees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax compilationUnit)
                return false;
            if (!AreCompilationUnitUsingsCompatible(compilationUnit, syntaxTrees, ref declared))
                return false;
        }

        return true;
    }

    private static DeclaredSymbols CollectDeclaredSymbols(ImmutableArray<SyntaxTree> syntaxTrees)
    {
        var declared = new DeclaredSymbols();
        foreach (var tree in syntaxTrees)
        {
            if (tree.GetRoot() is CompilationUnitSyntax compilationUnit)
                CollectDeclaredMembers(compilationUnit.Members, enclosingContainer: null, declared);
        }

        return declared;
    }

    private static void CollectDeclaredMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        string? enclosingContainer,
        DeclaredSymbols declared)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                if (!TryNormalizeName(namespaceDeclaration.Name, out var segment, out _))
                    continue;
                var fullNamespace = string.IsNullOrEmpty(enclosingContainer)
                    ? segment
                    : $"{enclosingContainer}.{segment}";
                RecordDeclaredNamespace(fullNamespace, declared);
                CollectDeclaredMembers(namespaceDeclaration.Members, fullNamespace, declared);
                continue;
            }

            if (member is BaseTypeDeclarationSyntax typeDeclaration)
            {
                var typeName = typeDeclaration.Identifier.ValueText;
                if (string.IsNullOrEmpty(typeName))
                    continue;
                var fullTypeName = string.IsNullOrEmpty(enclosingContainer)
                    ? typeName
                    : $"{enclosingContainer}.{typeName}";
                _ = declared.Types.Add(fullTypeName);
                if (typeDeclaration is TypeDeclarationSyntax containerType && containerType.Members.Count > 0)
                    CollectDeclaredMembers(containerType.Members, fullTypeName, declared);
            }
        }
    }

    private static void RecordDeclaredNamespace(string fullNamespace, DeclaredSymbols declared)
    {
        _ = declared.Namespaces.Add(fullNamespace);
        _ = declared.NamespacePrefixes.Add(fullNamespace);
        var dotIndex = fullNamespace.LastIndexOf('.');
        while (dotIndex > 0)
        {
            _ = declared.NamespacePrefixes.Add(fullNamespace[..dotIndex]);
            dotIndex = fullNamespace.LastIndexOf('.', dotIndex - 1);
        }
    }

    private static bool AreCompilationUnitUsingsCompatible(
        CompilationUnitSyntax compilationUnit,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ref DeclaredSymbols? declared)
    {
        if (compilationUnit.Externs.Count > 0)
            return false;

        foreach (var usingDirective in compilationUnit.Usings)
        {
            if (!IsUsingDirectiveCompatible(usingDirective, enclosingNamespace: null, syntaxTrees, ref declared))
                return false;
        }

        return AreNamespaceMembersUsingsCompatible(
            compilationUnit.Members,
            enclosingNamespace: null,
            syntaxTrees,
            ref declared);
    }

    private static bool AreNamespaceMembersUsingsCompatible(
        SyntaxList<MemberDeclarationSyntax> members,
        string? enclosingNamespace,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ref DeclaredSymbols? declared)
    {
        foreach (var member in members)
        {
            if (member is not BaseNamespaceDeclarationSyntax namespaceDeclaration)
                continue;

            if (namespaceDeclaration.Externs.Count > 0 ||
                !TryNormalizeName(namespaceDeclaration.Name, out var segment, out _))
            {
                return false;
            }

            var fullNamespace = string.IsNullOrEmpty(enclosingNamespace)
                ? segment
                : $"{enclosingNamespace}.{segment}";
            foreach (var usingDirective in namespaceDeclaration.Usings)
            {
                if (!IsUsingDirectiveCompatible(usingDirective, fullNamespace, syntaxTrees, ref declared))
                    return false;
            }

            if (!AreNamespaceMembersUsingsCompatible(namespaceDeclaration.Members, fullNamespace, syntaxTrees, ref declared))
                return false;
        }

        return true;
    }

    private static bool IsUsingDirectiveCompatible(
        UsingDirectiveSyntax usingDirective,
        string? enclosingNamespace,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ref DeclaredSymbols? declared)
    {
        if (usingDirective.Name is null ||
            !TryNormalizeName(usingDirective.Name, out var targetName, out var isGlobalQualified))
        {
            return false;
        }

        if (usingDirective.StaticKeyword.RawKind == (int)SyntaxKind.StaticKeyword)
        {
            return IsAllowedStaticUsingTarget(
                targetName,
                enclosingNamespace,
                isGlobalQualified,
                syntaxTrees,
                ref declared);
        }

        return IsAllowedRegularUsingTarget(
            targetName,
            enclosingNamespace,
            isGlobalQualified,
            isAlias: usingDirective.Alias is not null,
            syntaxTrees,
            ref declared);
    }

    private static bool IsAllowedStaticUsingTarget(
        string targetName,
        string? enclosingNamespace,
        bool isGlobalQualified,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ref DeclaredSymbols? declared)
    {
        if (IsExactOrChildOf(targetName, "System.Math") ||
            IsExactOrChildOf(targetName, "System.MathF") ||
            targetName.StartsWith("Supprocom.CSharp2CUDA.", StringComparison.Ordinal))
        {
            return true;
        }

        declared ??= CollectDeclaredSymbols(syntaxTrees);
        if (MatchesDeclaredStaticTarget(targetName, declared))
            return true;

        if (isGlobalQualified || string.IsNullOrEmpty(enclosingNamespace))
            return false;

        return MatchesRelativeTarget(enclosingNamespace, targetName, isStatic: true, isAlias: false, declared);
    }

    private static bool IsAllowedRegularUsingTarget(
        string targetName,
        string? enclosingNamespace,
        bool isGlobalQualified,
        bool isAlias,
        ImmutableArray<SyntaxTree> syntaxTrees,
        ref DeclaredSymbols? declared)
    {
        if (PrunedAllowedUsingRoots.Contains(targetName) ||
            targetName.StartsWith("Supprocom.CSharp2CUDA.", StringComparison.Ordinal))
        {
            return true;
        }

        declared ??= CollectDeclaredSymbols(syntaxTrees);
        if (MatchesDeclaredNamespaceHierarchy(targetName, declared) ||
            (isAlias && declared.Types.Contains(targetName)))
        {
            return true;
        }

        if (isGlobalQualified || string.IsNullOrEmpty(enclosingNamespace))
            return false;

        return MatchesRelativeTarget(enclosingNamespace, targetName, isStatic: false, isAlias, declared);
    }

    private static bool MatchesRelativeTarget(
        string enclosingNamespace,
        string targetName,
        bool isStatic,
        bool isAlias,
        DeclaredSymbols declared)
    {
        var prefix = enclosingNamespace;
        while (true)
        {
            var qualified = $"{prefix}.{targetName}";
            if (isStatic
                ? MatchesDeclaredStaticTarget(qualified, declared)
                : MatchesDeclaredNamespaceHierarchy(qualified, declared) ||
                  (isAlias && declared.Types.Contains(qualified)))
            {
                return true;
            }

            var dotIndex = prefix.LastIndexOf('.');
            if (dotIndex <= 0)
                return false;
            prefix = prefix[..dotIndex];
        }
    }

    private static bool MatchesDeclaredStaticTarget(string candidate, DeclaredSymbols declared) =>
        declared.Types.Contains(candidate) ||
        declared.Namespaces.Contains(candidate) ||
        HasDeclaredNamespacePrefix(candidate, declared.Namespaces);

    private static bool MatchesDeclaredNamespaceHierarchy(string candidate, DeclaredSymbols declared) =>
        declared.NamespacePrefixes.Contains(candidate) ||
        HasDeclaredNamespacePrefix(candidate, declared.Namespaces);

    private static bool HasDeclaredNamespacePrefix(string candidate, HashSet<string> declaredNamespaces)
    {
        if (declaredNamespaces.Count == 0)
            return false;

        var dotIndex = candidate.LastIndexOf('.');
        while (dotIndex > 0)
        {
            if (declaredNamespaces.Contains(candidate[..dotIndex]))
                return true;
            dotIndex = candidate.LastIndexOf('.', dotIndex - 1);
        }

        return false;
    }

    private static bool IsExactOrChildOf(string value, string root) =>
        string.Equals(value, root, StringComparison.Ordinal) ||
        (value.Length > root.Length &&
         value[root.Length] == '.' &&
         value.StartsWith(root, StringComparison.Ordinal));

    private static bool TryNormalizeName(
        NameSyntax name,
        out string normalized,
        out bool isGlobalQualified)
    {
        isGlobalQualified = false;
        switch (name)
        {
            case IdentifierNameSyntax identifier:
                normalized = identifier.Identifier.ValueText;
                return normalized.Length > 0;
            case AliasQualifiedNameSyntax aliasQualified:
                if (!string.Equals(aliasQualified.Alias.Identifier.ValueText, "global", StringComparison.Ordinal))
                {
                    normalized = string.Empty;
                    return false;
                }

                isGlobalQualified = true;
                return TryNormalizeName(aliasQualified.Name, out normalized, out _);
            case QualifiedNameSyntax qualified:
                var builder = new StringBuilder();
                if (!TryAppendNormalizedName(qualified, builder, out isGlobalQualified))
                {
                    normalized = string.Empty;
                    return false;
                }

                normalized = builder.ToString();
                return normalized.Length > 0;
            default:
                normalized = string.Empty;
                return false;
        }
    }

    private static bool TryAppendNormalizedName(
        NameSyntax name,
        StringBuilder builder,
        out bool isGlobalQualified)
    {
        isGlobalQualified = false;
        switch (name)
        {
            case IdentifierNameSyntax identifier:
                if (identifier.Identifier.ValueText.Length == 0)
                    return false;
                _ = builder.Append(identifier.Identifier.ValueText);
                return true;
            case AliasQualifiedNameSyntax aliasQualified:
                if (builder.Length != 0 ||
                    !string.Equals(aliasQualified.Alias.Identifier.ValueText, "global", StringComparison.Ordinal))
                {
                    return false;
                }

                isGlobalQualified = true;
                return TryAppendNormalizedName(aliasQualified.Name, builder, out _);
            case QualifiedNameSyntax qualified:
                if (!TryAppendNormalizedName(qualified.Left, builder, out isGlobalQualified))
                    return false;
                _ = builder.Append('.');
                return TryAppendNormalizedName(qualified.Right, builder, out _);
            default:
                return false;
        }
    }

    private static CSharpCompilation PrepareCompilationForReferenceReuse(CSharpCompilation compilation)
    {
        var externalReferences = compilation.ExternalReferences;
        if (externalReferences.Length < ReferenceReuseMinReferenceCount ||
            compilation.ScriptCompilationInfo is not null ||
            !HasOnlyRegularSyntaxTrees(compilation.SyntaxTrees))
        {
            return compilation;
        }

        var options = compilation.Options;
        var fingerprint = CompilationReferenceReuseCache.ComputeFingerprint(externalReferences, options);
        if (ReferenceReuseCache.TryGet(externalReferences, options, fingerprint, out var cachedBase))
            return ApplyCompilationShape(cachedBase, compilation);

        PreloadExecutableMetadata(externalReferences);
        var baseCompilation = CSharpCompilation.Create(
            compilation.AssemblyName,
            syntaxTrees: null,
            externalReferences,
            options);
        _ = baseCompilation.Assembly;
        var storedBase = ReferenceReuseCache.GetOrAdd(externalReferences, options, fingerprint, baseCompilation);
        return ApplyCompilationShape(storedBase, compilation);
    }

    private static CSharpCompilation ApplyCompilationShape(
        CSharpCompilation baseCompilation,
        CSharpCompilation compilation)
    {
        var reusableBase = string.Equals(baseCompilation.AssemblyName, compilation.AssemblyName, StringComparison.Ordinal)
            ? baseCompilation
            : baseCompilation.WithAssemblyName(compilation.AssemblyName);
        return compilation.SyntaxTrees.IsEmpty
            ? reusableBase
            : reusableBase.AddSyntaxTrees(compilation.SyntaxTrees);
    }

    private static bool HasOnlyRegularSyntaxTrees(ImmutableArray<SyntaxTree> syntaxTrees)
    {
        foreach (var tree in syntaxTrees)
        {
            if (tree.Options.Kind != SourceCodeKind.Regular)
                return false;
        }
        return true;
    }

    private static void PreloadExecutableMetadata(
        ImmutableArray<MetadataReference> references,
        int minReferenceCount = ParallelMetadataPreloadThreshold)
    {
        if (references.Length < minReferenceCount || Environment.ProcessorCount <= 1)
            return;

        _ = Parallel.For(0, references.Length, index =>
            TryPreloadExecutableMetadata(references[index]));
    }

    private static void TryPreloadExecutableMetadata(MetadataReference reference)
    {
        if (reference is not PortableExecutableReference pe)
            return;

        try
        {
            _ = pe.GetMetadata();
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
        catch (BadImageFormatException)
        {
        }
        catch (NotSupportedException)
        {
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private static CudaTranspilationResult TranspileSequentially(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        out bool hasMissingReferenceError)
    {
        var visibleCompilerDiagnostics = CudaCompilationAnalysis.GetVisibleCompilerDiagnostics(
            compilation,
            out var hasCompilerErrors,
            out hasMissingReferenceError);
        if (hasCompilerErrors)
            return new CudaTranspilationResult(string.Empty, visibleCompilerDiagnostics);

        var pipelineCompilation = CreatePipelineCompilation(compilation);
        var modelAnalysis = CudaCompilationAnalysis.CreateForModels(pipelineCompilation);
        var c2cDiagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var transpilerResult = RunTranspilationPipeline(
            pipelineCompilation,
            options,
            modelAnalysis,
            c2cDiagnostics);
        return MergeCompilerDiagnostics(visibleCompilerDiagnostics, transpilerResult);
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
        if (CudaCompilationAnalysis.TryPrepareChunkedDiagnostics(compilation, out var diagPlan))
        {
            return TranspileWithFlatChunkedDiagnostics(
                compilation,
                options,
                diagPlan,
                out hasMissingReferenceError);
        }

        return TranspileWithParallelInvoke(compilation, options, out hasMissingReferenceError);
    }

    private static CudaTranspilationResult TranspileWithParallelInvoke(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        var pipelineCompilation = CreatePipelineCompilation(compilation);
        var modelAnalysis = CudaCompilationAnalysis.CreateForModels(pipelineCompilation);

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
                        pipelineCompilation,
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

    private static CudaTranspilationResult TranspileWithFlatChunkedDiagnostics(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis.ChunkedDiagnosticsPlan diagPlan,
        out bool hasMissingReferenceError)
    {
        var pipelineCompilation = CreatePipelineCompilation(compilation);
        var modelAnalysis = CudaCompilationAnalysis.CreateForModels(pipelineCompilation);
        var c2cDiagnostics = ImmutableArray.CreateBuilder<Diagnostic>();

        INamedTypeSymbol? attribute;
        List<MethodDeclarationSyntax> markedMethods;
        try
        {
            attribute = modelAnalysis.Catalog.TranspileToCUDAAttributeType;
            markedMethods = MarkedMethods.CudaMarkedMethodTranspiler.FindMarkedMethods(
                pipelineCompilation,
                attribute,
                validateInvalidTargets: true,
                c2cDiagnostics,
                compilationAnalysis: modelAnalysis);
        }
#pragma warning disable CA1031 // Speculative transpilation runs before Roslyn diagnostics finish; errors are discarded when compiler errors exist and rethrown otherwise.
        catch (Exception)
        {
            if (TryCompleteCompilerErrors(diagPlan, out var errorResult, out hasMissingReferenceError))
                return errorResult;
            throw;
        }
#pragma warning restore CA1031

        if (markedMethods.Count > 0)
        {
            return TranspileMarkedMethodsWithChunkedDiagnostics(
                markedMethods,
                attribute,
                options,
                modelAnalysis,
                c2cDiagnostics,
                diagPlan,
                out hasMissingReferenceError);
        }

        return TranspileClassUnitsWithChunkedDiagnostics(
            attribute,
            options,
            modelAnalysis,
            c2cDiagnostics,
            diagPlan,
            out hasMissingReferenceError);
    }

    private static CudaTranspilationResult TranspileMarkedMethodsWithChunkedDiagnostics(
        List<MethodDeclarationSyntax> markedMethods,
        INamedTypeSymbol? attribute,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis modelAnalysis,
        ImmutableArray<Diagnostic>.Builder c2cDiagnostics,
        CudaCompilationAnalysis.ChunkedDiagnosticsPlan diagPlan,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        var pipelineCompilation = modelAnalysis.Compilation;
        CudaTranspilationResult? markedResult = null;
        Exception? markedException = null;

        Parallel.Invoke(
            diagPlan.ExecuteAll,
            () =>
            {
                try
                {
                    markedResult = TryHandleMarkedMethods(
                        pipelineCompilation,
                        markedMethods,
                        attribute,
                        options,
                        modelAnalysis,
                        c2cDiagnostics);
                }
#pragma warning disable CA1031 // Speculative transpilation runs concurrently with Roslyn diagnostics; errors are discarded when compiler errors exist and rethrown otherwise.
                catch (Exception ex)
                {
                    markedException = ex;
                }
#pragma warning restore CA1031
            });

        var visible = diagPlan.Complete(out var hasCompilerErrors, out var compilerMissingRef);
        if (hasCompilerErrors)
        {
            hasMissingReferenceError = compilerMissingRef;
            return new CudaTranspilationResult(string.Empty, visible);
        }

        if (Volatile.Read(ref markedException) is { } capturedException)
            ExceptionDispatchInfo.Capture(capturedException).Throw();

        if (Volatile.Read(ref markedResult) is { } resolvedMarkedResult)
            return MergeCompilerDiagnostics(visible, resolvedMarkedResult);

        var fallbackResult = RunClassUnitsPipeline(
            pipelineCompilation,
            attribute,
            options,
            modelAnalysis,
            c2cDiagnostics);
        return MergeCompilerDiagnostics(visible, fallbackResult);
    }

    private static CudaTranspilationResult TranspileClassUnitsWithChunkedDiagnostics(
        INamedTypeSymbol? attribute,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis modelAnalysis,
        ImmutableArray<Diagnostic>.Builder c2cDiagnostics,
        CudaCompilationAnalysis.ChunkedDiagnosticsPlan diagPlan,
        out bool hasMissingReferenceError)
    {
        hasMissingReferenceError = false;
        var pipelineCompilation = modelAnalysis.Compilation;
        TranslationUnitSelection selection;
        CudaEmissionPlan? plan = null;
        try
        {
            selection = FindTranslationUnits(
                pipelineCompilation,
                attribute,
                options.TranspileAttributedClassesOnly,
                modelAnalysis,
                c2cDiagnostics);
            if (selection.Units.Count > 0)
            {
                plan = CudaEmissionPlan.Create(
                    pipelineCompilation,
                    selection.Units,
                    selection.Structures,
                    options,
                    c2cDiagnostics,
                    compilationAnalysis: modelAnalysis,
                    chunkedDiagnostics: diagPlan);
            }
        }
#pragma warning disable CA1031 // Speculative transpilation runs before Roslyn diagnostics finish; errors are discarded when compiler errors exist and rethrown otherwise.
        catch (Exception)
        {
            if (TryCompleteCompilerErrors(diagPlan, out var errorResult, out hasMissingReferenceError))
                return errorResult;
            throw;
        }
#pragma warning restore CA1031

        if (plan is null)
            diagPlan.ExecuteAll();

        var visible = diagPlan.Complete(out var hasCompilerErrors, out var compilerMissingRef);
        if (hasCompilerErrors)
        {
            hasMissingReferenceError = compilerMissingRef;
            return new CudaTranspilationResult(string.Empty, visible);
        }

        var result = plan is null
            ? EmptyUnitsResult(options, c2cDiagnostics)
            : EmitPlannedClassUnits(plan, selection, options, c2cDiagnostics);
        return MergeCompilerDiagnostics(visible, result);
    }

    private static bool TryCompleteCompilerErrors(
        CudaCompilationAnalysis.ChunkedDiagnosticsPlan diagPlan,
        out CudaTranspilationResult errorResult,
        out bool hasMissingReferenceError)
    {
        diagPlan.ExecuteAll();
        var visible = diagPlan.Complete(out var hasCompilerErrors, out var compilerMissingRef);
        if (hasCompilerErrors)
        {
            hasMissingReferenceError = compilerMissingRef;
            errorResult = new CudaTranspilationResult(string.Empty, visible);
            return true;
        }

        hasMissingReferenceError = false;
        errorResult = null!;
        return false;
    }

    private static CudaTranspilationResult RunTranspilationPipeline(
        CSharpCompilation compilation,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis analysis,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        var attribute = analysis.Catalog.TranspileToCUDAAttributeType;
        var markedMethods = MarkedMethods.CudaMarkedMethodTranspiler.FindMarkedMethods(
            compilation,
            attribute,
            validateInvalidTargets: true,
            diagnostics,
            compilationAnalysis: analysis);
        if (TryHandleMarkedMethods(compilation, markedMethods, attribute, options, analysis, diagnostics) is { } markedResult)
            return markedResult;
        return RunClassUnitsPipeline(compilation, attribute, options, analysis, diagnostics);
    }

    private static CudaTranspilationResult RunClassUnitsPipeline(
        CSharpCompilation compilation,
        INamedTypeSymbol? attribute,
        CudaTranspilationOptions options,
        CudaCompilationAnalysis analysis,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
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
        return EmitPlannedClassUnits(plan, selection, options, diagnostics);
    }

    private static CudaTranspilationResult EmitPlannedClassUnits(
        CudaEmissionPlan plan,
        TranslationUnitSelection selection,
        CudaTranspilationOptions options,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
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
            if (tree.GetRoot() is not CompilationUnitSyntax compilationUnit)
                continue;
            SemanticModel? model = null;
            if (HasAttributedClassInMembers(compilationUnit.Members, tree, attribute, analysis, ref model))
                return true;
        }
        return false;
    }

    private static bool HasAttributedClassInMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        SyntaxTree tree,
        INamedTypeSymbol attribute,
        CudaCompilationAnalysis analysis,
        ref SemanticModel? model)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                if (HasAttributedClassInMembers(namespaceDeclaration.Members, tree, attribute, analysis, ref model))
                    return true;
                continue;
            }

            if (member is not TypeDeclarationSyntax typeDeclaration)
                continue;

            if (typeDeclaration is ClassDeclarationSyntax { AttributeLists.Count: > 0 } candidate)
            {
                model ??= analysis.GetSemanticModel(tree);
                if (model.GetDeclaredSymbol(candidate) is ISymbol symbol &&
                    GetMarker(symbol, attribute) is not null)
                {
                    return true;
                }
            }

            if (typeDeclaration.Members.Count > 0 &&
                HasAttributedClassInMembers(typeDeclaration.Members, tree, attribute, analysis, ref model))
            {
                return true;
            }
        }
        return false;
    }

    internal static bool HasAttributedTranslationUnit(CSharpCompilation compilation)
    {
        var attribute = new CudaSymbolCatalog(compilation).TranspileToCUDAAttributeType;
        if (attribute is null)
            return false;

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax compilationUnit)
                continue;
            SemanticModel? model = null;
            if (HasAttributedTranslationUnitInMembers(compilationUnit.Members, tree, compilation, attribute, ref model))
                return true;
        }

        return false;
    }

    private static bool HasAttributedTranslationUnitInMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        SyntaxTree tree,
        CSharpCompilation compilation,
        INamedTypeSymbol attribute,
        ref SemanticModel? model)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax ns)
            {
                if (HasAttributedTranslationUnitInMembers(ns.Members, tree, compilation, attribute, ref model))
                    return true;
                continue;
            }
            if (member is TypeDeclarationSyntax typeDecl)
            {
                if (typeDecl.AttributeLists.Count > 0 && HasMarker(typeDecl, tree, compilation, attribute, ref model))
                    return true;
                if (typeDecl.Members.Count > 0 &&
                    HasAttributedTranslationUnitInMembers(typeDecl.Members, tree, compilation, attribute, ref model))
                {
                    return true;
                }
                continue;
            }
            if (member is MethodDeclarationSyntax { AttributeLists.Count: > 0 } method &&
                HasMarker(method, tree, compilation, attribute, ref model))
            {
                return true;
            }
        }
        return false;
    }

    private static bool HasMarker(
        MemberDeclarationSyntax member,
        SyntaxTree tree,
        CSharpCompilation compilation,
        INamedTypeSymbol attribute,
        ref SemanticModel? model)
    {
        model ??= compilation.GetSemanticModel(tree);
        return model.GetDeclaredSymbol(member) is ISymbol symbol &&
            GetMarker(symbol, attribute) is not null;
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
        SyntaxTree tree,
        ref TranslationUnitScanState state)
    {
        if (!state.AttributedClassesOnly && member is not InterfaceDeclarationSyntax)
        {
            state.Diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedSyntax,
                member.GetLocation(),
                member.Kind().ToString()));
            return;
        }

        if (state.Attribute is null ||
            (member.AttributeLists.Count == 0 && !IsPartialTypeDeclaration(member)))
        {
            return;
        }

        var model = state.CurrentModel ??= state.Analysis.GetSemanticModel(tree);
        var declaredSymbol = model.GetDeclaredSymbol(member);
        if (declaredSymbol is not null && GetMarker(declaredSymbol, state.Attribute) is not null)
        {
            state.Diagnostics.Add(Diagnostic.Create(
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
        var state = new TranslationUnitScanState(
            analysis,
            attribute,
            attributedClassesOnly,
            units,
            structures,
            diagnostics);

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax compilationUnit)
                continue;
            state.CurrentModel = null;
            if (attributedClassesOnly && attribute is not null)
            {
                ValidateNestedTranslationUnitMarkers(
                    compilationUnit.Members,
                    insideType: false,
                    tree,
                    ref state);
            }

            CollectTopLevelMembers(compilationUnit.Members, tree, ref state);
        }

        return new TranslationUnitSelection(units, structures, state.RequestedOutputPath);
    }

    private static void CollectTopLevelMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        SyntaxTree tree,
        ref TranslationUnitScanState state)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                CollectTopLevelMembers(namespaceDeclaration.Members, tree, ref state);
                continue;
            }

            if (!state.AttributedClassesOnly && TryGetStructDeclaration(member, out var structure))
            {
                state.Structures.Add(structure);
                continue;
            }

            if (member is not ClassDeclarationSyntax candidate)
            {
                ReportNonClassMember(member, tree, ref state);
                continue;
            }

            TrySelectClassUnit(candidate, tree, ref state);
        }
    }

    private static void TrySelectClassUnit(
        ClassDeclarationSyntax candidate,
        SyntaxTree tree,
        ref TranslationUnitScanState state)
    {
        if (!state.AttributedClassesOnly)
        {
            state.Units.Add(candidate);
            return;
        }

        if (state.Attribute is null ||
            (candidate.AttributeLists.Count == 0 &&
             !candidate.Modifiers.Any(SyntaxKind.PartialKeyword)))
        {
            return;
        }

        var model = state.CurrentModel ??= state.Analysis.GetSemanticModel(tree);
        if (model.GetDeclaredSymbol(candidate) is not INamedTypeSymbol symbol)
            return;

        var marker = GetMarker(symbol, state.Attribute);
        if (marker is null)
            return;
        state.Units.Add(candidate);
        var requestedOutputPath = state.RequestedOutputPath;
        ValidateRequestedOutputPath(
            marker,
            candidate,
            state.Diagnostics,
            ref requestedOutputPath);
        state.RequestedOutputPath = requestedOutputPath;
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
        SyntaxList<MemberDeclarationSyntax> members,
        bool insideType,
        SyntaxTree tree,
        ref TranslationUnitScanState state)
    {
        var attribute = state.Attribute!;
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax ns)
            {
                ValidateNestedTranslationUnitMarkers(ns.Members, insideType: false, tree, ref state);
                continue;
            }
            if (member is not TypeDeclarationSyntax typeDecl)
                continue;
            if (insideType &&
                typeDecl is ClassDeclarationSyntax candidate &&
                (candidate.AttributeLists.Count > 0 || candidate.Modifiers.Any(SyntaxKind.PartialKeyword)))
            {
                var model = state.CurrentModel ??= state.Analysis.GetSemanticModel(tree);
                if (model.GetDeclaredSymbol(candidate) is INamedTypeSymbol nestedSymbol &&
                    GetMarker(nestedSymbol, attribute) is not null)
                {
                    state.Diagnostics.Add(Diagnostic.Create(
                        CudaDiagnostics.InvalidTranslationUnit,
                        candidate.Identifier.GetLocation(),
                        candidate.Identifier.ValueText));
                }
            }
            if (typeDecl.Members.Count > 0)
                ValidateNestedTranslationUnitMarkers(typeDecl.Members, insideType: true, tree, ref state);
        }
    }

    private static AttributeData? GetMarker(ISymbol symbol, INamedTypeSymbol? attribute)
    {
        if (attribute is null)
            return null;
        foreach (var item in symbol.GetAttributes())
        {
            if (ReferenceEquals(item.AttributeClass, attribute) ||
                SymbolEqualityComparer.Default.Equals(item.AttributeClass, attribute))
            {
                return item;
            }
        }
        return null;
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

    private static ImmutableArray<string> ResolveExtraReferencePathsOnly(CudaFileCompilationOptions options)
    {
        var count = options.MetadataReferencePaths.Count;
        if (count == 0)
            return [];

        var seenExtra = count > 1 ? new HashSet<string>(PathComparer) : null;
        var extraPaths = ImmutableArray.CreateBuilder<string>(count);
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
            if (seenExtra is not null && !seenExtra.Add(path))
                continue;

            extraPaths.Add(path);
        }

        return extraPaths.Count == extraPaths.Capacity
            ? extraPaths.MoveToImmutable()
            : extraPaths.ToImmutable();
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

    private static ImmutableArray<string> ComputeMinimalReferencePaths()
    {
        var seen = new HashSet<string>(PathComparer);
        var paths = ImmutableArray.CreateBuilder<string>(MinimalCoreAssemblyNames.Count + 1);
        if (RuntimeDirectory is not null &&
            AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (!MinimalCoreAssemblyNames.Contains(Path.GetFileNameWithoutExtension(path)))
                    continue;
                if (!string.Equals(Path.GetDirectoryName(path), RuntimeDirectory, PathComparison))
                    continue;
                var fullPath = Path.GetFullPath(path);
                if (seen.Add(fullPath))
                    paths.Add(fullPath);
            }
        }

        if (ProductAssemblyPath is not null && seen.Add(ProductAssemblyPath))
            paths.Add(ProductAssemblyPath);
        return paths.Count == paths.Capacity ? paths.MoveToImmutable() : paths.ToImmutable();
    }

    private static ImmutableArray<string> ComputeDefaultReferencePaths()
    {
        var paths = new Dictionary<string, string>(PathComparer);
        if (RuntimeDirectory is not null &&
            AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            {
                if (string.Equals(Path.GetDirectoryName(path), RuntimeDirectory, PathComparison))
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

    private static DefaultCompilationBundle CreateMinimalBundle() =>
        CreateCompilationBundle("minimal", ComputeMinimalReferencePaths());

    private static DefaultCompilationBundle CreateFullBundle() =>
        CreateCompilationBundle("full", DefaultReferencePaths.Value);

    private static DefaultCompilationBundle CreateCompilationBundle(
        string kind,
        ImmutableArray<string> referencePaths)
    {
        ImmutableArray<MetadataReference> references;
        if (referencePaths.Length >= ParallelReferenceLoadThreshold)
        {
            var loaded = new MetadataReference[referencePaths.Length];
            _ = Parallel.For(0, referencePaths.Length, index =>
                loaded[index] = GetCachedImmutableReference(referencePaths[index]));
            references = ImmutableCollectionsMarshal.AsImmutableArray(loaded);
        }
        else
        {
            var builder = ImmutableArray.CreateBuilder<MetadataReference>(referencePaths.Length);
            foreach (var path in referencePaths)
                builder.Add(GetCachedImmutableReference(path));
            references = builder.MoveToImmutable();
        }

        PreloadExecutableMetadata(references, BundleMetadataPreloadThreshold);

        var baseCompilation = CSharpCompilation.Create(
            DefaultAssemblyName,
            syntaxTrees: null,
            references,
            DefaultRoslynOptions);
        return new DefaultCompilationBundle(
            kind,
            new HashSet<string>(referencePaths, PathComparer),
            baseCompilation);
    }

    private static MetadataReference GetCachedImmutableReference(string fullPath) =>
        ImmutableReferenceCache.GetOrAdd(fullPath, CreateTrustedMetadataReferenceFromFile);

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

        if (IsImmutableRuntimeOrProductPath(fullPath))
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

    private static bool IsImmutableRuntimeOrProductPath(string fullPath)
    {
        if (ProductAssemblyPath is not null && PathComparer.Equals(fullPath, ProductAssemblyPath))
            return true;
        if (RuntimeDirectory is null)
            return false;
        var directory = Path.GetDirectoryName(fullPath);
        return !string.IsNullOrEmpty(directory) &&
            string.Equals(directory, RuntimeDirectory, PathComparison);
    }

    private static MetadataReference CreateTrustedMetadataReferenceFromFile(string fullPath) =>
        MetadataReference.CreateFromFile(fullPath);

    private static MetadataReference CreateMetadataReferenceFromFile(string fullPath)
    {
        if (!File.Exists(fullPath))
            throw new FileNotFoundException("The metadata reference does not exist.", fullPath);
        return MetadataReference.CreateFromFile(fullPath);
    }

    private sealed class DeclaredSymbols
    {
        public HashSet<string> Namespaces { get; } = new(StringComparer.Ordinal);

        public HashSet<string> NamespacePrefixes { get; } = new(StringComparer.Ordinal);

        public HashSet<string> Types { get; } = new(StringComparer.Ordinal);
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

    private sealed class CompilationReferenceReuseCache(int maxEntries)
    {
        private readonly Lock gate = new();
        private readonly Entry[] entries = new Entry[maxEntries];
        private int count;

        public static int ComputeFingerprint(
            ImmutableArray<MetadataReference> references,
            CSharpCompilationOptions options) =>
            HashCode.Combine(
                references.Length,
                RuntimeHelpers.GetHashCode(references[0]),
                RuntimeHelpers.GetHashCode(references[references.Length / 2]),
                RuntimeHelpers.GetHashCode(references[^1]),
                options.GetHashCode());

        public bool TryGet(
            ImmutableArray<MetadataReference> references,
            CSharpCompilationOptions options,
            int fingerprint,
            out CSharpCompilation baseCompilation)
        {
            lock (gate)
            {
                for (var i = 0; i < count; i++)
                {
                    var entry = entries[i];
                    if (entry.Fingerprint == fingerprint && Matches(entry, references, options))
                    {
                        Promote(i);
                        baseCompilation = entry.BaseCompilation;
                        return true;
                    }
                }
            }
            baseCompilation = null!;
            return false;
        }

        public CSharpCompilation GetOrAdd(
            ImmutableArray<MetadataReference> references,
            CSharpCompilationOptions options,
            int fingerprint,
            CSharpCompilation baseCompilation)
        {
            lock (gate)
            {
                for (var i = 0; i < count; i++)
                {
                    var entry = entries[i];
                    if (entry.Fingerprint == fingerprint && Matches(entry, references, options))
                    {
                        Promote(i);
                        return entry.BaseCompilation;
                    }
                }

                int shiftEnd;
                if (count < entries.Length)
                {
                    shiftEnd = count;
                    count++;
                }
                else
                {
                    shiftEnd = entries.Length - 1;
                }

                for (var i = shiftEnd; i > 0; i--)
                    entries[i] = entries[i - 1];
                entries[0] = new Entry(fingerprint, references, options, baseCompilation);
                return baseCompilation;
            }
        }

        private void Promote(int index)
        {
            if (index == 0)
                return;

            var entry = entries[index];
            for (var i = index; i > 0; i--)
                entries[i] = entries[i - 1];
            entries[0] = entry;
        }

        private static bool Matches(
            Entry entry,
            ImmutableArray<MetadataReference> references,
            CSharpCompilationOptions options)
        {
            if (entry.References.Length != references.Length || !entry.Options.Equals(options))
                return false;

            for (var i = 0; i < references.Length; i++)
            {
                if (!ReferenceEquals(entry.References[i], references[i]))
                    return false;
            }

            return true;
        }

        private readonly record struct Entry(
            int Fingerprint,
            ImmutableArray<MetadataReference> References,
            CSharpCompilationOptions Options,
            CSharpCompilation BaseCompilation);
    }

    private struct TranslationUnitScanState(
        CudaCompilationAnalysis analysis,
        INamedTypeSymbol? attribute,
        bool attributedClassesOnly,
        List<ClassDeclarationSyntax> units,
        List<TypeDeclarationSyntax> structures,
        ImmutableArray<Diagnostic>.Builder diagnostics)
    {
        public CudaCompilationAnalysis Analysis { get; } = analysis;

        public INamedTypeSymbol? Attribute { get; } = attribute;

        public bool AttributedClassesOnly { get; } = attributedClassesOnly;

        public List<ClassDeclarationSyntax> Units { get; } = units;

        public List<TypeDeclarationSyntax> Structures { get; } = structures;

        public ImmutableArray<Diagnostic>.Builder Diagnostics { get; } = diagnostics;

        public SemanticModel? CurrentModel { get; set; }

        public string? RequestedOutputPath { get; set; }
    }

    private sealed record TranslationUnitSelection(
        List<ClassDeclarationSyntax> Units,
        List<TypeDeclarationSyntax> Structures,
        string? RequestedOutputPath);
}
