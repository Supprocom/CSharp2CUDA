using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Reflection;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastPathTranspiler
{
    private const int ParallelParseThreshold = 2;
    private const string CSharp2CudaAssemblyName = "Supprocom.CSharp2CUDA";
    private const string FunctionsAssemblyName = "Supprocom.CSharp2CUDA.Functions";

    private static volatile bool disabledForTesting;

    internal static bool DisabledForTesting
    {
        get => disabledForTesting;
        set => disabledForTesting = value;
    }

    public static CudaTranspilationResult? TryTranspileSources(
        IReadOnlyList<CudaTranspilationCacheKey.SourceInput> sources,
        CudaTranspilationOptions options,
        bool hasFunctionsReference = true,
        IReadOnlySet<string>? externalPublicNamespaces = null)
    {
        if (DisabledForTesting || sources.Count == 0 || options.Specializations.Count > 0)
            return null;

        if (externalPublicNamespaces is { Count: > 0 } &&
            HasReservedExternalNamespace(externalPublicNamespaces))
        {
            return null;
        }

        var units = TryParseAllSources(sources);
        if (units is null)
            return null;

        if (externalPublicNamespaces is { Count: > 0 } &&
            HasUnitNamespaceConflict(units, externalPublicNamespaces))
        {
            return null;
        }

        var plan = FastBinder.TryBind(units, options, hasFunctionsReference);
        if (plan is null)
            return null;

        if (!FastSafetyAnalyzer.IsProvablyClean(plan))
            return null;

        return FastModuleEmitter.TryEmit(plan, options);
    }

    public static CudaTranspilationResult? TryTranspileCompilation(
        CSharpCompilation compilation,
        CudaTranspilationOptions options)
    {
        if (DisabledForTesting || options.Specializations.Count > 0)
            return null;

        var compilationOptions = compilation.Options;
        if (!compilationOptions.AllowUnsafe ||
            compilationOptions.OutputKind != OutputKind.DynamicallyLinkedLibrary ||
            compilationOptions.CheckOverflow)
        {
            return null;
        }

        if (!TryInspectCompilationReferences(
                compilation,
                out var hasFunctionsReference,
                out var externalPublicNamespaces))
        {
            return null;
        }

        var trees = compilation.SyntaxTrees;
        if (trees.IsEmpty)
            return null;

        var sources = new CudaTranspilationCacheKey.SourceInput[trees.Length];
        for (var index = 0; index < trees.Length; index++)
        {
            var tree = trees[index];
            if (tree.Options is not CSharpParseOptions parseOptions ||
                parseOptions.Kind != SourceCodeKind.Regular ||
                HasParseError(tree))
            {
                return null;
            }

            sources[index] = new CudaTranspilationCacheKey.SourceInput(tree.FilePath, tree.GetText());
        }

        return TryTranspileSources(sources, options, hasFunctionsReference, externalPublicNamespaces);
    }

    internal static bool HasFunctionsReferenceInPaths(ImmutableArray<string> referencePaths)
    {
        foreach (var path in referencePaths)
        {
            if (ReferenceInspector.TryInspectPath(path, out var summary) &&
                summary.DefinesFunctionsCudaCalls)
            {
                return true;
            }
        }

        return false;
    }

    internal static bool TryInspectExtraReferencePaths(
        ImmutableArray<string> extraReferencePaths,
        bool defaultHasFunctionsReference,
        out bool hasFunctionsReference,
        out IReadOnlySet<string>? externalPublicNamespaces)
    {
        hasFunctionsReference = defaultHasFunctionsReference;
        HashSet<string>? collectedNamespaces = null;

        foreach (var path in extraReferencePaths)
        {
            if (!ReferenceInspector.TryInspectPath(path, out var summary))
            {
                externalPublicNamespaces = null;
                return false;
            }

            if (summary.DefinesTranspileToCuda)
            {
                externalPublicNamespaces = null;
                return false;
            }

            if (summary.DefinesFunctionsCudaCalls)
            {
                if (hasFunctionsReference)
                {
                    externalPublicNamespaces = null;
                    return false;
                }
                hasFunctionsReference = true;
            }

            AddExternalNamespaces(summary.PublicTopLevelNamespaces, ref collectedNamespaces);
        }

        externalPublicNamespaces = collectedNamespaces;
        return true;
    }

    private static bool TryInspectCompilationReferences(
        CSharpCompilation compilation,
        out bool hasFunctionsReference,
        out IReadOnlySet<string>? externalPublicNamespaces)
    {
        hasFunctionsReference = false;
        HashSet<string>? collectedNamespaces = null;
        var hasCSharp2CudaReference = false;
        var hasCoreRuntimeReference = false;

        foreach (var reference in compilation.ExternalReferences)
        {
            if (reference is not PortableExecutableReference { FilePath.Length: > 0 } peReference ||
                !peReference.Properties.Aliases.IsEmpty ||
                peReference.Properties.EmbedInteropTypes ||
                !ReferenceInspector.TryInspectPath(peReference.FilePath, out var summary))
            {
                externalPublicNamespaces = null;
                return false;
            }

            if (summary.DefinesTranspileToCuda)
            {
                if (hasCSharp2CudaReference)
                {
                    externalPublicNamespaces = null;
                    return false;
                }
                hasCSharp2CudaReference = true;
            }

            if (summary.DefinesFunctionsCudaCalls)
            {
                if (hasFunctionsReference)
                {
                    externalPublicNamespaces = null;
                    return false;
                }
                hasFunctionsReference = true;
            }

            if (IsCoreRuntimeAssemblyName(summary.AssemblyName))
                hasCoreRuntimeReference = true;

            AddExternalNamespaces(summary.PublicTopLevelNamespaces, ref collectedNamespaces);
        }

        externalPublicNamespaces = collectedNamespaces;
        return hasCSharp2CudaReference && hasCoreRuntimeReference;
    }

    private static void AddExternalNamespaces(
        ImmutableArray<string> namespaces,
        ref HashSet<string>? target)
    {
        if (namespaces.IsEmpty)
            return;

        target ??= new HashSet<string>(StringComparer.Ordinal);
        foreach (var ns in namespaces)
            _ = target.Add(ns);
    }

    private static bool IsCoreRuntimeAssemblyName(string assemblyName) =>
        string.Equals(assemblyName, "System.Private.CoreLib", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(assemblyName, "System.Runtime", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(assemblyName, "mscorlib", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(assemblyName, "netstandard", StringComparison.OrdinalIgnoreCase);

    private static bool HasReservedExternalNamespace(IReadOnlySet<string> externalPublicNamespaces) =>
        externalPublicNamespaces.Contains(string.Empty) ||
        externalPublicNamespaces.Contains("System") ||
        externalPublicNamespaces.Contains("System.Numerics") ||
        externalPublicNamespaces.Contains("System.Runtime.CompilerServices") ||
        externalPublicNamespaces.Contains("System.Runtime.InteropServices") ||
        externalPublicNamespaces.Contains(CSharp2CudaAssemblyName) ||
        externalPublicNamespaces.Contains(FunctionsAssemblyName);

    private static bool HasUnitNamespaceConflict(
        FastCompilationUnit[] units,
        IReadOnlySet<string> externalPublicNamespaces)
    {
        foreach (var unit in units)
        {
            if (HasNamespacePrefixConflict(unit.Namespace, externalPublicNamespaces))
                return true;

            foreach (var usingDirective in unit.Usings)
            {
                if (HasUsingConflict(usingDirective, externalPublicNamespaces))
                    return true;
            }
        }

        return false;
    }

    private static bool HasNamespacePrefixConflict(
        string? ns,
        IReadOnlySet<string> externalPublicNamespaces)
    {
        if (string.IsNullOrEmpty(ns))
            return false;

        var current = ns;
        while (true)
        {
            if (externalPublicNamespaces.Contains(current))
                return true;

            var lastDot = current.LastIndexOf('.');
            if (lastDot <= 0)
                return false;

            current = current[..lastDot];
        }
    }

    private static bool HasUsingConflict(
        FastUsingDirective usingDirective,
        IReadOnlySet<string> externalPublicNamespaces)
    {
        var target = usingDirective.Target;
        if (string.IsNullOrEmpty(target))
            return false;

        if (target.StartsWith("global::", StringComparison.Ordinal))
            target = target["global::".Length..];

        if (externalPublicNamespaces.Contains(target))
            return true;

        if (usingDirective.IsStatic)
        {
            var lastDot = target.LastIndexOf('.');
            if (lastDot > 0 && externalPublicNamespaces.Contains(target[..lastDot]))
                return true;
        }

        return false;
    }

    private static FastCompilationUnit[]? TryParseAllSources(
        IReadOnlyList<CudaTranspilationCacheKey.SourceInput> sources)
    {
        if (sources.Count < ParallelParseThreshold)
        {
            var single = TryParseSingleSource(sources[0]);
            return single is null ? null : [single];
        }

        var units = new FastCompilationUnit[sources.Count];
        var failed = 0;
        _ = Parallel.For(0, sources.Count, (index, loopState) =>
        {
            if (Volatile.Read(ref failed) != 0)
            {
                loopState.Stop();
                return;
            }

            var parsed = TryParseSingleSource(sources[index]);
            if (parsed is null)
            {
                Volatile.Write(ref failed, 1);
                loopState.Stop();
                return;
            }

            units[index] = parsed;
        });

        return failed == 0 ? units : null;
    }

    private static FastCompilationUnit? TryParseSingleSource(
        CudaTranspilationCacheKey.SourceInput source)
    {
        var lexed = FastLexer.TryLex(source.Path, source.Text.ToString());
        if (lexed is null)
            return null;

        return FastParser.TryParse(lexed);
    }

    private static bool HasParseError(SyntaxTree tree)
    {
        foreach (var diagnostic in tree.GetDiagnostics())
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                return true;
        }

        return false;
    }

    private static class ReferenceInspector
    {
        private const int MaxCachedSummaries = 1024;

        private static readonly StringComparer PathComparer = OperatingSystem.IsWindows()
            ? StringComparer.OrdinalIgnoreCase
            : StringComparer.Ordinal;

        private static readonly ConcurrentDictionary<string, ReferenceInspectionSummary> ImmutableCache =
            new(PathComparer);

        private static readonly ConcurrentDictionary<ReferenceInspectionKey, ReferenceInspectionSummary> MutableCache =
            new();

        public static bool TryInspectPath(
            string path,
            [NotNullWhen(true)] out ReferenceInspectionSummary? summary)
        {
            summary = null;
            if (string.IsNullOrWhiteSpace(path))
                return false;

            if (ImmutableCache.TryGetValue(path, out summary))
                return true;

            try
            {
                var fullPath = Path.GetFullPath(path);
                if (ImmutableCache.TryGetValue(fullPath, out summary))
                    return true;

                var info = new FileInfo(fullPath);
                if (!info.Exists)
                    return false;

                if (CudaTranspilationCacheKey.IsImmutableReferencePath(fullPath))
                {
                    if (!TryReadSummary(fullPath, out summary))
                        return false;
                    summary = ImmutableCache.GetOrAdd(fullPath, summary);
                    return true;
                }

                var key = new ReferenceInspectionKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
                if (MutableCache.TryGetValue(key, out summary))
                    return true;

                if (!TryReadSummary(fullPath, out summary))
                    return false;

                if (MutableCache.Count >= MaxCachedSummaries)
                    MutableCache.Clear();
                summary = MutableCache.GetOrAdd(key, summary);
                return true;
            }
            catch (Exception exception) when (exception is IOException or UnauthorizedAccessException or BadImageFormatException or NotSupportedException or ArgumentException)
            {
                summary = null;
                return false;
            }
        }

        private static bool TryReadSummary(
            string fullPath,
            [NotNullWhen(true)] out ReferenceInspectionSummary? summary)
        {
            summary = null;
            using var stream = File.OpenRead(fullPath);
            using var peReader = new PEReader(stream, PEStreamOptions.LeaveOpen);
            if (!peReader.HasMetadata)
                return false;

            var reader = peReader.GetMetadataReader();
            if (!reader.IsAssembly)
                return false;

            var assemblyName = reader.GetString(reader.GetAssemblyDefinition().Name);
            var isStandard = IsStandardRuntimeOrProductAssemblyName(assemblyName);
            var isProductCore = string.Equals(assemblyName, CSharp2CudaAssemblyName, StringComparison.OrdinalIgnoreCase);
            var isProductFunctions = string.Equals(assemblyName, FunctionsAssemblyName, StringComparison.OrdinalIgnoreCase);

            HashSet<string>? publicNamespaces = null;
            CollectTypeDefinitions(
                reader,
                isStandard,
                isProductCore,
                isProductFunctions,
                out var definesTranspileToCuda,
                out var definesFunctionsCudaCalls,
                ref publicNamespaces);
            CollectExportedTypes(reader, isStandard, ref publicNamespaces);

            summary = new ReferenceInspectionSummary(
                assemblyName,
                definesTranspileToCuda,
                definesFunctionsCudaCalls,
                publicNamespaces is null ? [] : [.. publicNamespaces]);
            return true;
        }

        private static void CollectTypeDefinitions(
            MetadataReader reader,
            bool isStandard,
            bool isProductCore,
            bool isProductFunctions,
            out bool definesTranspileToCuda,
            out bool definesFunctionsCudaCalls,
            ref HashSet<string>? publicNamespaces)
        {
            definesTranspileToCuda = false;
            definesFunctionsCudaCalls = false;
            var comparer = reader.StringComparer;

            foreach (var handle in reader.TypeDefinitions)
            {
                var typeDef = reader.GetTypeDefinition(handle);
                if ((typeDef.Attributes & TypeAttributes.VisibilityMask) != TypeAttributes.Public)
                    continue;
                if (comparer.Equals(typeDef.Name, "<Module>"))
                    continue;

                var isCSharp2CudaNs = comparer.Equals(typeDef.Namespace, CSharp2CudaAssemblyName);
                var isFunctionsNs = !isCSharp2CudaNs && comparer.Equals(typeDef.Namespace, FunctionsAssemblyName);

                if (isCSharp2CudaNs && comparer.Equals(typeDef.Name, "TranspileToCUDAAttribute"))
                    definesTranspileToCuda = true;
                else if (isFunctionsNs && comparer.Equals(typeDef.Name, "CudaCalls"))
                    definesFunctionsCudaCalls = true;

                if (!isStandard ||
                    (!isProductCore && isCSharp2CudaNs) ||
                    (!isProductFunctions && isFunctionsNs))
                {
                    publicNamespaces ??= new HashSet<string>(StringComparer.Ordinal);
                    _ = publicNamespaces.Add(reader.GetString(typeDef.Namespace));
                }
            }
        }

        private static void CollectExportedTypes(
            MetadataReader reader,
            bool isStandard,
            ref HashSet<string>? publicNamespaces)
        {
            if (isStandard)
                return;

            foreach (var handle in reader.ExportedTypes)
            {
                var exported = reader.GetExportedType(handle);
                if (exported.Implementation.Kind == HandleKind.ExportedType)
                    continue;
                if ((exported.Attributes & TypeAttributes.VisibilityMask) != TypeAttributes.Public &&
                    !exported.IsForwarder)
                {
                    continue;
                }

                publicNamespaces ??= new HashSet<string>(StringComparer.Ordinal);
                _ = publicNamespaces.Add(reader.GetString(exported.Namespace));
            }
        }

        private static bool IsStandardRuntimeOrProductAssemblyName(string assemblyName) =>
            string.Equals(assemblyName, CSharp2CudaAssemblyName, StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, FunctionsAssemblyName, StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, "mscorlib", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, "netstandard", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, "System", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, "WindowsBase", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(assemblyName, "testhost", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("System.", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.CSharp", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.VisualBasic", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.Win32.", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.CodeAnalysis", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.TestPlatform.", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Microsoft.VisualStudio.", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("xunit.", StringComparison.OrdinalIgnoreCase) ||
            assemblyName.StartsWith("Meziantou.", StringComparison.OrdinalIgnoreCase);

        private readonly record struct ReferenceInspectionKey(
            string FullPath,
            long Length,
            long LastWriteTimeUtcTicks);
    }

    private sealed record ReferenceInspectionSummary(
        string AssemblyName,
        bool DefinesTranspileToCuda,
        bool DefinesFunctionsCudaCalls,
        ImmutableArray<string> PublicTopLevelNamespaces);
}
