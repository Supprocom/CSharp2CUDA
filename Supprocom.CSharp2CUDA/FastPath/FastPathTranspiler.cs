using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastPathTranspiler
{
    private const int ParallelParseThreshold = 2;
    private const string CSharp2CudaAssemblyName = "Supprocom.CSharp2CUDA";
    private const string FunctionsReferenceMarker = "Supprocom.CSharp2CUDA.Functions";

    private static volatile bool disabledForTesting;

    internal static bool DisabledForTesting
    {
        get => disabledForTesting;
        set => disabledForTesting = value;
    }

    public static CudaTranspilationResult? TryTranspileSources(
        IReadOnlyList<CudaTranspilationCacheKey.SourceInput> sources,
        CudaTranspilationOptions options,
        bool hasFunctionsReference = true)
    {
        if (DisabledForTesting || sources.Count == 0 || options.Specializations.Count > 0)
            return null;

        var units = TryParseAllSources(sources);
        if (units is null)
            return null;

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

        InspectReferences(
            compilation,
            out var hasCSharp2CudaReference,
            out var hasFunctionsReference);
        if (!hasCSharp2CudaReference)
            return null;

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

        return TryTranspileSources(sources, options, hasFunctionsReference);
    }

    internal static bool IsFunctionsReferencePath(string path) =>
        IsFunctionsReferenceName(Path.GetFileName(path));

    private static void InspectReferences(
        CSharpCompilation compilation,
        out bool hasCSharp2CudaReference,
        out bool hasFunctionsReference)
    {
        hasCSharp2CudaReference = false;
        hasFunctionsReference = false;

        foreach (var reference in compilation.ExternalReferences)
        {
            if (reference is CompilationReference compilationReference)
            {
                CheckAssemblyName(
                    compilationReference.Compilation.AssemblyName,
                    ref hasCSharp2CudaReference,
                    ref hasFunctionsReference);
            }
            else if (reference is PortableExecutableReference { FilePath.Length: > 0 } peReference)
            {
                CheckReferenceCandidate(
                    peReference.FilePath,
                    ref hasCSharp2CudaReference,
                    ref hasFunctionsReference);
                if (!string.Equals(reference.Display, peReference.FilePath, StringComparison.Ordinal))
                {
                    CheckReferenceCandidate(
                        reference.Display,
                        ref hasCSharp2CudaReference,
                        ref hasFunctionsReference);
                }
            }
            else
            {
                CheckReferenceCandidate(
                    reference.Display,
                    ref hasCSharp2CudaReference,
                    ref hasFunctionsReference);
            }

            if (hasCSharp2CudaReference && hasFunctionsReference)
                return;
        }
    }

    private static void CheckAssemblyName(
        string? assemblyName,
        ref bool hasCSharp2CudaReference,
        ref bool hasFunctionsReference)
    {
        if (IsFunctionsReferenceName(assemblyName))
            hasFunctionsReference = true;
        else if (IsCSharp2CudaAssemblyName(assemblyName))
            hasCSharp2CudaReference = true;
    }

    private static void CheckReferenceCandidate(
        string? candidate,
        ref bool hasCSharp2CudaReference,
        ref bool hasFunctionsReference)
    {
        if (string.IsNullOrEmpty(candidate))
            return;

        var fileName = Path.GetFileName(candidate);
        if (IsFunctionsReferenceName(fileName))
        {
            hasFunctionsReference = true;
        }
        else if (IsCSharp2CudaAssemblyName(fileName) ||
            IsCSharp2CudaAssemblyName(Path.GetFileNameWithoutExtension(fileName)))
        {
            hasCSharp2CudaReference = true;
        }
    }

    private static bool IsFunctionsReferenceName(string? name) =>
        !string.IsNullOrEmpty(name) &&
        name.Contains(FunctionsReferenceMarker, StringComparison.OrdinalIgnoreCase);

    private static bool IsCSharp2CudaAssemblyName(string? name) =>
        string.Equals(name, CSharp2CudaAssemblyName, StringComparison.OrdinalIgnoreCase);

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
}
