using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.FastPath;

internal static class FastPathTranspiler
{
    private const int ParallelParseThreshold = 2;

    private static volatile bool disabledForTesting;

    internal static bool DisabledForTesting
    {
        get => disabledForTesting;
        set => disabledForTesting = value;
    }

    public static CudaTranspilationResult? TryTranspileSources(
        IReadOnlyList<CudaTranspilationCacheKey.SourceInput> sources,
        CudaTranspilationOptions options)
    {
        if (DisabledForTesting || sources.Count == 0 || options.Specializations.Count > 0)
            return null;

        var units = TryParseAllSources(sources);
        if (units is null)
            return null;

        var plan = FastBinder.TryBind(units, options);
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
            compilationOptions.CheckOverflow ||
            compilationOptions.SyntaxTreeOptionsProvider is not null)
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
                HasPreprocessorSymbols(parseOptions) ||
                HasParseError(tree))
            {
                return null;
            }

            sources[index] = new CudaTranspilationCacheKey.SourceInput(tree.FilePath, tree.GetText());
        }

        return TryTranspileSources(sources, options);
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

    private static bool HasPreprocessorSymbols(CSharpParseOptions parseOptions)
    {
        foreach (var _ in parseOptions.PreprocessorSymbolNames)
            return true;

        return false;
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
