using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

/// <summary>
/// The C# compiler's one reading of a compilation: its visible diagnostics, and the semantic models that hold every
/// method body the compiler bound for them.
/// </summary>
internal sealed class CudaCompilationAnalysis
{
    private readonly CSharpCompilation compilation;
    private readonly SyntaxTree? singleTree;
    private readonly SemanticModel? singleModel;
    private readonly Dictionary<SyntaxTree, SemanticModel>? semanticModels;
    private CudaSymbolCatalog? catalog;

    private CudaCompilationAnalysis(
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        bool hasCompilerErrors,
        bool hasMissingReferenceError,
        int boundBodies)
    {
        this.compilation = compilation;
        VisibleCompilerDiagnostics = visibleCompilerDiagnostics;
        HasCompilerErrors = hasCompilerErrors;
        HasMissingReferenceError = hasMissingReferenceError;
        BoundBodies = boundBodies;
        CreateSemanticModels(compilation, out singleTree, out singleModel, out semanticModels);
    }

    /// <summary>The compilation as the compiler read it. Its semantic models hold the bound bodies.</summary>
    public CSharpCompilation Compilation => compilation;

    public CudaSymbolCatalog Catalog => Volatile.Read(ref catalog) ?? InitializeCatalog();

    public ImmutableArray<Diagnostic> VisibleCompilerDiagnostics { get; }

    public bool HasCompilerErrors { get; }

    public bool HasMissingReferenceError { get; }

    /// <summary>How many bound bodies the compiler handed over to the semantic models.</summary>
    public int BoundBodies { get; }

    /// <summary>
    /// Lets the compiler read the whole compilation once, in its own single pass, and keeps every body it bound.
    /// The diagnostics are what <see cref="CSharpCompilation.GetDiagnostics(CancellationToken)"/> reports, without the hidden ones.
    /// </summary>
    public static CudaCompilationAnalysis Read(CSharpCompilation compilation)
    {
        var read = CompilerEventQueue.Attach(compilation, out var events);
        var visibleDiagnostics = FilterVisibleDiagnostics(
            read.GetDiagnostics(),
            out var hasCompilerErrors,
            out var hasMissingReferenceError);
        var boundBodies = CompilerEventQueue.KeepBoundBodies(events);
        return new CudaCompilationAnalysis(read, visibleDiagnostics, hasCompilerErrors, hasMissingReferenceError, boundBodies);
    }

    public static bool HasParseErrors(CSharpCompilation compilation)
    {
        if (!AnyTreeContainsParseDiagnostics(compilation))
            return false;

        foreach (var diagnostic in compilation.GetParseDiagnostics())
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                return true;
        }
        return false;
    }

    public SemanticModel GetSemanticModel(SyntaxTree tree)
    {
        if (ReferenceEquals(tree, singleTree) && singleModel is not null)
            return singleModel;
        if (semanticModels is not null && semanticModels.TryGetValue(tree, out var model))
            return model;
        return compilation.GetSemanticModel(tree, ignoreAccessibility: false);
    }

    private CudaSymbolCatalog InitializeCatalog()
    {
        var created = new CudaSymbolCatalog(compilation);
        return Interlocked.CompareExchange(ref catalog, created, null) ?? created;
    }

    private static bool AnyTreeContainsParseDiagnostics(CSharpCompilation compilation)
    {
        foreach (var tree in compilation.SyntaxTrees)
        {
            if (tree.GetRoot().ContainsDiagnostics)
                return true;
        }
        return false;
    }

    private static void CreateSemanticModels(
        CSharpCompilation targetCompilation,
        out SyntaxTree? singleTree,
        out SemanticModel? singleModel,
        out Dictionary<SyntaxTree, SemanticModel>? semanticModels)
    {
        var syntaxTrees = targetCompilation.SyntaxTrees;
        if (syntaxTrees.Length == 0)
        {
            singleTree = null;
            singleModel = null;
            semanticModels = null;
            return;
        }

        if (syntaxTrees.Length == 1)
        {
            singleTree = syntaxTrees[0];
            singleModel = targetCompilation.GetSemanticModel(singleTree, ignoreAccessibility: false);
            semanticModels = null;
            return;
        }

        singleTree = null;
        singleModel = null;
        var collectedModels = new Dictionary<SyntaxTree, SemanticModel>(syntaxTrees.Length);
        foreach (var tree in syntaxTrees)
            collectedModels[tree] = targetCompilation.GetSemanticModel(tree, ignoreAccessibility: false);
        semanticModels = collectedModels;
    }

    private static ImmutableArray<Diagnostic> FilterVisibleDiagnostics(
        ImmutableArray<Diagnostic> source,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        hasCompilerErrors = false;
        hasMissingReferenceError = false;
        if (source.IsEmpty)
            return source;

        ImmutableArray<Diagnostic>.Builder? builder = null;
        var index = 0;
        foreach (var diagnostic in source)
        {
            if (diagnostic.Severity == DiagnosticSeverity.Hidden)
            {
                if (builder is null)
                {
                    builder = ImmutableArray.CreateBuilder<Diagnostic>(source.Length - 1);
                    var copied = 0;
                    foreach (var prior in source)
                    {
                        if (copied++ >= index)
                            break;
                        builder.Add(prior);
                    }
                }
                index++;
                continue;
            }

            builder?.Add(diagnostic);
            if (diagnostic.Severity == DiagnosticSeverity.Error)
            {
                hasCompilerErrors = true;
                if (IsMissingReferenceDiagnostic(diagnostic.Id))
                    hasMissingReferenceError = true;
            }
            index++;
        }

        return builder is null ? source : builder.ToImmutable();
    }

    private static bool IsMissingReferenceDiagnostic(string diagnosticId) =>
        diagnosticId is "CS0012" or "CS0103" or "CS0234" or "CS0246" or "CS0518" or "CS0656" or "CS1061" or "CS1069" or "CS1705";
}
