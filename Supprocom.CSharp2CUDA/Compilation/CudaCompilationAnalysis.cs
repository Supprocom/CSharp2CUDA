using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaCompilationAnalysis
{
    private static readonly Dictionary<ISymbol, ImmutableArray<IOperation>> EmptyBlocksBySymbol =
        new(SymbolEqualityComparer.Default);
    private static readonly Dictionary<SyntaxNode, IOperation> EmptyRootOpsBySyntax =
        new(SyntaxNodeReferenceComparer.Instance);

    private readonly CSharpCompilation compilation;
    private readonly Dictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol;
    private readonly Dictionary<SyntaxNode, IOperation> rootOpsBySyntax;
    private readonly SyntaxTree? singleTree;
    private readonly SemanticModel? singleModel;
    private readonly Dictionary<SyntaxTree, SemanticModel>? semanticModels;

    private CudaCompilationAnalysis(
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        bool hasCompilerErrors,
        bool hasMissingReferenceError,
        Dictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol,
        Dictionary<SyntaxNode, IOperation> rootOpsBySyntax,
        SyntaxTree? singleTree,
        SemanticModel? singleModel,
        Dictionary<SyntaxTree, SemanticModel>? semanticModels)
    {
        this.compilation = compilation;
        VisibleCompilerDiagnostics = visibleCompilerDiagnostics;
        HasCompilerErrors = hasCompilerErrors;
        HasMissingReferenceError = hasMissingReferenceError;
        this.blocksBySymbol = blocksBySymbol;
        this.rootOpsBySyntax = rootOpsBySyntax;
        this.singleTree = singleTree;
        this.singleModel = singleModel;
        this.semanticModels = semanticModels;
    }

    public CSharpCompilation Compilation => compilation;

    public ImmutableArray<Diagnostic> VisibleCompilerDiagnostics { get; }

    public bool HasCompilerErrors { get; }

    public bool HasMissingReferenceError { get; }

    public static CudaCompilationAnalysis CreateForModels(CSharpCompilation compilation)
    {
        CreateSemanticModels(compilation, out var singleTree, out var singleModel, out var semanticModels);
        return new CudaCompilationAnalysis(
            compilation,
            [],
            hasCompilerErrors: false,
            hasMissingReferenceError: false,
            EmptyBlocksBySymbol,
            EmptyRootOpsBySyntax,
            singleTree,
            singleModel,
            semanticModels);
    }

    public static ImmutableArray<Diagnostic> GetVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError) =>
        FilterVisibleDiagnostics(
            compilation.GetDiagnostics(),
            out hasCompilerErrors,
            out hasMissingReferenceError);

    public static bool HasParseErrors(CSharpCompilation compilation)
    {
        foreach (var diagnostic in compilation.GetParseDiagnostics())
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                return true;
        }
        return false;
    }

    public static CudaCompilationAnalysis Analyze(CSharpCompilation compilation) =>
        AnalyzeWithFullDiagnostics(compilation);

    public bool TryGetOperationBlocks(ISymbol symbol, out ImmutableArray<IOperation> operationBlocks)
    {
        if (blocksBySymbol.Count == 0)
        {
            operationBlocks = [];
            return false;
        }
        if (blocksBySymbol.TryGetValue(symbol, out operationBlocks))
            return true;
        if (symbol is IMethodSymbol method &&
            !SymbolEqualityComparer.Default.Equals(method, method.OriginalDefinition) &&
            blocksBySymbol.TryGetValue(method.OriginalDefinition, out operationBlocks))
        {
            return true;
        }
        operationBlocks = [];
        return false;
    }

    public bool TryGetRootOperation(SyntaxNode syntax, out IOperation rootOperation)
    {
        if (rootOpsBySyntax.Count == 0)
        {
            rootOperation = null!;
            return false;
        }
        return rootOpsBySyntax.TryGetValue(syntax, out rootOperation!);
    }

    public SemanticModel GetSemanticModel(SyntaxTree tree)
    {
        if (ReferenceEquals(tree, singleTree) && singleModel is not null)
            return singleModel;
        if (semanticModels is not null && semanticModels.TryGetValue(tree, out var model))
            return model;
        return compilation.GetSemanticModel(tree, ignoreAccessibility: false);
    }

    private static CudaCompilationAnalysis CreateErrorResult(
        CSharpCompilation targetCompilation,
        ImmutableArray<Diagnostic> visibleDiagnostics,
        bool hasMissingReferenceError) =>
        new(
            targetCompilation,
            visibleDiagnostics,
            hasCompilerErrors: true,
            hasMissingReferenceError,
            EmptyBlocksBySymbol,
            EmptyRootOpsBySyntax,
            singleTree: null,
            singleModel: null,
            semanticModels: null);

    private static CudaCompilationAnalysis AnalyzeWithFullDiagnostics(CSharpCompilation targetCompilation)
    {
        var visibleDiagnostics = GetVisibleCompilerDiagnostics(
            targetCompilation,
            out var hasCompilerErrors,
            out var hasMissingReferenceError);
        if (hasCompilerErrors)
            return CreateErrorResult(targetCompilation, visibleDiagnostics, hasMissingReferenceError);

        CreateSemanticModels(targetCompilation, out var singleTree, out var singleModel, out var semanticModels);
        return new CudaCompilationAnalysis(
            targetCompilation,
            visibleDiagnostics,
            hasCompilerErrors: false,
            hasMissingReferenceError: false,
            EmptyBlocksBySymbol,
            EmptyRootOpsBySyntax,
            singleTree,
            singleModel,
            semanticModels);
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
