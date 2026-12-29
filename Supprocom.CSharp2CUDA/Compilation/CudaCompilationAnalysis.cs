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
    private static readonly Dictionary<SyntaxTree, SemanticModel> EmptySemanticModels = [];

    private readonly CSharpCompilation compilation;
    private readonly Dictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol;
    private readonly Dictionary<SyntaxNode, IOperation> rootOpsBySyntax;
    private readonly Dictionary<SyntaxTree, SemanticModel> semanticModels;

    private CudaCompilationAnalysis(
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        bool hasCompilerErrors,
        bool hasMissingReferenceError,
        Dictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol,
        Dictionary<SyntaxNode, IOperation> rootOpsBySyntax,
        Dictionary<SyntaxTree, SemanticModel> semanticModels)
    {
        this.compilation = compilation;
        VisibleCompilerDiagnostics = visibleCompilerDiagnostics;
        HasCompilerErrors = hasCompilerErrors;
        HasMissingReferenceError = hasMissingReferenceError;
        this.blocksBySymbol = blocksBySymbol;
        this.rootOpsBySyntax = rootOpsBySyntax;
        this.semanticModels = semanticModels;
    }

    public CSharpCompilation Compilation => compilation;

    public ImmutableArray<Diagnostic> VisibleCompilerDiagnostics { get; }

    public bool HasCompilerErrors { get; }

    public bool HasMissingReferenceError { get; }

    public static CudaCompilationAnalysis CreateForModels(CSharpCompilation compilation) =>
        new(
            compilation,
            [],
            hasCompilerErrors: false,
            hasMissingReferenceError: false,
            EmptyBlocksBySymbol,
            EmptyRootOpsBySyntax,
            CreateSemanticModels(compilation));

    public static ImmutableArray<Diagnostic> GetVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError) =>
        FilterVisibleDiagnostics(
            compilation.GetDiagnostics(),
            out hasCompilerErrors,
            out hasMissingReferenceError);

    public static ImmutableArray<Diagnostic> GetVisibleParseDiagnostics(
        CSharpCompilation compilation,
        out bool hasParseErrors,
        out bool hasMissingReferenceError) =>
        FilterVisibleDiagnostics(
            compilation.GetParseDiagnostics(),
            out hasParseErrors,
            out hasMissingReferenceError);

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

    public bool TryGetRootOperation(SyntaxNode syntax, out IOperation rootOperation) =>
        rootOpsBySyntax.TryGetValue(syntax, out rootOperation!);

    public SemanticModel GetSemanticModel(SyntaxTree tree) =>
        semanticModels.TryGetValue(tree, out var model)
            ? model
            : compilation.GetSemanticModel(tree, ignoreAccessibility: false);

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
            EmptySemanticModels);

    private static CudaCompilationAnalysis AnalyzeWithFullDiagnostics(CSharpCompilation targetCompilation)
    {
        var visibleDiagnostics = GetVisibleCompilerDiagnostics(
            targetCompilation,
            out var hasCompilerErrors,
            out var hasMissingReferenceError);
        if (hasCompilerErrors)
            return CreateErrorResult(targetCompilation, visibleDiagnostics, hasMissingReferenceError);

        return new CudaCompilationAnalysis(
            targetCompilation,
            visibleDiagnostics,
            hasCompilerErrors: false,
            hasMissingReferenceError: false,
            EmptyBlocksBySymbol,
            EmptyRootOpsBySyntax,
            CreateSemanticModels(targetCompilation));
    }

    private static Dictionary<SyntaxTree, SemanticModel> CreateSemanticModels(CSharpCompilation targetCompilation)
    {
        var syntaxTrees = targetCompilation.SyntaxTrees;
        var collectedModels = new Dictionary<SyntaxTree, SemanticModel>(syntaxTrees.Length);
        foreach (var tree in syntaxTrees)
            collectedModels[tree] = targetCompilation.GetSemanticModel(tree, ignoreAccessibility: false);
        return collectedModels;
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
