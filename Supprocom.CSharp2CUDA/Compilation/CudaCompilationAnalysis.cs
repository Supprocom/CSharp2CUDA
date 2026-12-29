using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaCompilationAnalysis
{
    private const int MinSinglePassSyntaxTrees = 8;
    private const int MinChunkedTreeLength = 4_000;
    private const int TwoChunkLowSpanTreeLength = 12_000;
    private const int MediumChunkTreeLength = 18_000;
    private const int LargeChunkTreeLength = 60_000;
    private const int SubstantiveTreeLength = 10_000;
    private const int MaxSubstantiveTreesForChunking = 3;

    private static readonly CompilationWithAnalyzersOptions SinglePassAnalysisOptions = new(
        options: new AnalyzerOptions([]),
        onAnalyzerException: null,
        concurrentAnalysis: true,
        logAnalyzerExecutionTime: false,
        reportSuppressedDiagnostics: false);

    private readonly CSharpCompilation compilation;
    private readonly ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>>? blocksBySymbol;
    private readonly ConcurrentDictionary<SyntaxNode, IOperation>? rootOpsBySyntax;
    private readonly SyntaxTree? singleTree;
    private readonly SemanticModel? singleModel;
    private readonly Dictionary<SyntaxTree, SemanticModel>? semanticModels;
    private readonly ConcurrentDictionary<SyntaxTree, SemanticModel>? concurrentSemanticModels;
    private CudaSymbolCatalog? catalog;

    private CudaCompilationAnalysis(
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        bool hasCompilerErrors,
        bool hasMissingReferenceError,
        ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>>? blocksBySymbol,
        ConcurrentDictionary<SyntaxNode, IOperation>? rootOpsBySyntax,
        SyntaxTree? singleTree,
        SemanticModel? singleModel,
        Dictionary<SyntaxTree, SemanticModel>? semanticModels,
        ConcurrentDictionary<SyntaxTree, SemanticModel>? concurrentSemanticModels)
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
        this.concurrentSemanticModels = concurrentSemanticModels;
    }

    public CSharpCompilation Compilation => compilation;

    public CudaSymbolCatalog Catalog => Volatile.Read(ref catalog) ?? InitializeCatalog();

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
            blocksBySymbol: null,
            rootOpsBySyntax: null,
            singleTree,
            singleModel,
            semanticModels,
            concurrentSemanticModels: null);
    }

    public static CudaCompilationAnalysis? TryAnalyzeSinglePass(CSharpCompilation compilation)
    {
        if (compilation.SyntaxTrees.Length < MinSinglePassSyntaxTrees ||
            Environment.ProcessorCount < 2)
        {
            return null;
        }

        if (Thread.CurrentThread.IsThreadPoolThread)
        {
            ThreadPool.GetAvailableThreads(out var availableWorkers, out _);
            if (availableWorkers < 2)
                return null;
        }

        var parseDiagnostics = FilterVisibleDiagnostics(
            GetParseDiagnosticsFast(compilation),
            out var hasParseError,
            out var hasMissingRefParseError);
        if (hasParseError)
            return CreateErrorResult(compilation, parseDiagnostics, hasMissingRefParseError);

        var collectedBlocks = new ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>>(
            SymbolEqualityComparer.Default);
        var collectedRootOps = new ConcurrentDictionary<SyntaxNode, IOperation>(
            SyntaxNodeReferenceComparer.Instance);
        var collectedModels = new ConcurrentDictionary<SyntaxTree, SemanticModel>();
        var collector = new OperationBlockCollectorAnalyzer(
            collectedBlocks,
            collectedRootOps,
            collectedModels);
        var withAnalyzers = compilation.WithAnalyzers([collector], SinglePassAnalysisOptions);

#pragma warning disable VSTHRD002 // CompilationWithAnalyzers only exposes an async entry point; CudaTranspiler.Transpile is synchronous.
        var allDiagnostics = withAnalyzers.GetAllDiagnosticsAsync(CancellationToken.None).GetAwaiter().GetResult();
#pragma warning restore VSTHRD002

        var visibleDiagnostics = FilterVisibleDiagnostics(
            allDiagnostics,
            out var hasCompilerErrors,
            out var hasMissingReferenceError);

        var effectiveCompilation = GetAnalyzedCompilation(collectedModels, withAnalyzers, compilation);

        return new CudaCompilationAnalysis(
            effectiveCompilation,
            visibleDiagnostics,
            hasCompilerErrors,
            hasMissingReferenceError,
            collectedBlocks,
            collectedRootOps,
            singleTree: null,
            singleModel: null,
            semanticModels: null,
            concurrentSemanticModels: collectedModels);
    }

    public static ImmutableArray<Diagnostic> GetVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        if (TryGetChunkedVisibleCompilerDiagnostics(
            compilation,
            out var chunkedDiagnostics,
            out hasCompilerErrors,
            out hasMissingReferenceError))
        {
            return chunkedDiagnostics;
        }

        return FilterVisibleDiagnostics(
            compilation.GetDiagnostics(),
            out hasCompilerErrors,
            out hasMissingReferenceError);
    }

    public static bool TryPrepareChunkedDiagnostics(
        CSharpCompilation compilation,
        out ChunkedDiagnosticsPlan plan)
    {
        if (!CanUseChunkedMethodBodyDiagnostics(compilation, out var chunks))
        {
            plan = null!;
            return false;
        }

        var parseDiagnostics = GetParseDiagnosticsFast(compilation);
        if (ContainsErrorDiagnostic(parseDiagnostics))
        {
            plan = null!;
            return false;
        }

        plan = new ChunkedDiagnosticsPlan(compilation, parseDiagnostics, chunks);
        return true;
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

    public static CudaCompilationAnalysis Analyze(CSharpCompilation compilation) =>
        AnalyzeWithFullDiagnostics(compilation);

    public bool TryGetOperationBlocks(ISymbol symbol, out ImmutableArray<IOperation> operationBlocks)
    {
        if (blocksBySymbol is null)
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
        if (rootOpsBySyntax is null)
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
        if (concurrentSemanticModels is not null)
        {
            return concurrentSemanticModels.GetOrAdd(
                tree,
                static (syntaxTree, targetCompilation) =>
                    targetCompilation.GetSemanticModel(syntaxTree, ignoreAccessibility: false),
                compilation);
        }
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

    private static ImmutableArray<Diagnostic> GetParseDiagnosticsFast(CSharpCompilation compilation) =>
        AnyTreeContainsParseDiagnostics(compilation)
            ? compilation.GetParseDiagnostics()
            : [];

    private static bool TryGetChunkedVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        out ImmutableArray<Diagnostic> visibleDiagnostics,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        if (!TryPrepareChunkedDiagnostics(compilation, out var plan))
        {
            visibleDiagnostics = [];
            hasCompilerErrors = false;
            hasMissingReferenceError = false;
            return false;
        }

        plan.ExecuteAll();
        visibleDiagnostics = plan.Complete(out hasCompilerErrors, out hasMissingReferenceError);
        return true;
    }

    private static bool CanUseChunkedMethodBodyDiagnostics(
        CSharpCompilation compilation,
        out List<DiagnosticChunk> chunks)
    {
        chunks = null!;
        if (Environment.ProcessorCount < 2 ||
            compilation.Options.OutputKind != OutputKind.DynamicallyLinkedLibrary ||
            compilation.SyntaxTrees.Length == 0)
        {
            return false;
        }

        if (IsDiagnosticPotentiallyVisible(compilation, "CS8019") ||
            IsDiagnosticPotentiallyVisible(compilation, "CS8933"))
        {
            return false;
        }

        var cs0649GloballySuppressed = IsCs0649GloballySuppressed(compilation);
        var substantiveTrees = 0;
        var hasChunkableTree = false;
        var treeSpans = new List<(SyntaxTree Tree, List<TextSpan> Spans, long TotalLength)>(compilation.SyntaxTrees.Length);

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax root)
                return false;
            if (!IsTreeEligibleForChunking(root, cs0649GloballySuppressed))
                return false;

            var spans = new List<TextSpan>();
            CollectMemberOnlySpans(root, spans);
            long totalLength = 0;
            foreach (ref readonly var span in CollectionsMarshal.AsSpan(spans))
                totalLength += span.Length;

            if (totalLength >= SubstantiveTreeLength)
            {
                substantiveTrees++;
                if (substantiveTrees > MaxSubstantiveTreesForChunking)
                    return false;
            }
            if ((totalLength >= TwoChunkLowSpanTreeLength && spans.Count >= 2) ||
                (totalLength >= MinChunkedTreeLength && spans.Count >= 4))
            {
                hasChunkableTree = true;
            }

            if (spans.Count > 0)
                treeSpans.Add((tree, spans, totalLength));
        }

        if (!hasChunkableTree)
            return false;

        chunks = BuildDiagnosticChunks(compilation, treeSpans);
        return chunks.Count >= 2;
    }

    private static bool IsDiagnosticPotentiallyVisible(CSharpCompilation compilation, string diagnosticId)
    {
        if (compilation.Options.SpecificDiagnosticOptions.TryGetValue(diagnosticId, out var specific) &&
            IsVisibleReportDiagnostic(specific))
        {
            return true;
        }

        if (compilation.Options.SyntaxTreeOptionsProvider is not { } provider)
            return false;

        if (provider.TryGetGlobalDiagnosticValue(diagnosticId, CancellationToken.None, out var globalOption) &&
            IsVisibleReportDiagnostic(globalOption))
        {
            return true;
        }

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (provider.TryGetDiagnosticValue(tree, diagnosticId, CancellationToken.None, out var treeOption) &&
                IsVisibleReportDiagnostic(treeOption))
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsCs0649GloballySuppressed(CSharpCompilation compilation)
    {
        var suppressed = compilation.Options.WarningLevel == 0;
        if (compilation.Options.SpecificDiagnosticOptions.TryGetValue("CS0649", out var specific))
        {
            if (specific == ReportDiagnostic.Suppress)
                suppressed = true;
            else if (specific != ReportDiagnostic.Default)
                return false;
        }

        if (!suppressed)
            return false;

        if (compilation.Options.SyntaxTreeOptionsProvider is not { } provider)
            return true;

        if (provider.TryGetGlobalDiagnosticValue("CS0649", CancellationToken.None, out var globalOption) &&
            globalOption is not (ReportDiagnostic.Default or ReportDiagnostic.Suppress or ReportDiagnostic.Hidden))
        {
            return false;
        }

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (provider.TryGetDiagnosticValue(tree, "CS0649", CancellationToken.None, out var treeOption) &&
                treeOption is not (ReportDiagnostic.Default or ReportDiagnostic.Suppress or ReportDiagnostic.Hidden))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsVisibleReportDiagnostic(ReportDiagnostic option) =>
        option is ReportDiagnostic.Error or ReportDiagnostic.Warn or ReportDiagnostic.Info;

    private static bool IsTreeEligibleForChunking(CompilationUnitSyntax root, bool cs0649GloballySuppressed)
    {
        if (HasInterceptsLocationAttribute(root.AttributeLists))
            return false;

        var scanState = new TreeScanState(root, cs0649GloballySuppressed);
        return CanUseChunkedMembers(root.Members, enclosingAllPublic: true, ref scanState);
    }

    private static bool CanUseChunkedMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        bool enclosingAllPublic,
        ref TreeScanState state)
    {
        foreach (var member in members)
        {
            if (HasInterceptsLocationAttribute(member.AttributeLists))
                return false;

            switch (member)
            {
                case GlobalStatementSyntax:
                case EventDeclarationSyntax:
                case EventFieldDeclarationSyntax:
                case ConstructorDeclarationSyntax:
                    return false;
                case BaseNamespaceDeclarationSyntax namespaceDeclaration:
                    if (!CanUseChunkedMembers(namespaceDeclaration.Members, enclosingAllPublic, ref state))
                        return false;
                    break;
                case TypeDeclarationSyntax typeDeclaration:
                    if (typeDeclaration.ParameterList is not null)
                        return false;
                    var childAllPublic = enclosingAllPublic &&
                        HasModifier(typeDeclaration.Modifiers, SyntaxKind.PublicKeyword);
                    if (!CanUseChunkedMembers(typeDeclaration.Members, childAllPublic, ref state))
                        return false;
                    break;
                case FieldDeclarationSyntax field:
                    if (!CanUseChunkedField(field, enclosingAllPublic, ref state))
                        return false;
                    break;
            }
        }

        return true;
    }

    private static bool CanUseChunkedField(
        FieldDeclarationSyntax field,
        bool enclosingAllPublic,
        ref TreeScanState state)
    {
        if (HasModifier(field.Modifiers, SyntaxKind.ConstKeyword))
            return true;

        var isPublic = HasModifier(field.Modifiers, SyntaxKind.PublicKeyword);
        var isInternal = !isPublic && HasModifier(field.Modifiers, SyntaxKind.InternalKeyword);
        if (!isPublic && !isInternal)
            return false;

        if (enclosingAllPublic && isPublic)
            return true;

        foreach (var variable in field.Declaration.Variables)
        {
            if (!IsCs0649SuppressedAt(variable.SpanStart, ref state))
                return false;
        }

        return true;
    }

    private static bool HasModifier(SyntaxTokenList modifiers, SyntaxKind kind)
    {
        foreach (var token in modifiers)
        {
            if (token.RawKind == (int)kind)
                return true;
        }
        return false;
    }

    private static bool HasInterceptsLocationAttribute(SyntaxList<AttributeListSyntax> attributeLists)
    {
        foreach (var list in attributeLists)
        {
            foreach (var attribute in list.Attributes)
            {
                if (NameContainsInterceptsLocation(attribute.Name))
                    return true;
            }
        }
        return false;
    }

    private static bool NameContainsInterceptsLocation(NameSyntax name) => name switch
    {
        IdentifierNameSyntax identifier => identifier.Identifier.ValueText.Contains(
            "InterceptsLocation",
            StringComparison.Ordinal),
        GenericNameSyntax generic => generic.Identifier.ValueText.Contains(
            "InterceptsLocation",
            StringComparison.Ordinal),
        QualifiedNameSyntax qualified => NameContainsInterceptsLocation(qualified.Right) ||
            NameContainsInterceptsLocation(qualified.Left),
        AliasQualifiedNameSyntax aliasQualified => NameContainsInterceptsLocation(aliasQualified.Name),
        _ => name.ToString().Contains("InterceptsLocation", StringComparison.Ordinal)
    };

    private static bool IsCs0649SuppressedAt(int position, ref TreeScanState state)
    {
        if (state.Cs0649GloballySuppressed)
            return true;

        var directives = state.GetDirectives();
        if (directives is null)
            return false;

        var suppressed = false;
        foreach (ref readonly var directive in CollectionsMarshal.AsSpan(directives))
        {
            if (directive.Position > position)
                break;
            suppressed = directive.IsDisable;
        }
        return suppressed;
    }

    private static List<Cs0649Directive>? CollectCs0649Directives(CompilationUnitSyntax root)
    {
        if (!root.ContainsDirectives)
            return null;

        List<Cs0649Directive>? directives = null;
        foreach (var trivia in root.DescendantTrivia(static node => node.ContainsDirectives, descendIntoTrivia: true))
        {
            if (trivia.RawKind != (int)SyntaxKind.PragmaWarningDirectiveTrivia ||
                trivia.GetStructure() is not PragmaWarningDirectiveTriviaSyntax pragma ||
                !pragma.IsActive ||
                !PragmaAffectsCs0649(pragma))
            {
                continue;
            }

            directives ??= [];
            directives.Add(new Cs0649Directive(
                pragma.SpanStart,
                pragma.DisableOrRestoreKeyword.RawKind == (int)SyntaxKind.DisableKeyword));
        }

        return directives;
    }

    private static bool PragmaAffectsCs0649(PragmaWarningDirectiveTriviaSyntax pragma)
    {
        if (pragma.ErrorCodes.Count == 0)
            return true;

        foreach (var errorCode in pragma.ErrorCodes)
        {
            switch (errorCode)
            {
                case IdentifierNameSyntax identifier
                    when string.Equals(identifier.Identifier.ValueText, "CS0649", StringComparison.OrdinalIgnoreCase):
                    return true;
                case LiteralExpressionSyntax literal
                    when literal.Token.Value is int number && number == 649:
                    return true;
            }
        }

        return false;
    }

    private static void CollectMemberOnlySpans(CompilationUnitSyntax root, List<TextSpan> spans)
    {
        foreach (var attributeList in root.AttributeLists)
            AddNonEmptySpan(attributeList.Span, spans);
        CollectMemberListSpans(root.Members, spans);
    }

    private static void CollectMemberListSpans(SyntaxList<MemberDeclarationSyntax> members, List<TextSpan> spans)
    {
        foreach (var member in members)
        {
            switch (member)
            {
                case BaseNamespaceDeclarationSyntax namespaceDeclaration:
                    CollectMemberListSpans(namespaceDeclaration.Members, spans);
                    break;
                case TypeDeclarationSyntax typeDeclaration:
                    foreach (var attributeList in typeDeclaration.AttributeLists)
                        AddNonEmptySpan(attributeList.Span, spans);
                    CollectMemberListSpans(typeDeclaration.Members, spans);
                    break;
                default:
                    AddNonEmptySpan(member.Span, spans);
                    break;
            }
        }
    }

    private static void AddNonEmptySpan(TextSpan span, List<TextSpan> spans)
    {
        if (!span.IsEmpty)
            spans.Add(span);
    }

    private static List<DiagnosticChunk> BuildDiagnosticChunks(
        CSharpCompilation compilation,
        List<(SyntaxTree Tree, List<TextSpan> Spans, long TotalLength)> treeSpans)
    {
        var chunks = new List<DiagnosticChunk>(8);
        foreach (var (tree, spans, totalLength) in treeSpans)
        {
            var model = compilation.GetSemanticModel(tree, ignoreAccessibility: false);
            var targetChunks = GetTargetChunkCount(totalLength, spans.Count);
            AddBalancedChunks(model, spans, totalLength, targetChunks, chunks);
        }
        return chunks;
    }

    private static int GetTargetChunkCount(long totalLength, int spanCount)
    {
        if (totalLength >= LargeChunkTreeLength)
            return Math.Min(Math.Max(4, Environment.ProcessorCount * 2), spanCount);
        if (totalLength >= MediumChunkTreeLength)
            return Math.Min(Math.Max(2, Environment.ProcessorCount), spanCount);
        if (totalLength >= TwoChunkLowSpanTreeLength || (totalLength >= MinChunkedTreeLength && spanCount >= 4))
            return Math.Min(2, spanCount);
        return 1;
    }

    private static void AddBalancedChunks(
        SemanticModel model,
        List<TextSpan> spans,
        long totalLength,
        int targetChunks,
        List<DiagnosticChunk> chunks)
    {
        var remainingLength = totalLength;
        var remainingChunks = targetChunks;
        var index = 0;

        while (index < spans.Count && remainingChunks > 0)
        {
            if (remainingChunks == 1)
            {
                chunks.Add(new DiagnosticChunk(
                    model,
                    TextSpan.FromBounds(spans[index].Start, spans[^1].End)));
                return;
            }

            var target = remainingLength / remainingChunks;
            var maxEndExclusive = spans.Count - (remainingChunks - 1);
            var chunkStart = spans[index].Start;
            var chunkEnd = spans[index].End;
            long chunkLength = spans[index].Length;
            index++;

            while (index < maxEndExclusive && chunkLength * 2 + spans[index].Length <= target * 2)
            {
                chunkEnd = spans[index].End;
                chunkLength += spans[index].Length;
                index++;
            }

            chunks.Add(new DiagnosticChunk(model, TextSpan.FromBounds(chunkStart, chunkEnd)));
            remainingLength -= chunkLength;
            remainingChunks--;
        }
    }

    private static bool ContainsErrorDiagnostic(ImmutableArray<Diagnostic> diagnostics)
    {
        foreach (var diagnostic in diagnostics)
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                return true;
        }
        return false;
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
            blocksBySymbol: null,
            rootOpsBySyntax: null,
            singleTree: null,
            singleModel: null,
            semanticModels: null,
            concurrentSemanticModels: null);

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
            blocksBySymbol: null,
            rootOpsBySyntax: null,
            singleTree,
            singleModel,
            semanticModels,
            concurrentSemanticModels: null);
    }

    private static CSharpCompilation GetAnalyzedCompilation(
        ConcurrentDictionary<SyntaxTree, SemanticModel> collectedModels,
        CompilationWithAnalyzers withAnalyzers,
        CSharpCompilation fallback)
    {
        foreach (var (_, model) in collectedModels)
        {
            if (model.Compilation is CSharpCompilation modelCompilation)
                return modelCompilation;
        }
        return withAnalyzers.Compilation as CSharpCompilation ?? fallback;
    }

    private static void TryIndexExpressionBodyValue(
        IBlockOperation expressionBody,
        ConcurrentDictionary<SyntaxNode, IOperation> rootOpsBySyntax)
    {
        if (expressionBody.Operations.Length != 1)
            return;
        if (expressionBody.Operations[0] is IReturnOperation { ReturnedValue: { } returned })
            TryIndexNonImplicitExpression(returned, expressionBody.Syntax, rootOpsBySyntax);
        else if (expressionBody.Operations[0] is IExpressionStatementOperation { Operation: { } expression })
            TryIndexNonImplicitExpression(expression, expressionBody.Syntax, rootOpsBySyntax);
    }

    private static void TryIndexNonImplicitExpression(
        IOperation candidate,
        SyntaxNode containerSyntax,
        ConcurrentDictionary<SyntaxNode, IOperation> rootOpsBySyntax)
    {
        var current = candidate;
        var syntax = current.Syntax;
        while (current.IsImplicit)
        {
            IOperation? next = null;
            foreach (var child in current.ChildOperations)
            {
                if (ReferenceEquals(child.Syntax, syntax))
                {
                    next = child;
                    break;
                }
            }
            if (next is null)
                return;
            current = next;
        }

        if (!ReferenceEquals(current.Syntax, containerSyntax))
            _ = rootOpsBySyntax.TryAdd(current.Syntax, current);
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

    private static DiagnosticKey CreateDiagnosticKey(Diagnostic diagnostic) =>
        new(
            diagnostic.Id,
            diagnostic.Severity,
            diagnostic.Location.SourceTree,
            diagnostic.Location.SourceSpan,
            diagnostic.GetMessage(CultureInfo.InvariantCulture));

    internal sealed class ChunkedDiagnosticsPlan
    {
        private readonly CSharpCompilation compilation;
        private readonly ImmutableArray<Diagnostic> parseDiagnostics;
        private readonly List<DiagnosticChunk> chunks;
        private readonly ImmutableArray<Diagnostic>[] chunkResults;
        private ImmutableArray<Diagnostic> declarationDiagnostics;
        private int declarationDone;
        private int completed;
        private ImmutableArray<Diagnostic> completedDiagnostics;
        private bool completedHasErrors;
        private bool completedHasMissingRef;

        internal ChunkedDiagnosticsPlan(
            CSharpCompilation compilation,
            ImmutableArray<Diagnostic> parseDiagnostics,
            List<DiagnosticChunk> chunks)
        {
            this.compilation = compilation;
            this.parseDiagnostics = parseDiagnostics;
            this.chunks = chunks;
            chunkResults = new ImmutableArray<Diagnostic>[chunks.Count];
        }

        public int ChunkCount => chunks.Count;

        public void RunDeclarationDiagnostics()
        {
            if (Interlocked.Exchange(ref declarationDone, 1) == 0)
                declarationDiagnostics = compilation.GetDeclarationDiagnostics();
        }

        public void RunChunk(int index)
        {
            var chunk = chunks[index];
            chunkResults[index] = chunk.Model.GetMethodBodyDiagnostics(chunk.Span);
        }

        public void ExecuteAll()
        {
            RunDeclarationDiagnostics();
            _ = Parallel.For(
                0,
                chunks.Count,
                new ParallelOptions
                {
                    MaxDegreeOfParallelism = Math.Min(chunks.Count, Environment.ProcessorCount)
                },
                RunChunk);
        }

        public ImmutableArray<Diagnostic> Complete(
            out bool hasCompilerErrors,
            out bool hasMissingReferenceError)
        {
            if (Volatile.Read(ref completed) != 0)
            {
                hasCompilerErrors = completedHasErrors;
                hasMissingReferenceError = completedHasMissingRef;
                return completedDiagnostics;
            }

            if (Volatile.Read(ref declarationDone) == 0)
                RunDeclarationDiagnostics();

            var collector = new DiagnosticCollector();
            if (!parseDiagnostics.IsDefaultOrEmpty)
                collector.AppendBatch(parseDiagnostics);
            if (!declarationDiagnostics.IsDefaultOrEmpty)
                collector.AppendBatch(declarationDiagnostics);
            foreach (var batch in chunkResults)
            {
                if (!batch.IsDefaultOrEmpty)
                    collector.AppendBatch(batch);
            }

            completedDiagnostics = collector.ToImmutable(
                out completedHasErrors,
                out completedHasMissingRef);
            Volatile.Write(ref completed, 1);

            hasCompilerErrors = completedHasErrors;
            hasMissingReferenceError = completedHasMissingRef;
            return completedDiagnostics;
        }
    }

    private readonly record struct Cs0649Directive(int Position, bool IsDisable);

    internal readonly record struct DiagnosticChunk(SemanticModel Model, TextSpan Span);

    private readonly record struct DiagnosticKey(
        string Id,
        DiagnosticSeverity Severity,
        SyntaxTree? Tree,
        TextSpan Span,
        string Message);

    private struct TreeScanState(CompilationUnitSyntax root, bool cs0649GloballySuppressed)
    {
        private bool directivesLoaded;
        private List<Cs0649Directive>? directives;

        public bool Cs0649GloballySuppressed { get; } = cs0649GloballySuppressed;

        public List<Cs0649Directive>? GetDirectives()
        {
            if (!directivesLoaded)
            {
                directives = CollectCs0649Directives(root);
                directivesLoaded = true;
            }
            return directives;
        }
    }

    private struct DiagnosticCollector
    {
        private ImmutableArray<Diagnostic> singleBatch;
        private ImmutableArray<Diagnostic>.Builder? builder;
        private HashSet<DiagnosticKey>? seenKeys;
        private bool hasErrors;
        private bool hasMissingRef;

        public void AppendBatch(ImmutableArray<Diagnostic> batch)
        {
            if (batch.IsEmpty)
                return;

            var visible = FilterVisibleDiagnostics(batch, out var batchErrors, out var batchMissingRef);
            if (visible.IsEmpty)
                return;

            hasErrors |= batchErrors;
            hasMissingRef |= batchMissingRef;

            if (builder is null && singleBatch.IsDefault)
            {
                singleBatch = visible;
                return;
            }

            if (builder is null)
            {
                builder = ImmutableArray.CreateBuilder<Diagnostic>(singleBatch.Length + visible.Length);
                seenKeys = [];
                foreach (var prior in singleBatch)
                {
                    builder.Add(prior);
                    _ = seenKeys.Add(CreateDiagnosticKey(prior));
                }
                singleBatch = default;
            }

            List<DiagnosticKey>? batchNewKeys = null;
            foreach (var diagnostic in visible)
            {
                var key = CreateDiagnosticKey(diagnostic);
                if (seenKeys!.Contains(key))
                    continue;
                builder.Add(diagnostic);
                (batchNewKeys ??= []).Add(key);
            }

            if (batchNewKeys is not null)
            {
                foreach (ref readonly var key in CollectionsMarshal.AsSpan(batchNewKeys))
                    _ = seenKeys!.Add(key);
            }
        }

        public readonly ImmutableArray<Diagnostic> ToImmutable(
            out bool hasCompilerErrors,
            out bool hasMissingReferenceError)
        {
            hasCompilerErrors = hasErrors;
            hasMissingReferenceError = hasMissingRef;
            if (builder is not null)
                return builder.ToImmutable();
            return singleBatch.IsDefault ? [] : singleBatch;
        }
    }

#pragma warning disable RS1001, RS1036, RS1041, RS2000 // Internal-only CompilationWithAnalyzers collector; intentionally omits [DiagnosticAnalyzer] so csc never instantiates it from build/compiler/Supprocom.CSharp2CUDA.dll.
    private sealed class OperationBlockCollectorAnalyzer(
        ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol,
        ConcurrentDictionary<SyntaxNode, IOperation> rootOpsBySyntax,
        ConcurrentDictionary<SyntaxTree, SemanticModel> semanticModels) : DiagnosticAnalyzer
    {
        private static readonly DiagnosticDescriptor CollectorDescriptor = new(
            id: "CS2CUDAINTERNAL",
            title: "Operation block collector",
            messageFormat: "Internal operation collector",
            category: "Supprocom.CSharp2CUDA",
            defaultSeverity: DiagnosticSeverity.Hidden,
            isEnabledByDefault: true,
            customTags: [WellKnownDiagnosticTags.NotConfigurable]);
#pragma warning restore RS1001, RS1036, RS1041, RS2000

        private static readonly ImmutableArray<DiagnosticDescriptor> SupportedDiagnosticsArray = [CollectorDescriptor];

        public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics => SupportedDiagnosticsArray;

        public override void Initialize(AnalysisContext context)
        {
            context.ConfigureGeneratedCodeAnalysis(
                GeneratedCodeAnalysisFlags.Analyze | GeneratedCodeAnalysisFlags.ReportDiagnostics);
            context.EnableConcurrentExecution();
            context.RegisterOperationBlockAction(OnOperationBlock);
        }

        private void OnOperationBlock(OperationBlockAnalysisContext context)
        {
            var owningSymbol = context.OwningSymbol;
            var blocks = context.OperationBlocks;
            blocksBySymbol[owningSymbol] = blocks;
            if (owningSymbol is IMethodSymbol method)
            {
                if (!SymbolEqualityComparer.Default.Equals(method, method.OriginalDefinition))
                    _ = blocksBySymbol.TryAdd(method.OriginalDefinition, blocks);
                if (method.PartialDefinitionPart is { } partialDefinition)
                    _ = blocksBySymbol.TryAdd(partialDefinition, blocks);
            }

            foreach (var operation in blocks)
                IndexOperationBlock(operation);
        }

        private void IndexOperationBlock(IOperation operation)
        {
            if (operation.SemanticModel is { } model)
                _ = semanticModels.TryAdd(operation.Syntax.SyntaxTree, model);

            _ = rootOpsBySyntax.TryAdd(operation.Syntax, operation);

            var top = operation;
            while (top.Parent is { } parent)
                top = parent;

            if (!ReferenceEquals(top, operation))
            {
                if (top.SemanticModel is { } topModel)
                    _ = semanticModels.TryAdd(top.Syntax.SyntaxTree, topModel);
                _ = rootOpsBySyntax.TryAdd(top.Syntax, top);
            }

            switch (top)
            {
                case IMethodBodyOperation methodBody:
                    IndexMethodBody(methodBody);
                    break;
                case IConstructorBodyOperation ctorBody:
                    IndexConstructorBody(ctorBody);
                    break;
                case IFieldInitializerOperation fieldInitializer:
                    TryIndexNonImplicitExpression(fieldInitializer.Value, fieldInitializer.Syntax, rootOpsBySyntax);
                    break;
                case IPropertyInitializerOperation propertyInitializer:
                    TryIndexNonImplicitExpression(propertyInitializer.Value, propertyInitializer.Syntax, rootOpsBySyntax);
                    break;
            }
        }

        private void IndexMethodBody(IMethodBodyOperation methodBody)
        {
            if (methodBody.BlockBody is { } blockBody)
                _ = rootOpsBySyntax.TryAdd(blockBody.Syntax, blockBody);
            if (methodBody.ExpressionBody is { } expressionBody)
            {
                _ = rootOpsBySyntax.TryAdd(expressionBody.Syntax, expressionBody);
                TryIndexExpressionBodyValue(expressionBody, rootOpsBySyntax);
            }
            if (methodBody.Syntax is MethodDeclarationSyntax or
                OperatorDeclarationSyntax or
                ConversionOperatorDeclarationSyntax or
                AccessorDeclarationSyntax)
            {
                _ = rootOpsBySyntax.TryAdd(methodBody.Syntax, methodBody);
            }
        }

        private void IndexConstructorBody(IConstructorBodyOperation ctorBody)
        {
            _ = rootOpsBySyntax.TryAdd(ctorBody.Syntax, ctorBody);
            if (ctorBody.BlockBody is { } blockBody)
                _ = rootOpsBySyntax.TryAdd(blockBody.Syntax, blockBody);
            if (ctorBody.ExpressionBody is { } expressionBody)
            {
                _ = rootOpsBySyntax.TryAdd(expressionBody.Syntax, expressionBody);
                TryIndexExpressionBodyValue(expressionBody, rootOpsBySyntax);
            }
            if (ctorBody.Initializer is { } initializer)
                _ = rootOpsBySyntax.TryAdd(initializer.Syntax, initializer);
        }
    }
}
