using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaCompilationAnalysis
{
    private const int MultiTreeChunkThreshold = 4;
    private const int LargeTreeSplitLength = 50_000;
    private const int TwoChunkLengthThreshold = 4_000;
    private const int MaxChunkLengthThreshold = 12_000;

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
        GetVisibleCompilerDiagnostics(
            compilation,
            modelAnalysis: null,
            out hasCompilerErrors,
            out hasMissingReferenceError);

    public static ImmutableArray<Diagnostic> GetVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        CudaCompilationAnalysis? modelAnalysis,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        if (!CanUseChunkedMethodBodyDiagnostics(compilation))
        {
            return FilterVisibleDiagnostics(
                compilation.GetDiagnostics(),
                out hasCompilerErrors,
                out hasMissingReferenceError);
        }

        return GetChunkedVisibleCompilerDiagnostics(
            compilation,
            modelAnalysis,
            out hasCompilerErrors,
            out hasMissingReferenceError);
    }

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
        var modelAnalysis = CreateForModels(targetCompilation);
        var visibleDiagnostics = GetVisibleCompilerDiagnostics(
            targetCompilation,
            modelAnalysis,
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
            modelAnalysis.singleTree,
            modelAnalysis.singleModel,
            modelAnalysis.semanticModels);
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

    private static bool CanUseChunkedMethodBodyDiagnostics(CSharpCompilation compilation)
    {
        if (compilation.Options.OutputKind != OutputKind.DynamicallyLinkedLibrary)
            return false;
        if (compilation.SyntaxTrees.Length == 0)
            return false;
        if (IsDiagnosticPotentiallyVisible(compilation, "CS8019") ||
            IsDiagnosticPotentiallyVisible(compilation, "CS8933"))
        {
            return false;
        }

        var cs0649GloballySuppressed = IsCs0649GloballySuppressed(compilation);
        foreach (var tree in compilation.SyntaxTrees)
        {
            if (tree.GetRoot() is not CompilationUnitSyntax root)
                return false;
            if (HasInterceptsLocationAttribute(root.AttributeLists))
                return false;

            var state = new TreeDiagnosticScanState(root, cs0649GloballySuppressed);
            if (!CanUseChunkedMembers(root.Members, enclosingAllPublic: true, ref state))
                return false;
        }

        return true;
    }

    private static bool IsDiagnosticPotentiallyVisible(CSharpCompilation compilation, string diagnosticId)
    {
        var options = compilation.Options;
        if (options.SpecificDiagnosticOptions.TryGetValue(diagnosticId, out var specificOption) &&
            IsVisibleReportDiagnostic(specificOption))
        {
            return true;
        }

        if (options.SyntaxTreeOptionsProvider is not { } provider)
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
        var options = compilation.Options;
        var hasSpecificOption = options.SpecificDiagnosticOptions.TryGetValue("CS0649", out var specificOption);
        if (hasSpecificOption && IsVisibleReportDiagnostic(specificOption))
            return false;

        var suppressed = options.WarningLevel == 0 ||
            (hasSpecificOption && specificOption == ReportDiagnostic.Suppress);
        if (!suppressed)
            return false;

        if (options.SyntaxTreeOptionsProvider is not { } provider)
            return true;

        if (provider.TryGetGlobalDiagnosticValue("CS0649", CancellationToken.None, out var globalOption) &&
            IsVisibleReportDiagnostic(globalOption))
        {
            return false;
        }

        foreach (var tree in compilation.SyntaxTrees)
        {
            if (provider.TryGetDiagnosticValue(tree, "CS0649", CancellationToken.None, out var treeOption) &&
                IsVisibleReportDiagnostic(treeOption))
            {
                return false;
            }
        }

        return true;
    }

    private static bool IsVisibleReportDiagnostic(ReportDiagnostic option) =>
        option is ReportDiagnostic.Error or ReportDiagnostic.Warn or ReportDiagnostic.Info;

    private static bool CanUseChunkedMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        bool enclosingAllPublic,
        ref TreeDiagnosticScanState state)
    {
        foreach (var member in members)
        {
            if (HasInterceptsLocationAttribute(member.AttributeLists))
                return false;

            if (member is GlobalStatementSyntax or EventDeclarationSyntax or EventFieldDeclarationSyntax)
                return false;

            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                if (!CanUseChunkedMembers(namespaceDeclaration.Members, enclosingAllPublic, ref state))
                    return false;
                continue;
            }

            if (member is TypeDeclarationSyntax typeDeclaration)
            {
                if (typeDeclaration.ParameterList is not null)
                    return false;
                var childAllPublic = enclosingAllPublic && HasModifier(typeDeclaration.Modifiers, SyntaxKind.PublicKeyword);
                if (!CanUseChunkedMembers(typeDeclaration.Members, childAllPublic, ref state))
                    return false;
                continue;
            }

            if (member is FieldDeclarationSyntax field &&
                !CanUseChunkedField(field, enclosingAllPublic, ref state))
            {
                return false;
            }
        }

        return true;
    }

    private static bool CanUseChunkedField(
        FieldDeclarationSyntax field,
        bool enclosingAllPublic,
        ref TreeDiagnosticScanState state)
    {
        if (HasModifier(field.Modifiers, SyntaxKind.ConstKeyword))
            return true;

        var isPublic = HasModifier(field.Modifiers, SyntaxKind.PublicKeyword);
        if (!isPublic && !HasModifier(field.Modifiers, SyntaxKind.InternalKeyword))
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

    private static bool HasModifier(SyntaxTokenList modifiers, SyntaxKind kind) =>
        modifiers.Any(kind);

    private static bool HasInterceptsLocationAttribute(SyntaxList<AttributeListSyntax> attributeLists)
    {
        foreach (var attributeList in attributeLists)
        {
            foreach (var attribute in attributeList.Attributes)
            {
                if (NameContainsInterceptsLocation(attribute.Name))
                    return true;
            }
        }

        return false;
    }

    private static bool NameContainsInterceptsLocation(NameSyntax name) =>
        name switch
        {
            SimpleNameSyntax simple =>
                simple.Identifier.ValueText.Contains("InterceptsLocation", StringComparison.Ordinal),
            QualifiedNameSyntax qualified =>
                NameContainsInterceptsLocation(qualified.Right) ||
                NameContainsInterceptsLocation(qualified.Left),
            AliasQualifiedNameSyntax aliasQualified =>
                NameContainsInterceptsLocation(aliasQualified.Name),
            _ => name.ToString().Contains("InterceptsLocation", StringComparison.Ordinal)
        };

    private static bool IsCs0649SuppressedAt(int position, ref TreeDiagnosticScanState state)
    {
        if (state.Cs0649GloballySuppressed)
            return true;

        if (!state.DirectivesCollected)
        {
            state.DirectivesCollected = true;
            if (state.Root.ContainsDirectives)
                state.Cs0649Directives = CollectCs0649Directives(state.Root);
        }

        if (state.Cs0649Directives is not { Count: > 0 } directives)
            return false;

        var suppressed = false;
        foreach (ref readonly var directive in CollectionsMarshal.AsSpan(directives))
        {
            if (directive.Position >= position)
                break;
            suppressed = directive.IsDisable;
        }

        return suppressed;
    }

    private static List<Cs0649Directive>? CollectCs0649Directives(CompilationUnitSyntax root)
    {
        List<Cs0649Directive>? directives = null;
        foreach (var trivia in root.DescendantTrivia(static node => node.ContainsDirectives, descendIntoTrivia: true))
        {
            if (!trivia.IsKind(SyntaxKind.PragmaWarningDirectiveTrivia) ||
                trivia.GetStructure() is not PragmaWarningDirectiveTriviaSyntax { IsActive: true } pragma)
            {
                continue;
            }

            if (!PragmaAffectsCs0649(pragma))
                continue;

            var isDisable = pragma.DisableOrRestoreKeyword.IsKind(SyntaxKind.DisableKeyword);
            if (!isDisable && !pragma.DisableOrRestoreKeyword.IsKind(SyntaxKind.RestoreKeyword))
                continue;

            directives ??= [];
            directives.Add(new Cs0649Directive(trivia.SpanStart, isDisable));
        }

        return directives;
    }

    private static bool PragmaAffectsCs0649(PragmaWarningDirectiveTriviaSyntax pragma)
    {
        if (pragma.ErrorCodes.Count == 0)
            return true;

        foreach (var errorCode in pragma.ErrorCodes)
        {
            if (errorCode is IdentifierNameSyntax identifier &&
                string.Equals(identifier.Identifier.ValueText, "CS0649", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }

            if (errorCode is LiteralExpressionSyntax { Token.Value: int numericCode } &&
                numericCode == 649)
            {
                return true;
            }
        }

        return false;
    }

    private static ImmutableArray<Diagnostic> GetChunkedVisibleCompilerDiagnostics(
        CSharpCompilation compilation,
        CudaCompilationAnalysis? modelAnalysis,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        var parseDiagnostics = compilation.GetParseDiagnostics();
        if (ContainsErrorDiagnostic(parseDiagnostics))
        {
            return FilterVisibleDiagnostics(
                compilation.GetDiagnostics(),
                out hasCompilerErrors,
                out hasMissingReferenceError);
        }

        var declarationDiagnostics = compilation.GetDeclarationDiagnostics();
        var chunks = CollectDiagnosticChunks(compilation, modelAnalysis);
        var collector = new DiagnosticCollector();
        collector.AppendBatch(parseDiagnostics);
        collector.AppendBatch(declarationDiagnostics);
        AppendChunkDiagnostics(chunks, ref collector);

        hasCompilerErrors = collector.HasCompilerErrors;
        hasMissingReferenceError = collector.HasMissingReferenceError;
        return collector.ToImmutable();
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

    private static List<DiagnosticChunk> CollectDiagnosticChunks(
        CSharpCompilation compilation,
        CudaCompilationAnalysis? modelAnalysis)
    {
        var syntaxTrees = compilation.SyntaxTrees;
        var chunks = new List<DiagnosticChunk>(Math.Max(syntaxTrees.Length, Environment.ProcessorCount));
        var reusableSpans = new List<TextSpan>();

        foreach (var tree in syntaxTrees)
            BuildChunksForTree(tree, compilation, modelAnalysis, syntaxTrees.Length, reusableSpans, chunks);

        return chunks;
    }

    private static void BuildChunksForTree(
        SyntaxTree tree,
        CSharpCompilation compilation,
        CudaCompilationAnalysis? modelAnalysis,
        int treeCount,
        List<TextSpan> reusableSpans,
        List<DiagnosticChunk> chunks)
    {
        if (tree.GetRoot() is not CompilationUnitSyntax root)
            return;

        reusableSpans.Clear();
        CollectLeafSpans(root, reusableSpans);
        if (reusableSpans.Count == 0)
            return;

        var spanSlice = CollectionsMarshal.AsSpan(reusableSpans);
        var totalLength = 0L;
        foreach (ref readonly var span in spanSlice)
            totalLength += span.Length;

        var model = modelAnalysis is not null
            ? modelAnalysis.GetSemanticModel(tree)
            : compilation.GetSemanticModel(tree, ignoreAccessibility: false);

        var targetChunks = ComputeTargetChunkCount(treeCount, totalLength, spanSlice.Length);
        if (targetChunks <= 1)
        {
            chunks.Add(new DiagnosticChunk(model, TextSpan.FromBounds(spanSlice[0].Start, spanSlice[^1].End)));
            return;
        }

        AddBalancedChunks(model, spanSlice, totalLength, targetChunks, chunks);
    }

    private static void CollectLeafSpans(CompilationUnitSyntax root, List<TextSpan> spans)
    {
        foreach (var attributeList in root.AttributeLists)
            AddNonEmptySpan(attributeList.Span, spans);

        CollectMemberLeafSpans(root.Members, spans);
    }

    private static void CollectMemberLeafSpans(
        SyntaxList<MemberDeclarationSyntax> members,
        List<TextSpan> spans)
    {
        foreach (var member in members)
        {
            if (member is BaseNamespaceDeclarationSyntax namespaceDeclaration)
            {
                CollectMemberLeafSpans(namespaceDeclaration.Members, spans);
                continue;
            }

            if (member is TypeDeclarationSyntax typeDeclaration)
            {
                CollectTypeLeafSpans(typeDeclaration, spans);
                continue;
            }

            AddNonEmptySpan(member.Span, spans);
        }
    }

    private static void CollectTypeLeafSpans(TypeDeclarationSyntax typeDeclaration, List<TextSpan> spans)
    {
        if (typeDeclaration.Members.Count == 0)
        {
            AddNonEmptySpan(typeDeclaration.Span, spans);
            return;
        }

        var headerEnd = typeDeclaration.OpenBraceToken.SpanStart > typeDeclaration.SpanStart
            ? typeDeclaration.OpenBraceToken.SpanStart
            : typeDeclaration.Identifier.Span.End;
        var coupledEnd = headerEnd;
        foreach (var member in typeDeclaration.Members)
        {
            if (IsConstructorCoupledMember(member) && member.Span.End > coupledEnd)
                coupledEnd = member.Span.End;
        }

        if (coupledEnd > typeDeclaration.SpanStart)
            spans.Add(TextSpan.FromBounds(typeDeclaration.SpanStart, coupledEnd));

        foreach (var member in typeDeclaration.Members)
        {
            if (member.SpanStart < coupledEnd)
                continue;

            if (member is TypeDeclarationSyntax nestedType)
                CollectTypeLeafSpans(nestedType, spans);
            else
                AddNonEmptySpan(member.Span, spans);
        }
    }

    private static bool IsConstructorCoupledMember(MemberDeclarationSyntax member) =>
        member is ConstructorDeclarationSyntax or PropertyDeclarationSyntax ||
        (member is FieldDeclarationSyntax field && !HasModifier(field.Modifiers, SyntaxKind.ConstKeyword));

    private static void AddNonEmptySpan(TextSpan span, List<TextSpan> spans)
    {
        if (!span.IsEmpty)
            spans.Add(span);
    }

    private static int ComputeTargetChunkCount(int treeCount, long totalLength, int spanCount)
    {
        if (spanCount <= 1)
            return spanCount;

        if (treeCount >= MultiTreeChunkThreshold)
            return totalLength > LargeTreeSplitLength ? Math.Min(2, spanCount) : 1;

        if (totalLength < TwoChunkLengthThreshold)
            return 1;

        if (totalLength < MaxChunkLengthThreshold)
            return Math.Min(2, spanCount);

        return Math.Min(Math.Max(2, Environment.ProcessorCount), spanCount);
    }

    private static void AddBalancedChunks(
        SemanticModel model,
        ReadOnlySpan<TextSpan> spans,
        long totalLength,
        int targetChunks,
        List<DiagnosticChunk> chunks)
    {
        var remainingLength = totalLength;
        var remainingChunks = targetChunks;
        var index = 0;

        while (index < spans.Length && remainingChunks > 0)
        {
            if (remainingChunks == 1)
            {
                chunks.Add(new DiagnosticChunk(
                    model,
                    TextSpan.FromBounds(spans[index].Start, spans[^1].End)));
                return;
            }

            var target = remainingLength / remainingChunks;
            var maxEndExclusive = spans.Length - (remainingChunks - 1);
            var chunkStart = spans[index].Start;
            var chunkEnd = spans[index].End;
            long chunkLength = spans[index].Length;
            index++;

            while (index < maxEndExclusive)
            {
                long nextLength = spans[index].Length;
                if (chunkLength * 2 + nextLength > target * 2)
                    break;

                chunkEnd = spans[index].End;
                chunkLength += nextLength;
                index++;
            }

            chunks.Add(new DiagnosticChunk(model, TextSpan.FromBounds(chunkStart, chunkEnd)));
            remainingLength -= chunkLength;
            remainingChunks--;
        }
    }

    private static void AppendChunkDiagnostics(
        List<DiagnosticChunk> chunks,
        ref DiagnosticCollector collector)
    {
        if (chunks.Count == 0)
            return;

        if (chunks.Count == 1)
        {
            var singleChunk = chunks[0];
            collector.AppendBatch(singleChunk.Model.GetMethodBodyDiagnostics(singleChunk.Span));
            return;
        }

        var chunkResults = new ImmutableArray<Diagnostic>[chunks.Count];
        _ = Parallel.For(
            0,
            chunks.Count,
            new ParallelOptions
            {
                MaxDegreeOfParallelism = Math.Min(chunks.Count, Environment.ProcessorCount)
            },
            index =>
            {
                var chunk = chunks[index];
                chunkResults[index] = chunk.Model.GetMethodBodyDiagnostics(chunk.Span);
            });

        foreach (var batch in chunkResults)
            collector.AppendBatch(batch);
    }

    private static DiagnosticKey CreateDiagnosticKey(Diagnostic diagnostic) =>
        new(
            diagnostic.Id,
            diagnostic.Severity,
            diagnostic.Location.SourceTree,
            diagnostic.Location.SourceSpan,
            diagnostic.GetMessage(CultureInfo.InvariantCulture));

    private static bool IsMissingReferenceDiagnostic(string diagnosticId) =>
        diagnosticId is "CS0012" or "CS0103" or "CS0234" or "CS0246" or "CS0518" or "CS0656" or "CS1061" or "CS1069" or "CS1705";

    private readonly record struct Cs0649Directive(int Position, bool IsDisable);

    private readonly record struct DiagnosticChunk(SemanticModel Model, TextSpan Span);

    private readonly record struct DiagnosticKey(
        string Id,
        DiagnosticSeverity Severity,
        SyntaxTree? SourceTree,
        TextSpan SourceSpan,
        string Message);

    private struct TreeDiagnosticScanState(
        CompilationUnitSyntax root,
        bool cs0649GloballySuppressed)
    {
        public CompilationUnitSyntax Root { get; } = root;

        public bool Cs0649GloballySuppressed { get; } = cs0649GloballySuppressed;

        public List<Cs0649Directive>? Cs0649Directives { get; set; }

        public bool DirectivesCollected { get; set; }
    }

    private struct DiagnosticCollector
    {
        private ImmutableArray<Diagnostic>.Builder? builder;
        private HashSet<DiagnosticKey>? priorBatchKeys;
        private int priorBatchEndIndex;

        public bool HasCompilerErrors { get; private set; }

        public bool HasMissingReferenceError { get; private set; }

        public void AppendBatch(ImmutableArray<Diagnostic> batch)
        {
            if (batch.IsEmpty)
                return;

            var batchStartIndex = builder?.Count ?? 0;
            foreach (var diagnostic in batch)
            {
                if (diagnostic.Severity == DiagnosticSeverity.Hidden)
                    continue;

                if (batchStartIndex > 0 && IsDuplicateFromPriorBatch(diagnostic, batchStartIndex))
                    continue;

                builder ??= ImmutableArray.CreateBuilder<Diagnostic>();
                builder.Add(diagnostic);
                if (diagnostic.Severity == DiagnosticSeverity.Error)
                {
                    HasCompilerErrors = true;
                    if (IsMissingReferenceDiagnostic(diagnostic.Id))
                        HasMissingReferenceError = true;
                }
            }
        }

        public readonly ImmutableArray<Diagnostic> ToImmutable() =>
            builder is null ? [] : builder.ToImmutable();

        private bool IsDuplicateFromPriorBatch(Diagnostic diagnostic, int batchStartIndex)
        {
            if (priorBatchKeys is null || priorBatchEndIndex < batchStartIndex)
            {
                priorBatchKeys ??= [];
                for (var index = priorBatchEndIndex; index < batchStartIndex; index++)
                    _ = priorBatchKeys.Add(CreateDiagnosticKey(builder![index]));
                priorBatchEndIndex = batchStartIndex;
            }

            return priorBatchKeys.Contains(CreateDiagnosticKey(diagnostic));
        }
    }
}
