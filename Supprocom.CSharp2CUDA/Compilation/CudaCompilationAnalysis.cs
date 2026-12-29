using System.Collections.Concurrent;
using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Compilation;

internal sealed class CudaCompilationAnalysis
{
    private static readonly CompilationWithAnalyzersOptions AnalysisOptions = new(
        options: new AnalyzerOptions([]),
        onAnalyzerException: null,
        concurrentAnalysis: true,
        logAnalyzerExecutionTime: false,
        reportSuppressedDiagnostics: false);

    private readonly CSharpCompilation compilation;
    private readonly ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol;
    private readonly ConcurrentDictionary<SyntaxNode, IOperation> rootOpsBySyntax;
    private readonly ConcurrentDictionary<SyntaxTree, SemanticModel> semanticModels;

    private CudaCompilationAnalysis(
        CSharpCompilation compilation,
        ImmutableArray<Diagnostic> visibleCompilerDiagnostics,
        bool hasCompilerErrors,
        bool hasMissingReferenceError,
        ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>> blocksBySymbol,
        ConcurrentDictionary<SyntaxNode, IOperation> rootOpsBySyntax,
        ConcurrentDictionary<SyntaxTree, SemanticModel> semanticModels)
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

    public static CudaCompilationAnalysis Analyze(CSharpCompilation compilation)
    {
        var parseDiagnostics = FilterVisibleDiagnostics(
            compilation.GetParseDiagnostics(),
            out var hasParseError,
            out var hasMissingReferenceParseError);
        if (hasParseError)
        {
            return new CudaCompilationAnalysis(
                compilation,
                parseDiagnostics,
                hasCompilerErrors: true,
                hasMissingReferenceError: hasMissingReferenceParseError,
                blocksBySymbol: new ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>>(SymbolEqualityComparer.Default),
                rootOpsBySyntax: new ConcurrentDictionary<SyntaxNode, IOperation>(),
                semanticModels: new ConcurrentDictionary<SyntaxTree, SemanticModel>());
        }

        var collectedBlocks = new ConcurrentDictionary<ISymbol, ImmutableArray<IOperation>>(SymbolEqualityComparer.Default);
        var collectedRootOps = new ConcurrentDictionary<SyntaxNode, IOperation>();
        var collectedModels = new ConcurrentDictionary<SyntaxTree, SemanticModel>();
        var collector = new OperationBlockCollectorAnalyzer(collectedBlocks, collectedRootOps, collectedModels);
        var withAnalyzers = compilation.WithAnalyzers([collector], AnalysisOptions);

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
            collectedModels);
    }

    private static CSharpCompilation GetAnalyzedCompilation(
        ConcurrentDictionary<SyntaxTree, SemanticModel> collectedModels,
        CompilationWithAnalyzers withAnalyzers,
        CSharpCompilation fallback)
    {
        foreach (var model in collectedModels.Values)
        {
            if (model.Compilation is CSharpCompilation modelCompilation)
                return modelCompilation;
        }
        return withAnalyzers.Compilation as CSharpCompilation ?? fallback;
    }

    public bool TryGetOperationBlocks(ISymbol symbol, out ImmutableArray<IOperation> operationBlocks)
    {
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
        semanticModels.GetOrAdd(
            tree,
            static (syntaxTree, targetCompilation) =>
                targetCompilation.GetSemanticModel(syntaxTree, ignoreAccessibility: false),
            compilation);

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

#pragma warning disable RS1036, RS1041, RS2000 // Internal-only CompilationWithAnalyzers collector; never shipped or registered as a compiler analyzer and never reports diagnostics.
    [DiagnosticAnalyzer(LanguageNames.CSharp)]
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
#pragma warning restore RS1036, RS1041, RS2000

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
