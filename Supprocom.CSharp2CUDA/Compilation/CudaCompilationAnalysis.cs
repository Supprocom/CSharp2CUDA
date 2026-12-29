using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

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

    public static CudaCompilationAnalysis Analyze(CSharpCompilation compilation)
    {
        var parseDiagnostics = FilterVisibleDiagnostics(
            compilation.GetParseDiagnostics(),
            out var hasParseError,
            out var hasMissingReferenceParseError);
        if (hasParseError)
        {
            return CreateErrorResult(
                compilation,
                parseDiagnostics,
                hasMissingReferenceParseError);
        }

        var declarationDiagnostics = FilterVisibleDiagnostics(
            compilation.GetDeclarationDiagnostics(),
            out var hasDeclarationError,
            out var hasMissingReferenceDeclarationError);
        if (hasDeclarationError)
        {
            return CreateErrorResult(
                compilation,
                CombineDiagnostics(parseDiagnostics, declarationDiagnostics),
                hasMissingReferenceParseError || hasMissingReferenceDeclarationError);
        }

        if (compilation.Options.OutputKind is not OutputKind.DynamicallyLinkedLibrary and not OutputKind.NetModule)
            return AnalyzeWithFullDiagnostics(compilation);

        return AnalyzePerMember(compilation, parseDiagnostics, declarationDiagnostics);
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
        var visibleDiagnostics = FilterVisibleDiagnostics(
            targetCompilation.GetDiagnostics(),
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

    private static CudaCompilationAnalysis AnalyzePerMember(
        CSharpCompilation targetCompilation,
        ImmutableArray<Diagnostic> parseDiagnostics,
        ImmutableArray<Diagnostic> declarationDiagnostics)
    {
        var syntaxTrees = targetCompilation.SyntaxTrees;
        var collectedModels = new Dictionary<SyntaxTree, SemanticModel>(syntaxTrees.Length);
        var work = new List<MemberWorkItem>();

        foreach (var tree in syntaxTrees)
        {
            var model = targetCompilation.GetSemanticModel(tree, ignoreAccessibility: false);
            collectedModels[tree] = model;
            if (tree.GetRoot() is CompilationUnitSyntax unit &&
                !CollectMembers(unit.Members, model, work))
            {
                return AnalyzeWithFullDiagnostics(targetCompilation);
            }
        }

        if (work.Count == 0)
        {
            return new CudaCompilationAnalysis(
                targetCompilation,
                CombineDiagnostics(parseDiagnostics, declarationDiagnostics),
                hasCompilerErrors: false,
                hasMissingReferenceError: false,
                EmptyBlocksBySymbol,
                EmptyRootOpsBySyntax,
                collectedModels);
        }

        var memberDiagnostics = new ImmutableArray<Diagnostic>[work.Count];
        var primaryOperations = new CollectedOperation[work.Count];
        var extraOperations = new List<CollectedOperation>?[work.Count];
        var errorFlag = new ErrorFlag();

        RunPerMemberWork(work, errorFlag, memberDiagnostics, primaryOperations, extraOperations);

        return FinalizePerMemberAnalysis(
            targetCompilation,
            parseDiagnostics,
            declarationDiagnostics,
            memberDiagnostics,
            primaryOperations,
            extraOperations,
            collectedModels);
    }

    private static void RunPerMemberWork(
        List<MemberWorkItem> work,
        ErrorFlag errorFlag,
        ImmutableArray<Diagnostic>[] memberDiagnostics,
        CollectedOperation[] primaryOperations,
        List<CollectedOperation>?[] extraOperations)
    {
        if (work.Count == 1)
        {
            ProcessMember(
                work[0],
                errorFlag,
                out memberDiagnostics[0],
                out primaryOperations[0],
                out extraOperations[0]);
            return;
        }

        _ = Parallel.For(0, work.Count, index =>
            ProcessMember(
                work[index],
                errorFlag,
                out memberDiagnostics[index],
                out primaryOperations[index],
                out extraOperations[index]));
    }

    private static bool CollectMembers(
        SyntaxList<MemberDeclarationSyntax> members,
        SemanticModel model,
        List<MemberWorkItem> work)
    {
        foreach (var member in members)
        {
            switch (member)
            {
                case BaseNamespaceDeclarationSyntax namespaceDeclaration:
                    if (!CollectMembers(namespaceDeclaration.Members, model, work))
                        return false;
                    break;
                case GlobalStatementSyntax:
                    return false;
                case TypeDeclarationSyntax typeDeclaration:
                    if (typeDeclaration.ParameterList is { } parameterList)
                    {
                        work.Add(new MemberWorkItem(model, parameterList));
                        if (typeDeclaration.BaseList is { } baseList)
                            work.Add(new MemberWorkItem(model, baseList));
                    }
                    if (!CollectMembers(typeDeclaration.Members, model, work))
                        return false;
                    break;
                case BaseMethodDeclarationSyntax methodDeclaration:
                    work.Add(new MemberWorkItem(model, methodDeclaration));
                    break;
                case BasePropertyDeclarationSyntax propertyDeclaration:
                    work.Add(new MemberWorkItem(model, propertyDeclaration));
                    break;
                case BaseFieldDeclarationSyntax fieldDeclaration:
                    if (HasFieldInitializer(fieldDeclaration))
                        work.Add(new MemberWorkItem(model, fieldDeclaration));
                    break;
                case DelegateDeclarationSyntax delegateDeclaration:
                    if (HasDefaultParameter(delegateDeclaration.ParameterList))
                        work.Add(new MemberWorkItem(model, delegateDeclaration));
                    break;
            }
        }

        return true;
    }

    private static bool HasFieldInitializer(BaseFieldDeclarationSyntax field)
    {
        foreach (var declarator in field.Declaration.Variables)
        {
            if (declarator.Initializer is not null)
                return true;
        }
        return false;
    }

    private static bool HasDefaultParameter(ParameterListSyntax parameterList)
    {
        foreach (var parameter in parameterList.Parameters)
        {
            if (parameter.Default is not null)
                return true;
        }
        return false;
    }

    private static void ProcessMember(
        MemberWorkItem item,
        ErrorFlag errorFlag,
        out ImmutableArray<Diagnostic> diagnostics,
        out CollectedOperation primaryOperation,
        out List<CollectedOperation>? extraOperations)
    {
        primaryOperation = default;
        extraOperations = null;

        diagnostics = item.Model.GetMethodBodyDiagnostics(item.Syntax.Span);
        if (HasErrorDiagnostic(diagnostics))
        {
            errorFlag.Set();
            return;
        }

        if (errorFlag.IsSet)
            return;

        switch (item.Syntax)
        {
            case BaseMethodDeclarationSyntax method:
                primaryOperation = CollectMethodOperation(item.Model, method);
                break;
            case BasePropertyDeclarationSyntax property:
                CollectPropertyOperations(item.Model, property, out primaryOperation, out extraOperations);
                break;
            case BaseFieldDeclarationSyntax field:
                CollectFieldOperations(item.Model, field, out primaryOperation, out extraOperations);
                break;
        }
    }

    private static CollectedOperation CollectMethodOperation(
        SemanticModel model,
        BaseMethodDeclarationSyntax method)
    {
        if (method.Body is null &&
            method.ExpressionBody is null &&
            method is not ConstructorDeclarationSyntax { Initializer: not null })
        {
            return default;
        }

        return model.GetOperation(method) is { } operation
            ? new CollectedOperation(operation, AliasSyntax: null, model.GetDeclaredSymbol(method))
            : default;
    }

    private static void CollectPropertyOperations(
        SemanticModel model,
        BasePropertyDeclarationSyntax property,
        out CollectedOperation primaryOperation,
        out List<CollectedOperation>? extraOperations)
    {
        primaryOperation = default;
        extraOperations = null;

        ArrowExpressionClauseSyntax? expressionBody = property is PropertyDeclarationSyntax propDecl
            ? propDecl.ExpressionBody
            : property is IndexerDeclarationSyntax indexerDecl
                ? indexerDecl.ExpressionBody
                : null;
        if (expressionBody is not null && model.GetOperation(expressionBody) is { } arrowOp)
        {
            var getter = (model.GetDeclaredSymbol(property) as IPropertySymbol)?.GetMethod;
            AddCollectedOperation(
                new CollectedOperation(arrowOp, property, getter),
                ref primaryOperation,
                ref extraOperations);
        }

        if (property.AccessorList is { } accessorList)
        {
            foreach (var accessor in accessorList.Accessors)
            {
                if (accessor.Body is null && accessor.ExpressionBody is null)
                    continue;
                if (model.GetOperation(accessor) is { } accessorOp)
                {
                    AddCollectedOperation(
                        new CollectedOperation(accessorOp, AliasSyntax: null, model.GetDeclaredSymbol(accessor)),
                        ref primaryOperation,
                        ref extraOperations);
                }
            }
        }

        if (property is PropertyDeclarationSyntax { Initializer: { } propInitializer } &&
            model.GetOperation(propInitializer) is { } initializerOp)
        {
            AddCollectedOperation(
                new CollectedOperation(initializerOp, propInitializer, model.GetDeclaredSymbol(property)),
                ref primaryOperation,
                ref extraOperations);
        }
    }

    private static void CollectFieldOperations(
        SemanticModel model,
        BaseFieldDeclarationSyntax field,
        out CollectedOperation primaryOperation,
        out List<CollectedOperation>? extraOperations)
    {
        primaryOperation = default;
        extraOperations = null;

        foreach (var declarator in field.Declaration.Variables)
        {
            if (declarator.Initializer is not { } initializer)
                continue;
            if (model.GetOperation(initializer) is { } initializerOp)
            {
                AddCollectedOperation(
                    new CollectedOperation(initializerOp, initializer, model.GetDeclaredSymbol(declarator)),
                    ref primaryOperation,
                    ref extraOperations);
            }
        }
    }

    private static void AddCollectedOperation(
        CollectedOperation collected,
        ref CollectedOperation primaryOperation,
        ref List<CollectedOperation>? extraOperations)
    {
        if (primaryOperation.Operation is null)
        {
            primaryOperation = collected;
            return;
        }

        extraOperations ??= [];
        extraOperations.Add(collected);
    }

    private static bool HasErrorDiagnostic(ImmutableArray<Diagnostic> diagnostics)
    {
        foreach (var diagnostic in diagnostics)
        {
            if (diagnostic.Severity == DiagnosticSeverity.Error)
                return true;
        }
        return false;
    }

    private static CudaCompilationAnalysis FinalizePerMemberAnalysis(
        CSharpCompilation targetCompilation,
        ImmutableArray<Diagnostic> parseDiagnostics,
        ImmutableArray<Diagnostic> declarationDiagnostics,
        ImmutableArray<Diagnostic>[] memberDiagnostics,
        CollectedOperation[] primaryOperations,
        List<CollectedOperation>?[] extraOperations,
        Dictionary<SyntaxTree, SemanticModel> collectedModels)
    {
        var visibleDiagnostics = CollectVisibleMemberDiagnostics(
            parseDiagnostics,
            declarationDiagnostics,
            memberDiagnostics,
            out var hasCompilerErrors,
            out var hasMissingReferenceError);
        if (hasCompilerErrors)
            return CreateErrorResult(targetCompilation, visibleDiagnostics, hasMissingReferenceError);

        var collectedBlocks = new Dictionary<ISymbol, ImmutableArray<IOperation>>(
            primaryOperations.Length,
            SymbolEqualityComparer.Default);
        var collectedRootOps = new Dictionary<SyntaxNode, IOperation>(
            primaryOperations.Length * 2,
            SyntaxNodeReferenceComparer.Instance);

        for (var index = 0; index < primaryOperations.Length; index++)
        {
            if (primaryOperations[index].Operation is not null)
                IndexCollectedOperation(primaryOperations[index], collectedBlocks, collectedRootOps);

            if (extraOperations[index] is { } extras)
            {
                foreach (ref readonly var extra in CollectionsMarshal.AsSpan(extras))
                    IndexCollectedOperation(extra, collectedBlocks, collectedRootOps);
            }
        }

        return new CudaCompilationAnalysis(
            targetCompilation,
            visibleDiagnostics,
            hasCompilerErrors: false,
            hasMissingReferenceError: false,
            collectedBlocks,
            collectedRootOps,
            collectedModels);
    }

    private static ImmutableArray<Diagnostic> CollectVisibleMemberDiagnostics(
        ImmutableArray<Diagnostic> parseDiagnostics,
        ImmutableArray<Diagnostic> declarationDiagnostics,
        ImmutableArray<Diagnostic>[] memberDiagnostics,
        out bool hasCompilerErrors,
        out bool hasMissingReferenceError)
    {
        hasCompilerErrors = false;
        hasMissingReferenceError = false;
        ImmutableArray<Diagnostic>.Builder? builder = null;

        if (!parseDiagnostics.IsEmpty)
        {
            builder = ImmutableArray.CreateBuilder<Diagnostic>();
            builder.AddRange(parseDiagnostics);
        }

        if (!declarationDiagnostics.IsEmpty)
        {
            builder ??= ImmutableArray.CreateBuilder<Diagnostic>();
            builder.AddRange(declarationDiagnostics);
        }

        foreach (var diagnostics in memberDiagnostics)
        {
            foreach (var diagnostic in diagnostics)
            {
                if (diagnostic.Severity == DiagnosticSeverity.Hidden)
                    continue;
                builder ??= ImmutableArray.CreateBuilder<Diagnostic>();
                builder.Add(diagnostic);
                if (diagnostic.Severity == DiagnosticSeverity.Error)
                {
                    hasCompilerErrors = true;
                    if (IsMissingReferenceDiagnostic(diagnostic.Id))
                        hasMissingReferenceError = true;
                }
            }
        }

        return builder is null ? [] : builder.ToImmutable();
    }

    private static void IndexCollectedOperation(
        CollectedOperation collected,
        Dictionary<ISymbol, ImmutableArray<IOperation>> targetBlocks,
        Dictionary<SyntaxNode, IOperation> targetRootOps)
    {
        if (collected.Operation is not { } operation)
            return;

        var top = operation;
        while (top.Parent is { } parent)
            top = parent;

        _ = targetRootOps.TryAdd(top.Syntax, top);
        if (collected.AliasSyntax is { } aliasSyntax)
            _ = targetRootOps.TryAdd(aliasSyntax, top);
        if (!ReferenceEquals(top, operation))
            _ = targetRootOps.TryAdd(operation.Syntax, operation);

        switch (top)
        {
            case IMethodBodyOperation methodBody:
                IndexMethodBody(methodBody, targetRootOps);
                break;
            case IConstructorBodyOperation ctorBody:
                IndexConstructorBody(ctorBody, targetRootOps);
                break;
            case IFieldInitializerOperation fieldInitializer:
                TryIndexNonImplicitExpression(fieldInitializer.Value, fieldInitializer.Syntax, targetRootOps);
                break;
            case IPropertyInitializerOperation propertyInitializer:
                TryIndexNonImplicitExpression(propertyInitializer.Value, propertyInitializer.Syntax, targetRootOps);
                break;
        }

        if (collected.OwningSymbol is { } owningSymbol)
        {
            var blocks = BuildOperationBlocks(top);
            if (!blocks.IsEmpty)
                AddSymbolBlocks(targetBlocks, owningSymbol, blocks);
        }
    }

    private static ImmutableArray<IOperation> BuildOperationBlocks(IOperation top) =>
        top switch
        {
            IMethodBodyOperation { BlockBody: { } blockBody } => [blockBody],
            IMethodBodyOperation { ExpressionBody: { } expressionBody } => [expressionBody],
            IMethodBodyOperation => [],
            IConstructorBodyOperation ctorBody => BuildConstructorBlocks(ctorBody),
            _ => [top]
        };

    private static ImmutableArray<IOperation> BuildConstructorBlocks(IConstructorBodyOperation ctorBody)
    {
        if (ctorBody.Initializer is { } initializer)
        {
            if (ctorBody.BlockBody is { } blockBody)
                return [initializer, blockBody];
            if (ctorBody.ExpressionBody is { } expressionBody)
                return [initializer, expressionBody];
            return [initializer];
        }

        if (ctorBody.BlockBody is { } body)
            return [body];
        if (ctorBody.ExpressionBody is { } expression)
            return [expression];
        return [];
    }

    private static void AddSymbolBlocks(
        Dictionary<ISymbol, ImmutableArray<IOperation>> targetBlocks,
        ISymbol owningSymbol,
        ImmutableArray<IOperation> blocks)
    {
        targetBlocks[owningSymbol] = blocks;
        if (owningSymbol is IMethodSymbol method)
        {
            if (!SymbolEqualityComparer.Default.Equals(method, method.OriginalDefinition))
                _ = targetBlocks.TryAdd(method.OriginalDefinition, blocks);
            if (method.PartialDefinitionPart is { } partialDefinition)
                _ = targetBlocks.TryAdd(partialDefinition, blocks);
        }
    }

    private static void IndexMethodBody(
        IMethodBodyOperation methodBody,
        Dictionary<SyntaxNode, IOperation> targetRootOps)
    {
        if (methodBody.BlockBody is { } blockBody)
            _ = targetRootOps.TryAdd(blockBody.Syntax, blockBody);
        if (methodBody.ExpressionBody is { } expressionBody)
        {
            _ = targetRootOps.TryAdd(expressionBody.Syntax, expressionBody);
            TryIndexExpressionBodyValue(expressionBody, targetRootOps);
        }
        if (methodBody.Syntax is MethodDeclarationSyntax or
            OperatorDeclarationSyntax or
            ConversionOperatorDeclarationSyntax or
            AccessorDeclarationSyntax)
        {
            _ = targetRootOps.TryAdd(methodBody.Syntax, methodBody);
        }
    }

    private static void IndexConstructorBody(
        IConstructorBodyOperation ctorBody,
        Dictionary<SyntaxNode, IOperation> targetRootOps)
    {
        _ = targetRootOps.TryAdd(ctorBody.Syntax, ctorBody);
        if (ctorBody.BlockBody is { } blockBody)
            _ = targetRootOps.TryAdd(blockBody.Syntax, blockBody);
        if (ctorBody.ExpressionBody is { } expressionBody)
        {
            _ = targetRootOps.TryAdd(expressionBody.Syntax, expressionBody);
            TryIndexExpressionBodyValue(expressionBody, targetRootOps);
        }
        if (ctorBody.Initializer is { } initializer)
            _ = targetRootOps.TryAdd(initializer.Syntax, initializer);
    }

    private static void TryIndexExpressionBodyValue(
        IBlockOperation expressionBody,
        Dictionary<SyntaxNode, IOperation> targetRootOps)
    {
        if (expressionBody.Operations.Length != 1)
            return;
        if (expressionBody.Operations[0] is IReturnOperation { ReturnedValue: { } returned })
            TryIndexNonImplicitExpression(returned, expressionBody.Syntax, targetRootOps);
        else if (expressionBody.Operations[0] is IExpressionStatementOperation { Operation: { } expression })
            TryIndexNonImplicitExpression(expression, expressionBody.Syntax, targetRootOps);
    }

    private static void TryIndexNonImplicitExpression(
        IOperation candidate,
        SyntaxNode containerSyntax,
        Dictionary<SyntaxNode, IOperation> targetRootOps)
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
            _ = targetRootOps.TryAdd(current.Syntax, current);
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

    private static ImmutableArray<Diagnostic> CombineDiagnostics(
        ImmutableArray<Diagnostic> first,
        ImmutableArray<Diagnostic> second)
    {
        if (first.IsEmpty)
            return second;
        if (second.IsEmpty)
            return first;

        var builder = ImmutableArray.CreateBuilder<Diagnostic>(first.Length + second.Length);
        builder.AddRange(first);
        builder.AddRange(second);
        return builder.MoveToImmutable();
    }

    private static bool IsMissingReferenceDiagnostic(string diagnosticId) =>
        diagnosticId is "CS0012" or "CS0103" or "CS0234" or "CS0246" or "CS0518" or "CS0656" or "CS1061" or "CS1069" or "CS1705";

    private readonly record struct MemberWorkItem(
        SemanticModel Model,
        SyntaxNode Syntax);

    private readonly record struct CollectedOperation(
        IOperation? Operation,
        SyntaxNode? AliasSyntax,
        ISymbol? OwningSymbol);

    private sealed class ErrorFlag
    {
        private int value;

        public bool IsSet => Volatile.Read(ref value) != 0;

        public void Set() => Volatile.Write(ref value, 1);
    }
}
