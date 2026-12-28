using System.Collections.Immutable;
using System.Runtime.InteropServices;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;
using Supprocom.CSharp2CUDA.Semantics;

namespace Supprocom.CSharp2CUDA;

internal sealed class CudaFunctionSource
{
    internal readonly record struct OperationFeatures(
        bool HasArrayRanges,
        bool HasExpandedParams,
        bool HasLocalArrayCreation,
        bool HasClosureOrDelegate,
        bool HasAllRootOperations);

    private sealed class CachedOperationData(
        SemanticModel model,
        ImmutableArray<IOperation> allOperations,
        IOperation? bodyRoot,
        ImmutableArray<IOperation> bodyOperations,
        ImmutableArray<IInvocationOperation> callSites,
        OperationFeatures features)
    {
        public SemanticModel Model { get; } = model;
        public ImmutableArray<IOperation> AllOperations { get; } = allOperations;
        public IOperation? BodyRoot { get; } = bodyRoot;
        public ImmutableArray<IOperation> BodyOperations { get; } = bodyOperations;
        public ImmutableArray<IInvocationOperation> CallSites { get; } = callSites;
        public OperationFeatures Features { get; } = features;
    }

    private readonly Lock cacheLock = new();
    private SyntaxNode[]? operationRoots;
    private volatile CachedOperationData? operationCache;

    private CudaFunctionSource(
        SyntaxNode node,
        SyntaxToken identifier,
        ParameterListSyntax parameterList,
        BlockSyntax? body,
        ArrowExpressionClauseSyntax? expressionBody,
        TypeSyntax? returnType,
        SyntaxTokenList modifiers,
        SyntaxList<AttributeListSyntax> attributeLists,
        TypeParameterListSyntax? typeParameterList,
        ExplicitInterfaceSpecifierSyntax? explicitInterfaceSpecifier,
        bool isConstructor,
        bool isLocalFunction,
        bool isAccessor,
        bool isAnonymousFunction = false,
        ExpressionSyntax? directExpressionBody = null)
    {
        Node = node;
        Identifier = identifier;
        ParameterList = parameterList;
        Body = body;
        ExpressionBody = expressionBody;
        ReturnType = returnType;
        Modifiers = modifiers;
        AttributeLists = attributeLists;
        TypeParameterList = typeParameterList;
        ExplicitInterfaceSpecifier = explicitInterfaceSpecifier;
        IsConstructor = isConstructor;
        IsLocalFunction = isLocalFunction;
        IsAccessor = isAccessor;
        IsAnonymousFunction = isAnonymousFunction;
        DirectExpressionBody = directExpressionBody;
    }

    public SyntaxNode Node { get; }
    public SyntaxToken Identifier { get; }
    public ParameterListSyntax ParameterList { get; }
    public BlockSyntax? Body { get; }
    public ArrowExpressionClauseSyntax? ExpressionBody { get; }
    public ExpressionSyntax? DirectExpressionBody { get; }
    public ExpressionSyntax? ExpressionBodyExpression =>
        DirectExpressionBody ?? ExpressionBody?.Expression;
    // What has an operation of the expression body: parentheses, ref and "!" have none of their own.
    public ExpressionSyntax? OperationBodyExpression
    {
        get
        {
            var expression = ExpressionBodyExpression;
            while (true)
            {
                switch (expression)
                {
                    case ParenthesizedExpressionSyntax parenthesized:
                        expression = parenthesized.Expression;
                        break;
                    case RefExpressionSyntax reference:
                        expression = reference.Expression;
                        break;
                    case PostfixUnaryExpressionSyntax suppression
                        when suppression.IsKind(SyntaxKind.SuppressNullableWarningExpression):
                        expression = suppression.Operand;
                        break;
                    default:
                        return expression;
                }
            }
        }
    }
    public TypeSyntax? ReturnType { get; }
    public SyntaxTokenList Modifiers { get; }
    public SyntaxList<AttributeListSyntax> AttributeLists { get; }
    public TypeParameterListSyntax? TypeParameterList { get; }
    public ExplicitInterfaceSpecifierSyntax? ExplicitInterfaceSpecifier { get; }
    public bool IsConstructor { get; }
    // The constructor that C# generates for a record struct with a parameter list. Its body is the initializers.
    public bool IsRecordConstructor => Node is RecordDeclarationSyntax;

    // The record whose initializers this constructor runs: the generated one, a declared one without this(...), and
    // one whose this() is the parameterless constructor that C# supplies.
    public TypeDeclarationSyntax? InitializedRecord => Node switch
    {
        RecordDeclarationSyntax record => record,
        ConstructorDeclarationSyntax { Parent: TypeDeclarationSyntax type } constructor
            when constructor.Initializer is null || IsSuppliedConstructorCall(constructor.Initializer, type) => type,
        _ => null
    };

    private static bool IsSuppliedConstructorCall(ConstructorInitializerSyntax call, TypeDeclarationSyntax record) =>
        call.IsKind(SyntaxKind.ThisConstructorInitializer) &&
        record.ParameterList is null &&
        call.ArgumentList.Arguments.Count == 0 &&
        !record.Members.OfType<ConstructorDeclarationSyntax>().Any(static declared =>
            declared.ParameterList.Parameters.Count == 0 && !declared.Modifiers.Any(SyntaxKind.StaticKeyword));

    // The syntax that has the operations of the function.
    public IReadOnlyList<SyntaxNode> OperationRoots =>
        operationRoots ?? BuildOperationRoots();

    private SyntaxNode[] BuildOperationRoots()
    {
        var roots = new List<SyntaxNode>();
        if (Node is ConstructorDeclarationSyntax { Initializer: { } chained })
            roots.Add(chained);
        if (InitializedRecord is { } record)
        {
            foreach (var item in GetInstanceInitializers(record))
                roots.Add(item.Value);
        }
        if (Body is not null)
            roots.Add(Body);
        else if (OperationBodyExpression is { } expression)
            roots.Add(expression);
        SyntaxNode[] built = roots.Count == 0 ? [] : [.. roots];
        return Interlocked.CompareExchange(ref operationRoots, built, null) ?? built;
    }

    public ImmutableArray<IOperation> GetFlatOperations(SemanticModel model) =>
        GetOperationData(model).AllOperations;

    public IOperation? GetBodyRoot(SemanticModel model) =>
        GetOperationData(model).BodyRoot;

    public ImmutableArray<IOperation> GetBodyOperations(SemanticModel model) =>
        GetOperationData(model).BodyOperations;

    public ImmutableArray<IInvocationOperation> GetCallSites(SemanticModel model) =>
        GetOperationData(model).CallSites;

    public OperationFeatures GetFeatures(SemanticModel model) =>
        GetOperationData(model).Features;

    private CachedOperationData GetOperationData(SemanticModel model)
    {
        var cached = operationCache;
        if (cached is not null && ReferenceEquals(cached.Model, model))
            return cached;
        return BuildOperationData(model);
    }

    private CachedOperationData BuildOperationData(SemanticModel model)
    {
        lock (cacheLock)
        {
            if (operationCache is { } existing && ReferenceEquals(existing.Model, model))
                return existing;

            var data = CollectOperationData(model);
            operationCache = data;
            return data;
        }
    }

    private CachedOperationData CollectOperationData(SemanticModel model)
    {
        var roots = OperationRoots;
        var bodySyntax = (SyntaxNode?)Body ?? OperationBodyExpression;
        var allOps = ImmutableArray.CreateBuilder<IOperation>();
        var callSites = ImmutableArray.CreateBuilder<IInvocationOperation>();
        IOperation? bodyRoot = null;
        ImmutableArray<IOperation> bodyOps = [];
        var bodySharesAll = false;
        var hasAllRootOperations = roots.Count > 0;
        var flags = new FeatureFlags();
        var stack = new Stack<IOperation>();
        var children = new List<IOperation>();

        for (var index = 0; index < roots.Count; index++)
        {
            var rootSyntax = roots[index];
            var rootOperation = model.GetOperation(rootSyntax);
            if (rootOperation is null)
            {
                hasAllRootOperations = false;
                continue;
            }

            var start = allOps.Count;
            WalkOperationsIterative(rootOperation, stack, children, allOps, callSites, ref flags);
            if (ReferenceEquals(rootSyntax, bodySyntax))
            {
                bodyRoot = rootOperation;
                if (start == 0 && roots.Count == 1)
                    bodySharesAll = true;
                else
                    bodyOps = SliceOperations(allOps, start);
            }
        }

        var allImmutable = allOps.ToImmutable();
        if (bodySharesAll)
            bodyOps = allImmutable;

        var features = new OperationFeatures(
            flags.HasArrayRanges,
            flags.HasExpandedParams,
            flags.HasLocalArrayCreation,
            flags.HasClosureOrDelegate,
            hasAllRootOperations);
        return new CachedOperationData(model, allImmutable, bodyRoot, bodyOps, callSites.ToImmutable(), features);
    }

    private struct FeatureFlags
    {
        public bool HasArrayRanges;
        public bool HasExpandedParams;
        public bool HasLocalArrayCreation;
        public bool HasClosureOrDelegate;
    }

    private static ImmutableArray<IOperation> SliceOperations(
        ImmutableArray<IOperation>.Builder source,
        int start)
    {
        var length = source.Count - start;
        var builder = ImmutableArray.CreateBuilder<IOperation>(length);
        for (var index = start; index < source.Count; index++)
            builder.Add(source[index]);
        return builder.MoveToImmutable();
    }

    private static void WalkOperationsIterative(
        IOperation root,
        Stack<IOperation> stack,
        List<IOperation> children,
        ImmutableArray<IOperation>.Builder output,
        ImmutableArray<IInvocationOperation>.Builder callSites,
        ref FeatureFlags flags)
    {
        stack.Push(root);
        while (stack.Count > 0)
        {
            var current = stack.Pop();
            output.Add(current);
            ClassifyOperation(current, callSites, ref flags);
            if (current is ILocalFunctionOperation or IAnonymousFunctionOperation)
                continue;

            foreach (var child in current.ChildOperations)
                children.Add(child);
            for (var index = children.Count - 1; index >= 0; index--)
                stack.Push(children[index]);
            children.Clear();
        }
    }

    private static void ClassifyOperation(
        IOperation operation,
        ImmutableArray<IInvocationOperation>.Builder callSites,
        ref FeatureFlags flags)
    {
        switch (operation)
        {
            case IInvocationOperation invocation:
                callSites.Add(invocation);
                break;
            case IArrayElementReferenceOperation { Indices: [IRangeOperation] } arrayRange:
                flags.HasLocalArrayCreation = true;
                if (arrayRange.ArrayReference.Type is IArrayTypeSymbol { Rank: 1 })
                    flags.HasArrayRanges = true;
                break;
            case IImplicitIndexerReferenceOperation { Argument: IRangeOperation } indexerRange:
                if (indexerRange.Instance.Type is IArrayTypeSymbol { Rank: 1 })
                {
                    flags.HasArrayRanges = true;
                    flags.HasLocalArrayCreation = true;
                }
                else if (indexerRange.Instance.Type is IArrayTypeSymbol)
                {
                    flags.HasLocalArrayCreation = true;
                }
                break;
            case IArgumentOperation { ArgumentKind: ArgumentKind.ParamArray or ArgumentKind.ParamCollection } expanded
                when expanded.Value is IArrayCreationOperation { Initializer.ElementValues.Length: > 0 } or
                    ICollectionExpressionOperation { Elements.Length: > 0 }:
                flags.HasExpandedParams = true;
                break;
            case IArrayCreationOperation or ICollectionExpressionOperation:
                flags.HasLocalArrayCreation = true;
                break;
            case IDelegateCreationOperation or ILocalFunctionOperation or IAnonymousFunctionOperation:
                flags.HasClosureOrDelegate = true;
                break;
            default:
                if (operation.Kind == OperationKind.None &&
                    operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax)
                {
                    flags.HasLocalArrayCreation = true;
                }
                break;
        }
    }
    public bool IsLocalFunction { get; }
    public bool IsAccessor { get; }
    public bool IsAnonymousFunction { get; }

    public Location GetLocation() => Node.GetLocation();

    // The field and auto-property initializers of a record, in the order written, which is the order C# runs them.
    public static IEnumerable<(SyntaxNode Member, EqualsValueClauseSyntax Value)> GetInstanceInitializers(
        TypeDeclarationSyntax record)
    {
        foreach (var member in record.Members)
        {
            if (member is PropertyDeclarationSyntax { Initializer: { } initializer } property &&
                !property.Modifiers.Any(SyntaxKind.StaticKeyword))
            {
                yield return (property, initializer);
            }
            else if (member is FieldDeclarationSyntax field &&
                !field.Modifiers.Any(SyntaxKind.StaticKeyword) &&
                !field.Modifiers.Any(SyntaxKind.ConstKeyword))
            {
                foreach (var variable in field.Declaration.Variables)
                {
                    if (variable.Initializer is { } value)
                        yield return (variable, value);
                }
            }
        }
    }

    public static CudaFunctionSource Create(RecordDeclarationSyntax syntax) => new(
        syntax,
        syntax.Identifier,
        syntax.ParameterList!,
        null,
        null,
        null,
        default,
        default,
        null,
        null,
        true,
        false,
        false);

    public static CudaFunctionSource Create(MethodDeclarationSyntax syntax) => new(
        syntax,
        syntax.Identifier,
        syntax.ParameterList,
        syntax.Body,
        syntax.ExpressionBody,
        syntax.ReturnType,
        syntax.Modifiers,
        syntax.AttributeLists,
        syntax.TypeParameterList,
        syntax.ExplicitInterfaceSpecifier,
        false,
        false,
        false);

    public static CudaFunctionSource Create(LocalFunctionStatementSyntax syntax) => new(
        syntax,
        syntax.Identifier,
        syntax.ParameterList,
        syntax.Body,
        syntax.ExpressionBody,
        syntax.ReturnType,
        syntax.Modifiers,
        syntax.AttributeLists,
        syntax.TypeParameterList,
        null,
        false,
        true,
        false);

    public static CudaFunctionSource Create(ConstructorDeclarationSyntax syntax) => new(
        syntax,
        syntax.Identifier,
        syntax.ParameterList,
        syntax.Body,
        syntax.ExpressionBody,
        null,
        syntax.Modifiers,
        syntax.AttributeLists,
        null,
        null,
        true,
        false,
        false);

    public static CudaFunctionSource Create(OperatorDeclarationSyntax syntax) => new(
        syntax,
        syntax.OperatorToken,
        syntax.ParameterList,
        syntax.Body,
        syntax.ExpressionBody,
        syntax.ReturnType,
        syntax.Modifiers,
        syntax.AttributeLists,
        null,
        null,
        false,
        false,
        false);

    public static CudaFunctionSource Create(ConversionOperatorDeclarationSyntax syntax) => new(
        syntax,
        syntax.ImplicitOrExplicitKeyword,
        syntax.ParameterList,
        syntax.Body,
        syntax.ExpressionBody,
        syntax.Type,
        syntax.Modifiers,
        syntax.AttributeLists,
        null,
        null,
        false,
        false,
        false);

    public static CudaFunctionSource Create(
        AnonymousFunctionExpressionSyntax syntax,
        IMethodSymbol method)
    {
        var parameters = syntax switch
        {
            ParenthesizedLambdaExpressionSyntax parenthesized => parenthesized.ParameterList,
            SimpleLambdaExpressionSyntax simple => SyntaxFactory.ParameterList(
                SyntaxFactory.SingletonSeparatedList(simple.Parameter)),
            AnonymousMethodExpressionSyntax anonymous => anonymous.ParameterList ??
                UnnamedParameters(anonymous, method),
            _ => SyntaxFactory.ParameterList()
        };
        var identifier = syntax is AnonymousMethodExpressionSyntax { ParameterList: null }
            ? syntax.GetFirstToken()
            : parameters.Parameters.FirstOrDefault()?.Identifier ?? syntax.GetFirstToken();
        return new CudaFunctionSource(
            syntax,
            identifier,
            parameters,
            syntax.Body as BlockSyntax,
            null,
            null,
            default,
            default,
            null,
            null,
            false,
            false,
            false,
            true,
            syntax.Body as ExpressionSyntax);
    }

    // delegate { } takes the parameters of its delegate type without naming them. The body cannot use them, so each
    // gets a name that the body does not contain.
    private static ParameterListSyntax UnnamedParameters(
        AnonymousMethodExpressionSyntax syntax,
        IMethodSymbol method)
    {
        var used = syntax.DescendantTokens().Select(static token => token.ValueText).ToHashSet(StringComparer.Ordinal);
        return SyntaxFactory.ParameterList(SyntaxFactory.SeparatedList(method.Parameters.Select(parameter =>
        {
            var name = $"unused{parameter.Ordinal}";
            while (used.Contains(name))
                name += "x";
            return SyntaxFactory.Parameter(SyntaxFactory.Identifier(name));
        })));
    }

    public static CudaFunctionSource Create(
        AccessorDeclarationSyntax syntax,
        IMethodSymbol method)
    {
        var parent = syntax.Parent?.Parent;
        return parent switch
        {
            PropertyDeclarationSyntax property => CreateAccessor(
                syntax,
                method,
                property.Identifier,
                property.Type,
                property.Modifiers,
                property.AttributeLists,
                property.ExplicitInterfaceSpecifier,
                []),
            IndexerDeclarationSyntax indexer => CreateAccessor(
                syntax,
                method,
                indexer.ThisKeyword,
                indexer.Type,
                indexer.Modifiers,
                indexer.AttributeLists,
                indexer.ExplicitInterfaceSpecifier,
                indexer.ParameterList.Parameters),
            _ => throw new InvalidOperationException("CUDA accessor source is invalid.")
        };
    }

    public static CudaFunctionSource Create(
        PropertyDeclarationSyntax syntax,
        IMethodSymbol method)
    {
        if (syntax.ExpressionBody is null || method.MethodKind != MethodKind.PropertyGet)
            throw new InvalidOperationException("CUDA property source is invalid.");
        return new CudaFunctionSource(
            syntax,
            syntax.Identifier,
            SyntaxFactory.ParameterList(),
            null,
            syntax.ExpressionBody,
            syntax.Type,
            syntax.Modifiers,
            syntax.AttributeLists,
            null,
            syntax.ExplicitInterfaceSpecifier,
            false,
            false,
            true);
    }

    public static CudaFunctionSource Create(
        IndexerDeclarationSyntax syntax,
        IMethodSymbol method)
    {
        if (syntax.ExpressionBody is null || method.MethodKind != MethodKind.PropertyGet)
            throw new InvalidOperationException("CUDA indexer source is invalid.");
        return new CudaFunctionSource(
            syntax,
            syntax.ThisKeyword,
            SyntaxFactory.ParameterList(syntax.ParameterList.Parameters),
            null,
            syntax.ExpressionBody,
            syntax.Type,
            syntax.Modifiers,
            syntax.AttributeLists,
            null,
            syntax.ExplicitInterfaceSpecifier,
            false,
            false,
            true);
    }

    private static CudaFunctionSource CreateAccessor(
        AccessorDeclarationSyntax syntax,
        IMethodSymbol method,
        SyntaxToken identifier,
        TypeSyntax propertyType,
        SyntaxTokenList modifiers,
        SyntaxList<AttributeListSyntax> attributeLists,
        ExplicitInterfaceSpecifierSyntax? explicitInterfaceSpecifier,
        SeparatedSyntaxList<ParameterSyntax> sourceParameters)
    {
        var parameters = sourceParameters.ToList();
        if (method.MethodKind is MethodKind.PropertySet)
        {
            parameters.Add(SyntaxFactory.Parameter(SyntaxFactory.Identifier("value"))
                .WithType(propertyType.WithoutTrivia()));
        }
        var returnType = method.ReturnsVoid
            ? SyntaxFactory.PredefinedType(SyntaxFactory.Token(SyntaxKind.VoidKeyword))
            : propertyType;
        return new CudaFunctionSource(
            syntax,
            identifier,
            SyntaxFactory.ParameterList(SyntaxFactory.SeparatedList(parameters)),
            syntax.Body,
            syntax.ExpressionBody,
            returnType,
            modifiers,
            attributeLists,
            null,
            explicitInterfaceSpecifier,
            false,
            false,
            true);
    }
}
