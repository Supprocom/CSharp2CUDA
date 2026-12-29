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
        bool HasAllRootOperations,
        bool HasUserGoto = false);

    private const int InitialOperationCapacity = 32;
    private const int MaxInitialOperationCapacity = 4096;
    private static readonly Dictionary<SyntaxNode, IOperation> EmptySyntaxOperations =
        new(SyntaxNodeReferenceComparer.Instance);

    private sealed class CachedOperationData(
        SemanticModel model,
        IOperation? rootMemberOperation,
        ImmutableArray<IOperation> allOperations,
        IOperation? bodyRoot,
        ImmutableArray<IOperation> bodyOperations,
        ImmutableArray<IInvocationOperation> callSites,
        ImmutableArray<IOperation> localDeclarations,
        ImmutableArray<ITypeSymbol> nonPrimitiveTypes,
        Dictionary<SyntaxNode, IOperation> syntaxOperations,
        OperationFeatures features)
    {
        public SemanticModel Model { get; } = model;
        public IOperation? RootMemberOperation { get; } = rootMemberOperation;
        public ImmutableArray<IOperation> AllOperations { get; } = allOperations;
        public IOperation? BodyRoot { get; } = bodyRoot;
        public ImmutableArray<IOperation> BodyOperations { get; } = bodyOperations;
        public ImmutableArray<IInvocationOperation> CallSites { get; } = callSites;
        public ImmutableArray<IOperation> LocalDeclarations { get; } = localDeclarations;
        public ImmutableArray<ITypeSymbol> NonPrimitiveTypes { get; } = nonPrimitiveTypes;
        public Dictionary<SyntaxNode, IOperation> SyntaxOperations { get; } = syntaxOperations;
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
        if (Node is not ConstructorDeclarationSyntax { Initializer: not null } &&
            InitializedRecord is null)
        {
            var singleBody = (SyntaxNode?)Body ?? OperationBodyExpression;
            SyntaxNode[] singleBuilt = singleBody is null ? [] : [singleBody];
            return Interlocked.CompareExchange(ref operationRoots, singleBuilt, null) ?? singleBuilt;
        }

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

    public ImmutableArray<IOperation> GetLocalDeclarationOperations(SemanticModel model) =>
        GetOperationData(model).LocalDeclarations;

    public ImmutableArray<ITypeSymbol> GetNonPrimitiveTypes(SemanticModel model) =>
        GetOperationData(model).NonPrimitiveTypes;

    public void AttachPreboundOperations(
        SemanticModel model,
        IOperation? rootMemberOperation,
        IReadOnlyList<IOperation> preboundRoots)
    {
        var existing = operationCache;
        if (existing is not null &&
            ReferenceEquals(existing.Model, model) &&
            (existing.RootMemberOperation is not null || rootMemberOperation is null))
        {
            return;
        }

        lock (cacheLock)
        {
            if (operationCache is { } cached &&
                ReferenceEquals(cached.Model, model) &&
                (cached.RootMemberOperation is not null || rootMemberOperation is null))
            {
                return;
            }

            operationCache = CollectOperationData(model, rootMemberOperation, preboundRoots);
        }
    }

    public IOperation? GetRootMemberOperation(SemanticModel model)
    {
        var cached = operationCache;
        if (cached is not null && ReferenceEquals(cached.Model, model))
        {
            if (cached.RootMemberOperation is { } rootMember)
                return rootMember;
            if (Body is null &&
                ExpressionBody is null &&
                DirectExpressionBody is null &&
                Node is not ConstructorDeclarationSyntax)
            {
                return null;
            }
        }

        var operation = model.GetOperation(Node) ??
            (ExpressionBody is { } arrow ? model.GetOperation(arrow) : null);
        return WalkToRootOperation(operation);
    }

    public bool TryGetSyntaxOperation(SyntaxNode syntax, out IOperation operation)
    {
        var map = operationCache?.SyntaxOperations;
        if (map is not null && map.TryGetValue(syntax, out operation!))
            return true;
        operation = null!;
        return false;
    }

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

            var data = CollectOperationData(model, rootMemberOperation: null, preboundRoots: null);
            operationCache = data;
            return data;
        }
    }

    private static CachedOperationData CreateEmptyOperationData(
        SemanticModel model,
        IOperation? rootMemberOperation) =>
        new(
            model,
            rootMemberOperation,
            [],
            null,
            [],
            [],
            [],
            [],
            EmptySyntaxOperations,
            new OperationFeatures(false, false, false, false, false, false));

    private static int EstimateOperationCapacity(SyntaxNode[] roots)
    {
        var totalSpanChars = 0;
        foreach (var root in roots)
            totalSpanChars += root.Span.Length;
        return Math.Clamp((totalSpanChars / 18) + 16, InitialOperationCapacity, MaxInitialOperationCapacity);
    }

    private CachedOperationData CollectOperationData(
        SemanticModel model,
        IOperation? rootMemberOperation,
        IReadOnlyList<IOperation>? preboundRoots)
    {
        var roots = operationRoots ?? BuildOperationRoots();
        var resolvedRootMember = WalkToRootOperation(rootMemberOperation);
        if (roots.Length == 0)
            return CreateEmptyOperationData(model, resolvedRootMember);

        var bodySyntax = (SyntaxNode?)Body ?? OperationBodyExpression;
        var state = OperationWalkState.Create(EstimateOperationCapacity(roots));
        IOperation? bodyRoot = null;
        ImmutableArray<IOperation> bodyOps = [];
        var bodySharesAll = false;
        var hasAllRootOperations = true;

        foreach (var rootSyntax in roots)
        {
            var rootOperation = ResolveRootOperation(model, rootSyntax, rootMemberOperation, preboundRoots);
            if (rootOperation is null)
            {
                hasAllRootOperations = false;
                continue;
            }

            var start = state.AllOps.Count;
            WalkOperationsIterative(rootOperation, ref state);
            if (ReferenceEquals(rootSyntax, bodySyntax))
            {
                bodyRoot = rootOperation;
                resolvedRootMember ??= WalkToRootOperation(rootOperation);
                if (start == 0 && roots.Length == 1)
                    bodySharesAll = true;
                else
                    bodyOps = SliceOperations(state.AllOps, start);
            }
            else if (resolvedRootMember is null && rootSyntax is ConstructorInitializerSyntax)
            {
                resolvedRootMember = WalkToRootOperation(rootOperation);
            }
        }

        if (resolvedRootMember is { IsImplicit: false } &&
            (ReferenceEquals(resolvedRootMember.Syntax, Node) ||
                ReferenceEquals(resolvedRootMember.Syntax, ExpressionBody)))
        {
            state.SyntaxOperations.TryAdd(resolvedRootMember.Syntax, resolvedRootMember);
        }

        return state.Build(model, resolvedRootMember, bodyRoot, bodyOps, bodySharesAll, hasAllRootOperations);
    }

    private static IOperation? ResolveRootOperation(
        SemanticModel model,
        SyntaxNode rootSyntax,
        IOperation? rootMemberOperation,
        IReadOnlyList<IOperation>? preboundRoots)
    {
        if (rootMemberOperation is not null || preboundRoots is not null)
        {
            var matched = TryMatchPreboundRoot(rootSyntax, rootMemberOperation, preboundRoots);
            if (matched is not null)
                return matched;
        }
        return model.GetOperation(rootSyntax);
    }

    private static IOperation? TryMatchPreboundRoot(
        SyntaxNode rootSyntax,
        IOperation? rootMemberOperation,
        IReadOnlyList<IOperation>? preboundRoots)
    {
        if (rootMemberOperation is not null &&
            TryMatchFromMemberRoot(rootSyntax, rootMemberOperation) is { } fromMember)
        {
            return fromMember;
        }

        if (preboundRoots is null)
            return null;

        for (var index = 0; index < preboundRoots.Count; index++)
        {
            if (TryMatchCandidateRoot(rootSyntax, preboundRoots[index]) is { } matched)
                return matched;
        }

        return null;
    }

    private static IOperation? TryMatchFromMemberRoot(SyntaxNode rootSyntax, IOperation rootMemberOperation)
    {
        if (rootMemberOperation is IMethodBodyBaseOperation methodBody)
        {
            if (methodBody.BlockBody is { } blockBody &&
                TryMatchCandidateRoot(rootSyntax, blockBody) is { } matchedBlock)
            {
                return matchedBlock;
            }
            if (methodBody.ExpressionBody is { } expressionBody &&
                TryMatchCandidateRoot(rootSyntax, expressionBody) is { } matchedExpression)
            {
                return matchedExpression;
            }
            if (methodBody is IConstructorBodyOperation { Initializer: { } initializer } &&
                TryMatchCandidateRoot(rootSyntax, initializer) is { } matchedInitializer)
            {
                return matchedInitializer;
            }
            return null;
        }

        return TryMatchCandidateRoot(rootSyntax, rootMemberOperation);
    }

    private static IOperation? TryMatchCandidateRoot(SyntaxNode rootSyntax, IOperation candidate)
    {
        if (!candidate.IsImplicit && ReferenceEquals(candidate.Syntax, rootSyntax))
            return candidate;

        if (rootSyntax is ConstructorInitializerSyntax)
        {
            return candidate is IExpressionStatementOperation { Operation: { } inner } &&
                !inner.IsImplicit &&
                ReferenceEquals(inner.Syntax, rootSyntax)
                ? inner
                : null;
        }

        if (candidate is ILocalFunctionOperation { Body: { } localBody })
            candidate = localBody;
        else if (candidate is IAnonymousFunctionOperation { Body: { } anonBody })
            candidate = anonBody;

        if (!candidate.IsImplicit && ReferenceEquals(candidate.Syntax, rootSyntax))
            return candidate;

        if (rootSyntax is ExpressionSyntax)
            return TryMatchExpressionBodyOperation(candidate, rootSyntax);

        return null;
    }

    private static IOperation? TryMatchExpressionBodyOperation(IOperation candidate, SyntaxNode targetSyntax)
    {
        if (candidate is IBlockOperation block)
        {
            foreach (var statement in block.Operations)
            {
                var matched = statement switch
                {
                    IReturnOperation { ReturnedValue: { } returned } => UnwrapToSyntax(returned, targetSyntax),
                    IExpressionStatementOperation { Operation: { } expr } => UnwrapToSyntax(expr, targetSyntax),
                    _ => UnwrapToSyntax(statement, targetSyntax)
                };
                if (matched is not null)
                    return matched;
            }
            return null;
        }

        return UnwrapToSyntax(candidate, targetSyntax);
    }

    private static IOperation? UnwrapToSyntax(IOperation operation, SyntaxNode targetSyntax)
    {
        var current = operation;
        while (true)
        {
            if (!current.IsImplicit && ReferenceEquals(current.Syntax, targetSyntax))
                return current;

            if (current is IParenthesizedOperation parenthesized)
            {
                current = parenthesized.Operand;
                continue;
            }

            if (!current.IsImplicit)
                return null;

            IOperation? next = current switch
            {
                IConversionOperation conversion => conversion.Operand,
                IDelegateCreationOperation delegateCreation => delegateCreation.Target,
                IArgumentOperation argument => argument.Value,
                IExpressionStatementOperation statement => statement.Operation,
                IReturnOperation { ReturnedValue: { } returned } => returned,
                _ => null
            };
            if (next is not null)
            {
                current = next;
                continue;
            }

            IOperation? singleChild = null;
            var childCount = 0;
            foreach (var child in current.ChildOperations)
            {
                singleChild = child;
                childCount++;
                if (childCount > 1)
                    return null;
            }
            if (singleChild is null)
                return null;
            current = singleChild;
        }
    }

    private static IOperation? WalkToRootOperation(IOperation? operation)
    {
        while (operation?.Parent is { } parent)
            operation = parent;
        return operation;
    }

    private struct FeatureFlags
    {
        public bool HasArrayRanges;
        public bool HasExpandedParams;
        public bool HasLocalArrayCreation;
        public bool HasClosureOrDelegate;
        public bool HasUserGoto;
    }

    private struct OperationWalkState
    {
        public ImmutableArray<IOperation>.Builder AllOps;
        public ImmutableArray<IInvocationOperation>.Builder? CallSites;
        public ImmutableArray<IOperation>.Builder? LocalDeclarations;
        public ImmutableArray<ITypeSymbol>.Builder? NonPrimitiveTypes;
        public HashSet<ITypeSymbol>? NonPrimitiveTypeSet;
        public ITypeSymbol? LastNonPrimitiveType;
        public Dictionary<SyntaxNode, IOperation> SyntaxOperations;
        public Stack<IOperation> Stack;
        public List<IOperation>? Children;
        public FeatureFlags Flags;

        public static OperationWalkState Create(int estimatedCapacity) => new()
        {
            AllOps = ImmutableArray.CreateBuilder<IOperation>(estimatedCapacity),
            SyntaxOperations = new(estimatedCapacity, SyntaxNodeReferenceComparer.Instance),
            Stack = new(estimatedCapacity)
        };

        public void AddCallSite(IInvocationOperation invocation)
        {
            CallSites ??= ImmutableArray.CreateBuilder<IInvocationOperation>();
            CallSites.Add(invocation);
        }

        public void AddLocalDeclaration(IOperation operation)
        {
            LocalDeclarations ??= ImmutableArray.CreateBuilder<IOperation>();
            LocalDeclarations.Add(operation);
        }

        public void AddNonPrimitiveType(ITypeSymbol type)
        {
            if (ReferenceEquals(LastNonPrimitiveType, type))
                return;
            LastNonPrimitiveType = type;
            NonPrimitiveTypeSet ??= new HashSet<ITypeSymbol>(SymbolEqualityComparer.Default);
            if (NonPrimitiveTypeSet.Add(type))
            {
                NonPrimitiveTypes ??= ImmutableArray.CreateBuilder<ITypeSymbol>();
                NonPrimitiveTypes.Add(type);
            }
        }

        public readonly CachedOperationData Build(
            SemanticModel model,
            IOperation? rootMemberOperation,
            IOperation? bodyRoot,
            ImmutableArray<IOperation> bodyOps,
            bool bodySharesAll,
            bool hasAllRootOperations)
        {
            var allImmutable = AllOps.Count == AllOps.Capacity
                ? AllOps.MoveToImmutable()
                : AllOps.ToImmutable();
            if (bodySharesAll)
                bodyOps = allImmutable;

            var features = new OperationFeatures(
                Flags.HasArrayRanges,
                Flags.HasExpandedParams,
                Flags.HasLocalArrayCreation,
                Flags.HasClosureOrDelegate,
                hasAllRootOperations,
                Flags.HasUserGoto);
            return new CachedOperationData(
                model,
                rootMemberOperation,
                allImmutable,
                bodyRoot,
                bodyOps,
                CallSites is not null ? CallSites.ToImmutable() : [],
                LocalDeclarations is not null ? LocalDeclarations.ToImmutable() : [],
                NonPrimitiveTypes is not null ? NonPrimitiveTypes.ToImmutable() : [],
                SyntaxOperations,
                features);
        }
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
        ref OperationWalkState state)
    {
        var stack = state.Stack;
        var allOps = state.AllOps;
        var syntaxOps = state.SyntaxOperations;
        stack.Push(root);
        while (stack.Count > 0)
        {
            var current = stack.Pop();
            allOps.Add(current);
            if (!current.IsImplicit)
                syntaxOps.TryAdd(current.Syntax, current);
            if (current.Type is { } opType && !IsPrimitiveNonGenericType(opType))
                state.AddNonPrimitiveType(opType);
            var kind = current.Kind;
            ClassifyOperation(current, kind, ref state);
            if (kind is OperationKind.LocalFunction or OperationKind.AnonymousFunction)
                continue;

            PushChildrenReversed(current, kind, stack, ref state.Children);
        }
    }

    private static bool IsPrimitiveNonGenericType(ITypeSymbol type) =>
        type.SpecialType is
            SpecialType.System_Void or
            SpecialType.System_Boolean or
            SpecialType.System_Char or
            SpecialType.System_SByte or
            SpecialType.System_Byte or
            SpecialType.System_Int16 or
            SpecialType.System_UInt16 or
            SpecialType.System_Int32 or
            SpecialType.System_UInt32 or
            SpecialType.System_Int64 or
            SpecialType.System_UInt64 or
            SpecialType.System_Single or
            SpecialType.System_Double or
            SpecialType.System_Decimal or
            SpecialType.System_String or
            SpecialType.System_Object or
            SpecialType.System_IntPtr or
            SpecialType.System_UIntPtr;

    private static bool IsLeafOperation(OperationKind kind) =>
        kind is
            OperationKind.Literal or
            OperationKind.LocalReference or
            OperationKind.ParameterReference or
            OperationKind.InstanceReference or
            OperationKind.DefaultValue or
            OperationKind.SizeOf or
            OperationKind.TypeOf or
            OperationKind.Branch or
            OperationKind.Empty or
            OperationKind.FlowCaptureReference or
            OperationKind.OmittedArgument or
            OperationKind.Discard or
            OperationKind.ConditionalAccessInstance or
            OperationKind.Utf8String;

    private static void PushChildrenReversed(
        IOperation current,
        OperationKind kind,
        Stack<IOperation> stack,
        ref List<IOperation>? children)
    {
        if (IsLeafOperation(kind))
            return;
        if (TryPushFastChildrenReversed(current, kind, stack))
            return;
        PushChildrenReversedFallback(current, stack, ref children);
    }

    private static bool TryPushFastChildrenReversed(
        IOperation current,
        OperationKind kind,
        Stack<IOperation> stack)
    {
        switch (kind)
        {
            case OperationKind.Binary:
                PushBinaryChildrenReversed((IBinaryOperation)current, stack);
                return true;
            case OperationKind.Unary:
                stack.Push(((IUnaryOperation)current).Operand);
                return true;
            case OperationKind.Conversion:
                stack.Push(((IConversionOperation)current).Operand);
                return true;
            case OperationKind.Argument:
                stack.Push(((IArgumentOperation)current).Value);
                return true;
            case OperationKind.FieldReference:
                if (((IFieldReferenceOperation)current).Instance is { } fieldInstance)
                    stack.Push(fieldInstance);
                return true;
            case OperationKind.SimpleAssignment:
                PushSimpleAssignmentChildrenReversed((ISimpleAssignmentOperation)current, stack);
                return true;
            case OperationKind.ExpressionStatement:
                stack.Push(((IExpressionStatementOperation)current).Operation);
                return true;
            case OperationKind.Return:
                if (((IReturnOperation)current).ReturnedValue is { } returnedValue)
                    stack.Push(returnedValue);
                return true;
            case OperationKind.Block:
                PushReversed(((IBlockOperation)current).Operations, stack);
                return true;
            case OperationKind.Invocation:
                PushInvocationChildrenReversed((IInvocationOperation)current, stack);
                return true;
            case OperationKind.ArrayElementReference:
                PushArrayElementChildrenReversed((IArrayElementReferenceOperation)current, stack);
                return true;
            case OperationKind.PropertyReference:
                PushPropertyChildrenReversed((IPropertyReferenceOperation)current, stack);
                return true;
            case OperationKind.Conditional:
                PushConditionalChildrenReversed((IConditionalOperation)current, stack);
                return true;
            default:
                return TryPushSecondaryChildrenReversed(current, kind, stack);
        }
    }

    private static bool TryPushSecondaryChildrenReversed(
        IOperation current,
        OperationKind kind,
        Stack<IOperation> stack)
    {
        switch (kind)
        {
            case OperationKind.Increment:
            case OperationKind.Decrement:
                stack.Push(((IIncrementOrDecrementOperation)current).Target);
                return true;
            case OperationKind.Parenthesized:
                stack.Push(((IParenthesizedOperation)current).Operand);
                return true;
            case OperationKind.NameOf:
                stack.Push(((INameOfOperation)current).Argument);
                return true;
            case OperationKind.AddressOf:
                stack.Push(((IAddressOfOperation)current).Reference);
                return true;
            case OperationKind.VariableInitializer:
                stack.Push(((IVariableInitializerOperation)current).Value);
                return true;
            case OperationKind.VariableDeclarationGroup:
                PushReversed(((IVariableDeclarationGroupOperation)current).Declarations, stack);
                return true;
            case OperationKind.VariableDeclaration:
                return TryPushVariableDeclarationChildrenReversed((IVariableDeclarationOperation)current, stack);
            case OperationKind.VariableDeclarator:
                return TryPushVariableDeclaratorChildrenReversed((IVariableDeclaratorOperation)current, stack);
            case OperationKind.MethodReference:
                if (((IMethodReferenceOperation)current).Instance is { } methodInstance)
                    stack.Push(methodInstance);
                return true;
            case OperationKind.Labeled:
                if (((ILabeledOperation)current).Operation is { } labeledOperation)
                    stack.Push(labeledOperation);
                return true;
            case OperationKind.YieldReturn:
            case OperationKind.YieldBreak:
                if (((IReturnOperation)current).ReturnedValue is { } yieldValue)
                    stack.Push(yieldValue);
                return true;
            default:
                return false;
        }
    }

    private static void PushBinaryChildrenReversed(IBinaryOperation binary, Stack<IOperation> stack)
    {
        stack.Push(binary.RightOperand);
        stack.Push(binary.LeftOperand);
    }

    private static void PushSimpleAssignmentChildrenReversed(
        ISimpleAssignmentOperation assignment,
        Stack<IOperation> stack)
    {
        stack.Push(assignment.Value);
        stack.Push(assignment.Target);
    }

    private static void PushInvocationChildrenReversed(
        IInvocationOperation invocation,
        Stack<IOperation> stack)
    {
        PushReversed(invocation.Arguments, stack);
        if (invocation.Instance is { } instance)
            stack.Push(instance);
    }

    private static void PushArrayElementChildrenReversed(
        IArrayElementReferenceOperation arrayElement,
        Stack<IOperation> stack)
    {
        PushReversed(arrayElement.Indices, stack);
        stack.Push(arrayElement.ArrayReference);
    }

    private static void PushPropertyChildrenReversed(
        IPropertyReferenceOperation property,
        Stack<IOperation> stack)
    {
        PushReversed(property.Arguments, stack);
        if (property.Instance is { } instance)
            stack.Push(instance);
    }

    private static void PushConditionalChildrenReversed(
        IConditionalOperation conditional,
        Stack<IOperation> stack)
    {
        if (conditional.WhenFalse is { } whenFalse)
            stack.Push(whenFalse);
        stack.Push(conditional.WhenTrue);
        stack.Push(conditional.Condition);
    }

    private static bool TryPushVariableDeclarationChildrenReversed(
        IVariableDeclarationOperation declaration,
        Stack<IOperation> stack)
    {
        if (declaration.Initializer is not null || !declaration.IgnoredDimensions.IsDefaultOrEmpty)
            return false;
        PushReversed(declaration.Declarators, stack);
        return true;
    }

    private static bool TryPushVariableDeclaratorChildrenReversed(
        IVariableDeclaratorOperation declarator,
        Stack<IOperation> stack)
    {
        if (!declarator.IgnoredArguments.IsDefaultOrEmpty)
            return false;
        if (declarator.Initializer is { } initializer)
            stack.Push(initializer);
        return true;
    }

    private static void PushReversed<T>(ImmutableArray<T> items, Stack<IOperation> stack)
        where T : IOperation
    {
        if (items.IsDefaultOrEmpty)
            return;
        for (var index = items.Length - 1; index >= 0; index--)
            stack.Push(items[index]);
    }

    private static void PushChildrenReversedFallback(
        IOperation current,
        Stack<IOperation> stack,
        ref List<IOperation>? children)
    {
        var enumerator = current.ChildOperations.GetEnumerator();
        if (!enumerator.MoveNext())
            return;
        var first = enumerator.Current;
        if (!enumerator.MoveNext())
        {
            stack.Push(first);
            return;
        }
        var second = enumerator.Current;
        if (!enumerator.MoveNext())
        {
            stack.Push(second);
            stack.Push(first);
            return;
        }
        var third = enumerator.Current;
        if (!enumerator.MoveNext())
        {
            stack.Push(third);
            stack.Push(second);
            stack.Push(first);
            return;
        }

        children ??= new List<IOperation>(16);
        children.Add(first);
        children.Add(second);
        children.Add(third);
        do
        {
            children.Add(enumerator.Current);
        }
        while (enumerator.MoveNext());

        var span = CollectionsMarshal.AsSpan(children);
        for (var index = span.Length - 1; index >= 0; index--)
            stack.Push(span[index]);
        children.Clear();
    }

    private static void ClassifyOperation(
        IOperation operation,
        OperationKind kind,
        ref OperationWalkState state)
    {
        switch (kind)
        {
            case OperationKind.Invocation:
                state.AddCallSite((IInvocationOperation)operation);
                break;
            case OperationKind.ArrayElementReference:
            case OperationKind.ImplicitIndexerReference:
                ClassifyRangeAccess(operation, ref state.Flags);
                break;
            case OperationKind.Argument:
                if (IsExpandedParamsArgument((IArgumentOperation)operation))
                    state.Flags.HasExpandedParams = true;
                break;
            case OperationKind.ArrayCreation:
            case OperationKind.CollectionExpression:
                state.Flags.HasLocalArrayCreation = true;
                break;
            case OperationKind.DelegateCreation:
            case OperationKind.LocalFunction:
            case OperationKind.AnonymousFunction:
                state.Flags.HasClosureOrDelegate = true;
                break;
            case OperationKind.Branch:
                if (operation is IBranchOperation { BranchKind: BranchKind.GoTo, Syntax: GotoStatementSyntax branch } &&
                    branch.IsKind(SyntaxKind.GotoStatement))
                {
                    state.Flags.HasUserGoto = true;
                }
                break;
            case OperationKind.VariableDeclarator:
            case OperationKind.Labeled:
            case OperationKind.DeclarationExpression:
            case OperationKind.DeclarationPattern:
                state.AddLocalDeclaration(operation);
                break;
            case OperationKind.Loop:
                if (operation is IForEachLoopOperation)
                    state.AddLocalDeclaration(operation);
                break;
            case OperationKind.RecursivePattern:
            case OperationKind.ListPattern:
                if (operation is IRecursivePatternOperation { DeclaredSymbol: not null } or
                    IListPatternOperation { DeclaredSymbol: not null })
                {
                    state.AddLocalDeclaration(operation);
                }
                break;
            case OperationKind.None:
                if (operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax)
                    state.Flags.HasLocalArrayCreation = true;
                break;
        }
    }

    private static bool IsExpandedParamsArgument(IArgumentOperation argument) =>
        argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection &&
        argument.Value is IArrayCreationOperation { Initializer.ElementValues.Length: > 0 } or
            ICollectionExpressionOperation { Elements.Length: > 0 };

    private static void ClassifyRangeAccess(IOperation operation, ref FeatureFlags flags)
    {
        if (operation is IArrayElementReferenceOperation { Indices: [IRangeOperation] } arrayRange)
        {
            flags.HasLocalArrayCreation = true;
            if (arrayRange.ArrayReference.Type is IArrayTypeSymbol { Rank: 1 })
                flags.HasArrayRanges = true;
            return;
        }

        if (operation is IImplicitIndexerReferenceOperation { Argument: IRangeOperation } indexerRange)
        {
            if (indexerRange.Instance.Type is IArrayTypeSymbol { Rank: 1 })
            {
                flags.HasArrayRanges = true;
                flags.HasLocalArrayCreation = true;
            }
            else if (indexerRange.Instance.Type is IArrayTypeSymbol)
            {
                flags.HasLocalArrayCreation = true;
            }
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
