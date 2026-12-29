using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Compilation;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer(
    CudaEmissionPlan plan,
    CudaFunctionPlan function,
    ImmutableArray<Diagnostic>.Builder diagnostics)
{
    private static readonly string[] TempNames = CreatePrefixedNames("csharp2cuda_temp_", 128);
    private static readonly string[] DerefTempNames = CreateWrappedPrefixedNames("*(csharp2cuda_temp_", ")", 128);
    private static readonly string[] ForContinueLabels = CreatePrefixedNames("csharp2cuda_for_continue_", 32);
    private static readonly string[] DoContinueLabels = CreatePrefixedNames("csharp2cuda_do_continue_", 16);
    private static readonly string[] SwitchCaseLabels = CreatePrefixedNames("csharp2cuda_switch_case_", 16);
    private static readonly string[] SwitchBreakLabels = CreatePrefixedNames("csharp2cuda_switch_break_", 16);
    private static readonly string[] SmallIntStrings = CreateIntegerLiteralCache(-1, 64, string.Empty);
    private static readonly string[] SmallUIntStrings = CreateIntegerLiteralCache(0, 32, "u");
    private static readonly string[] SmallLongStrings = CreateIntegerLiteralCache(-1, 32, "LL");
    private static readonly string[] SmallULongStrings = CreateIntegerLiteralCache(0, 32, "ull");

    private readonly record struct LocalCacheEntry(
        string Code,
        string? AddressCode,
        bool IsArrayView,
        bool IsPointer);

    private readonly record struct ParameterCacheEntry(
        string Code,
        string? AddressCode,
        bool IsGridConstant,
        CudaViewMutability ViewMutability,
        bool PointsToReadOnly);

    private readonly record struct InstanceFieldInfo(
        string? EmittedName,
        bool IsUnsupported,
        bool IsExplicitLayout,
        bool IsInlineArray,
        bool IsInlineArrayBuffer);

    private sealed record ResolvedCallInfo(
        IMethodSymbol TargetMethod,
        bool IsCudaAnyOrder,
        bool IsConsteval,
        bool IsRecordMember,
        CudaCallPlan? Call,
        CudaFunctionPlan? TargetFunction,
        ImmutableArray<int> TemplateOrdinals,
        bool IsPureCall);

    private readonly record struct UserDefinedCallEntry(
        IMethodSymbol Target,
        CudaCallPlan? Call);

    private readonly SemanticModel semanticModel = function.Model;
    private readonly Dictionary<ISymbol, CudaViewMutability> viewMutabilities =
        new(SymbolEqualityComparer.Default);
    private Dictionary<SyntaxNode, string>? patternSwitchBreakLabels;
    private Dictionary<SyntaxNode, string>? switchGotoLabels;
    private readonly bool hasTypeParameters =
        !function.DefinitionSymbol.TypeParameters.IsEmpty ||
        !function.DefinitionSymbol.ContainingType.TypeParameters.IsEmpty;
    private readonly bool hasCaptures = !function.Captures.IsEmpty;
    private readonly bool hasParameters = !plan.Parameters.IsEmpty;
    private readonly bool hasConstantArrays = !plan.ConstantArrays.IsEmpty;
    private bool? hasUserGoto;
    private SyntaxNode? addressTakenMember;
    private HashSet<ILocalSymbol>? addressTakenLocals;
    // Pointer locals declared as pointers to const.
    private HashSet<ILocalSymbol>? readOnlyPointerLocals;
    // The variable that the members of the object initializer being lowered belong to.
    private string? initializedObject;
    private const string ConstructedName = "csharp2cuda_constructed";
    private int temporaryIndex;
    private int labelIndex;
    // The rows of the arrays that have more than one, declared at the start of the function.
    private List<CudaStatementIr>? rows;
    // The names of the collections that the enclosing foreach loops go through.
    private Dictionary<SyntaxNode, string>? collectionNames;
    private Dictionary<ITypeSymbol, ITypeSymbol>? resolvedTypes;
    private Dictionary<ITypeSymbol, string>? formattedTypes;
    private Dictionary<ITypeSymbol, string>? formattedReadOnlyTypes;
    private Dictionary<ISymbol, string>? identifierCache;
    private Dictionary<IOperation, bool>? mayWriteCache;
    private Dictionary<ISymbol, (CudaStructLayout Layout, CudaFieldLayout Field)?>? fieldLayouts;
    private Dictionary<ILocalSymbol, LocalCacheEntry>? localCache;
    private Dictionary<IParameterSymbol, ParameterCacheEntry>? parameterCache;
    private Dictionary<IFieldSymbol, InstanceFieldInfo>? instanceFieldCache;
    private Dictionary<IMethodSymbol, ResolvedCallInfo>? callInfoCache;
    private Dictionary<IMethodSymbol, UserDefinedCallEntry>? userDefinedCallCache;
    private Dictionary<IMethodSymbol, bool>? pureCallCache;
    private Dictionary<ITypeSymbol, IPointerTypeSymbol>? pointerTypes;
    private Dictionary<ITypeSymbol, bool>? hasBufferCache;
    private INamedTypeSymbol? cachedIntType;
    private INamedTypeSymbol? cachedBoolType;

    private static string[] CreatePrefixedNames(string prefix, int count)
    {
        var names = new string[count];
        for (var index = 0; index < count; index++)
            names[index] = string.Create(CultureInfo.InvariantCulture, $"{prefix}{index}");
        return names;
    }

    private static string[] CreateWrappedPrefixedNames(string prefix, string suffix, int count)
    {
        var names = new string[count];
        for (var index = 0; index < count; index++)
            names[index] = string.Create(CultureInfo.InvariantCulture, $"{prefix}{index}{suffix}");
        return names;
    }

    private static string[] CreateIntegerLiteralCache(int min, int max, string suffix)
    {
        var values = new string[max - min + 1];
        for (var value = min; value <= max; value++)
        {
            values[value - min] = suffix.Length == 0
                ? value.ToString(CultureInfo.InvariantCulture)
                : string.Create(CultureInfo.InvariantCulture, $"{value}{suffix}");
        }
        return values;
    }

    private INamedTypeSymbol IntType =>
        cachedIntType ??= semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);

    private INamedTypeSymbol BoolType =>
        cachedBoolType ??= semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);

    private string GetIdentifierCached(ISymbol symbol)
    {
        var cache = identifierCache ??= new Dictionary<ISymbol, string>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(symbol, out var name))
            return name;
        name = plan.GetIdentifier(symbol);
        cache[symbol] = name;
        return name;
    }

    private IPointerTypeSymbol GetPointerType(ITypeSymbol type)
    {
        var cache = pointerTypes ??= new Dictionary<ITypeSymbol, IPointerTypeSymbol>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(type, out var cached))
            return cached;
        var created = semanticModel.Compilation.CreatePointerTypeSymbol(type);
        cache[type] = created;
        return created;
    }

    private bool HasUserGoto => hasUserGoto ??= function.Syntax.GetFeatures(semanticModel).HasUserGoto;

    private IOperation? GetOperation(SyntaxNode syntax) =>
        function.Syntax.TryGetSyntaxOperation(syntax, out var operation)
            ? operation
            : semanticModel.GetOperation(syntax);

    private Optional<object?> GetConstantValue(ExpressionSyntax expression)
    {
        if (function.Syntax.TryGetSyntaxOperation(expression, out var operation))
        {
            var unwrapped = UnwrapImplicitConversions(operation);
            if (unwrapped is not null)
            {
                if (unwrapped.ConstantValue.HasValue)
                    return unwrapped.ConstantValue;
                if (unwrapped.Kind is OperationKind.Literal or OperationKind.Binary or OperationKind.Unary or
                    OperationKind.LocalReference or OperationKind.ParameterReference or OperationKind.FieldReference or
                    OperationKind.PropertyReference or OperationKind.EventReference or OperationKind.MethodReference or
                    OperationKind.Invocation or OperationKind.AddressOf or
                    OperationKind.Increment or OperationKind.Decrement or OperationKind.ObjectCreation or
                    OperationKind.ArrayElementReference or OperationKind.ImplicitIndexerReference or
                    OperationKind.InlineArrayAccess or OperationKind.DefaultValue)
                {
                    return default;
                }
            }
        }
        return semanticModel.GetConstantValue(expression);
    }

    private ITypeSymbol? GetExpressionType(ExpressionSyntax expression) =>
        function.Syntax.TryGetSyntaxOperation(expression, out var operation) &&
        UnwrapImplicitConversions(operation)?.Type is { } operationType
            ? operationType
            : semanticModel.GetTypeInfo(expression).Type;

    private ILocalSymbol? GetLocalSymbol(IdentifierNameSyntax name)
    {
        if (function.Syntax.TryGetSyntaxOperation(name, out var operation))
        {
            var unwrapped = UnwrapImplicitConversions(operation);
            if (unwrapped is not null)
            {
                if (unwrapped.Kind == OperationKind.LocalReference)
                    return ((ILocalReferenceOperation)unwrapped).Local;
                if (unwrapped.Kind != OperationKind.None)
                    return null;
            }
        }
        return semanticModel.GetSymbolInfo(name).Symbol as ILocalSymbol;
    }

    private ILocalSymbol? GetDeclaredLocalSymbol(VariableDeclaratorSyntax declarator) =>
        GetOperation(declarator) is IVariableDeclaratorOperation variableDeclarator
            ? variableDeclarator.Symbol
            : semanticModel.GetDeclaredSymbol(declarator) as ILocalSymbol;

    private static IOperation GetFirstChildOperation(IOperation operation)
    {
        foreach (var child in operation.ChildOperations)
            return child;
        throw new InvalidOperationException("Expected at least one child operation.");
    }

    private static IOperation GetSingleChildOperation(IOperation operation)
    {
        IOperation? single = null;
        foreach (var child in operation.ChildOperations)
        {
            if (single is not null)
                throw new InvalidOperationException("Expected a single child operation.");
            single = child;
        }
        return single ?? throw new InvalidOperationException("Expected a single child operation.");
    }

    private static void GetTwoChildOperations(
        IOperation operation,
        out IOperation first,
        out IOperation second)
    {
        IOperation? firstChild = null;
        foreach (var child in operation.ChildOperations)
        {
            if (firstChild is null)
            {
                firstChild = child;
                continue;
            }
            first = firstChild;
            second = child;
            return;
        }
        throw new InvalidOperationException("Expected two child operations.");
    }

    private static bool TryGetTwoChildOperations(
        IOperation operation,
        [NotNullWhen(true)] out IOperation? first,
        [NotNullWhen(true)] out IOperation? second)
    {
        IOperation? firstChild = null;
        IOperation? secondChild = null;
        foreach (var child in operation.ChildOperations)
        {
            if (firstChild is null)
            {
                firstChild = child;
            }
            else if (secondChild is null)
            {
                secondChild = child;
            }
            else
            {
                first = null;
                second = null;
                return false;
            }
        }
        if (firstChild is not null && secondChild is not null)
        {
            first = firstChild;
            second = secondChild;
            return true;
        }
        first = null;
        second = null;
        return false;
    }

    public CudaFunctionBodyIr? Lower()
    {
        if (function.Asm is { } asm)
            return LowerAsmBody(asm);
        if (function.HasAsmAttribute)
            return null;
        hasUserGoto ??= function.Syntax.GetFeatures(semanticModel).HasUserGoto;
        var body = LowerFunctionBody();
        return body is null || ((rows is null || rows.Count == 0) && functionsSharedDeclarations.Count == 0)
            ? body
            : new CudaFunctionBodyIr(body.Body with
            {
                Statements = rows is null
                    ? [.. functionsSharedDeclarations, .. body.Body.Statements]
                    : [.. rows, .. functionsSharedDeclarations, .. body.Body.Statements]
            });
    }

    private CudaFunctionBodyIr? LowerFunctionBody()
    {
        if (function.Syntax.Node is RecordDeclarationSyntax record)
            return LowerRecordConstructor(record);

        if (function.IsConstructor)
            return LowerDeclaredConstructor();

        if (function.Syntax.Body is { } body)
        {
            return new CudaFunctionBodyIr(LowerBlock(
                body,
                function.Syntax.GetBodyRoot(semanticModel) as IBlockOperation));
        }

        if (function.Syntax.ExpressionBodyExpression is { } expression)
        {
            var bodyRoot = UnwrapBodyExpressionOperation(function.Syntax.GetBodyRoot(semanticModel));
            var contextualConversion = FindContextualConversionOperation(
                function.Syntax.GetRootMemberOperation(semanticModel) ??
                    (function.Syntax.ExpressionBody is { } arrow ? GetOperation(arrow) : null),
                expression);
            CudaStatementIr statement = function.Symbol.ReturnsVoid
                ? new CudaExpressionStatementIr(
                    LowerExpressionWithOperation(expression, bodyRoot),
                    expression.GetLocation())
                : new CudaReturnStatementIr(
                    function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly
                        ? LowerReferenceExpressionWithOperation(expression, bodyRoot)
                        : contextualConversion is null
                            ? LowerExpressionWithOperation(expression, bodyRoot)
                            : LowerOperation(contextualConversion),
                    expression.GetLocation());
            return new CudaFunctionBodyIr(new CudaBlockStatementIr(
                [statement],
                function.Syntax.GetLocation()));
        }

        ReportUnsupported(function.Syntax.Node);
        return null;
    }

    private static IOperation? UnwrapBodyExpressionOperation(IOperation? root)
    {
        if (root is IBlockOperation { Operations: [var single] })
            root = single;
        return root switch
        {
            IReturnOperation { ReturnedValue: { } returned } => returned,
            IExpressionStatementOperation statement => statement.Operation,
            _ => root
        };
    }

    // A declared constructor starts from zero, or from what this(...) constructs, then runs the initializers of its
    // record and its body.
    private CudaFunctionBodyIr LowerDeclaredConstructor()
    {
        var location = function.Syntax.Identifier.GetLocation();
        var type = function.Symbol.ContainingType;
        PrefixBuffer statements = default;
        var start = new CudaValueIr("{}", type, CudaEffectIr.None, true, location);
        if (function.Syntax.Node is ConstructorDeclarationSyntax { Initializer: { } chained })
        {
            var constructed = LowerThisConstructor(chained);
            statements.AddRange(constructed.Prefix);
            start = constructed.Value;
        }
        statements.Add(new CudaVariableDeclarationStatementIr(
            FormatType(type, false, location),
            ConstructedName,
            start,
            false,
            location));
        if (function.Syntax.InitializedRecord is { } record)
            AddRecordInitializers(record, ref statements);
        if (function.Syntax.Body is { } body)
        {
            statements.AddRange(LowerBlock(
                body,
                function.Syntax.GetBodyRoot(semanticModel) as IBlockOperation).Statements);
        }
        else if (function.Syntax.ExpressionBodyExpression is { } expression)
        {
            var bodyRoot = UnwrapBodyExpressionOperation(function.Syntax.GetBodyRoot(semanticModel));
            statements.Add(new CudaExpressionStatementIr(
                LowerExpressionWithOperation(expression, bodyRoot),
                expression.GetLocation()));
        }
        statements.Add(new CudaReturnStatementIr(ReferenceExpression(ConstructedName, type, location), location));
        return new CudaFunctionBodyIr(new CudaBlockStatementIr(statements.ToImmutable(), function.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerThisConstructor(ConstructorInitializerSyntax syntax)
    {
        var operation = GetOperation(syntax);
        if (operation is IExpressionStatementOperation statement)
            operation = statement.Operation;
        if (operation is not IInvocationOperation { TargetMethod: { } constructor } invocation)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }
        var structure = function.Symbol.ContainingType;
        if (constructor.IsImplicitlyDeclared && invocation.Arguments.IsEmpty)
            return ValueExpression(new CudaValueIr("{}", structure, CudaEffectIr.None, true, syntax));
        if (CudaEmissionPlan.IsGeneratedRecordMember(constructor) &&
            !CudaEmissionPlan.HasRecordInitializers(constructor) &&
            plan.TryGetStruct(structure, out var recordPlan))
        {
            return LowerPositionalRecordCreation(invocation.Arguments, syntax, structure, constructor, recordPlan);
        }
        return TryGetUserDefinedCall(constructor, out var target, out var call)
            ? LowerConstructorCall(invocation.Arguments, syntax, structure, target, call)
            : UnsupportedExpression(invocation);
    }

    private CudaExpressionIr LowerConstructorCall(
        ImmutableArray<IArgumentOperation> creationArguments,
        SyntaxNode syntax,
        INamedTypeSymbol structure,
        IMethodSymbol target,
        CudaCallPlan call)
    {
        PrefixBuffer prefix = default;
        var arguments = LowerConstructorArguments(creationArguments, target, ref prefix);
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(FormatCall(call, arguments), structure, CudaEffectIr.Call, false, syntax));
    }

    // The constructor of a record sets the properties C# generates from the parameters first, then runs the
    // initializers in the order written. A parameter whose member the record declares reaches it only through them.
    private CudaFunctionBodyIr? LowerRecordConstructor(RecordDeclarationSyntax record)
    {
        var location = record.Identifier.GetLocation();
        var type = function.Symbol.ContainingType;
        if (!plan.TryGetStruct(type, out var structure))
        {
            ReportUnsupported(record);
            return null;
        }
        const string constructed = ConstructedName;
        PrefixBuffer statements = default;
        statements.Add(new CudaVariableDeclarationStatementIr(
            FormatType(type, false, location),
            constructed,
            new CudaValueIr("{}", type, CudaEffectIr.None, true, location),
            false,
            location));
        var components = CudaEmissionPlan.GetRecordComponents(type);
        for (var index = 0; index < components.Length; index++)
        {
            if (!IsGeneratedComponent(structure, components[index]))
                continue;
            var parameter = function.Symbol.Parameters[index];
            statements.Add(CreateAssignmentStatement(
                $"({constructed}).{GetIdentifierCached(components[index])}",
                new CudaValueIr(
                    parameter.RefKind == RefKind.None ? GetIdentifierCached(parameter) : $"*({GetIdentifierCached(parameter)})",
                    parameter.Type,
                    CudaEffectIr.Read,
                    true,
                    location),
                location));
        }
        AddRecordInitializers(record, ref statements);
        statements.Add(new CudaReturnStatementIr(ReferenceExpression(constructed, type, location), location));
        return new CudaFunctionBodyIr(new CudaBlockStatementIr(statements.ToImmutable(), record.GetLocation()));
    }

    private void AddRecordInitializers(
        TypeDeclarationSyntax record,
        ref PrefixBuffer statements)
    {
        foreach (var (member, clause) in CudaFunctionSource.GetInstanceInitializers(record))
        {
            ISymbol? symbol;
            IOperation? value;
            switch (GetOperation(clause))
            {
                case IFieldInitializerOperation field:
                    symbol = field.InitializedFields.Length == 1
                        ? field.InitializedFields[0]
                        : semanticModel.GetDeclaredSymbol(member);
                    value = field.Value;
                    break;
                case IPropertyInitializerOperation property:
                    symbol = property.InitializedProperties.Length == 1
                        ? property.InitializedProperties[0]
                        : semanticModel.GetDeclaredSymbol(member);
                    value = property.Value;
                    break;
                default:
                    symbol = semanticModel.GetDeclaredSymbol(member);
                    value = null;
                    break;
            }
            if (symbol is null || value is null)
            {
                ReportUnsupported(member);
                continue;
            }
            var lowered = LowerOperation(value);
            statements.AddRange(lowered.Prefix);
            statements.Add(CreateAssignmentStatement(
                $"({ConstructedName}).{GetIdentifierCached(symbol)}",
                lowered.Value,
                clause.GetLocation()));
        }
    }

    // True when the member is the property that C# generates from a parameter of the record.
    private static bool IsGeneratedComponent(CudaStructPlan structure, ISymbol component)
    {
        foreach (ref readonly var property in CollectionsMarshal.AsSpan(structure.Properties))
        {
            if (property.Declaration is ParameterSyntax &&
                string.Equals(property.Symbol.Name, component.Name, StringComparison.Ordinal))
            {
                return true;
            }
        }
        return false;
    }

    private CudaBlockStatementIr LowerBlock(BlockSyntax syntax, IBlockOperation? blockOperation = null) =>
        blockOperation is not null && ReferenceEquals(blockOperation.Syntax, syntax)
            ? new(ScopeAroundLabels(LowerBlockStatements(syntax.Statements, blockOperation.Operations)), syntax.GetLocation())
            : new(ScopeAroundLabels(LowerStatements(syntax.Statements)), syntax.GetLocation());

    private ImmutableArray<CudaStatementIr> LowerBlockStatements(
        SyntaxList<StatementSyntax> statements,
        ImmutableArray<IOperation> operations)
    {
        var statementCount = statements.Count;
        if (statementCount == 0)
            return [];
        var operationIndex = 0;
        if (statementCount == 1)
        {
            var single = statements[0];
            if (TryParseUnroll(single, out var singleParsed))
            {
                if (singleParsed.Pragma is not null)
                    ReportInvalidUnroll(singleParsed.Location, InvalidUnrollPlacementMessage);
                return [];
            }
            var singleOp = MatchStatementOperation(single, operations, ref operationIndex);
            return [LowerStatement(single, singleOp)];
        }
        var buffer = new CudaStatementIr[statementCount];
        var count = 0;
        PendingUnroll? pending = null;
        foreach (var statement in statements)
        {
            var statementOperation = MatchStatementOperation(statement, operations, ref operationIndex);
            if (TryParseUnroll(statement, out var parsed))
            {
                if (pending is not null)
                {
                    ReportInvalidUnroll(statement.GetLocation(), InvalidUnrollPlacementMessage);
                    pending = new PendingUnroll(null, statement.GetLocation());
                }
                else
                {
                    pending = parsed;
                }
                continue;
            }

            if (pending is { } directive)
            {
                pending = null;
                buffer[count++] = LowerStatementAfterPendingUnrollWithOperation(statement, directive, statementOperation);
                continue;
            }

            buffer[count++] = LowerStatement(statement, statementOperation);
        }
        if (pending is { Pragma: not null } dangling)
            ReportInvalidUnroll(dangling.Location, InvalidUnrollPlacementMessage);
        if (count == 0)
            return [];
        if (count == buffer.Length)
            return ImmutableCollectionsMarshal.AsImmutableArray(buffer);
        return [.. buffer.AsSpan(0, count)];
    }

    private static IOperation? MatchStatementOperation(
        StatementSyntax statement,
        ImmutableArray<IOperation> operations,
        ref int operationIndex)
    {
        var index = operationIndex;
        while (index < operations.Length &&
            operations[index].IsImplicit &&
            !ReferenceEquals(operations[index].Syntax, statement))
        {
            index++;
        }
        if (index < operations.Length && ReferenceEquals(operations[index].Syntax, statement))
        {
            operationIndex = index + 1;
            return operations[index];
        }
        return null;
    }

    private CudaStatementIr LowerStatementAfterPendingUnrollWithOperation(
        StatementSyntax statement,
        PendingUnroll directive,
        IOperation? statementOperation)
    {
        if (statement is ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax)
            return LowerStatementWithUnrollOperation(statement, directive.Pragma, statementOperation);
        if (directive.Pragma is not null)
            ReportInvalidUnroll(directive.Location, InvalidUnrollPlacementMessage);
        return LowerStatement(statement, statementOperation);
    }

    private CudaStatementIr LowerStatementWithUnrollOperation(
        StatementSyntax statement,
        CudaUnrollPragma? unroll,
        IOperation? statementOperation) =>
        statement switch
        {
            ForStatementSyntax loop => LowerFor(loop, statementOperation as IForLoopOperation) with { Unroll = unroll },
            ForEachStatementSyntax loop => LowerForEach(loop, statementOperation as IForEachLoopOperation) with { Unroll = unroll },
            WhileStatementSyntax loop => LowerWhileStatement(loop, statementOperation as IWhileLoopOperation) with { Unroll = unroll },
            DoStatementSyntax loop => LowerDoStatement(loop, statementOperation as IWhileLoopOperation) with { Unroll = unroll },
            _ => LowerStatement(statement, statementOperation)
        };

    // A user goto in C++ may not jump past a temporary introduced for a lowered statement in the same block.
    private ImmutableArray<CudaStatementIr> ScopeAroundLabels(ImmutableArray<CudaStatementIr> statements)
    {
        if (!HasUserGoto || !HasDirectLabel(statements))
            return statements;
        var result = ImmutableArray.CreateBuilder<CudaStatementIr>(statements.Length);
        foreach (var statement in statements)
            AddScopedAroundLabels(statement, result);
        return FinishBuilder(result);
    }

    private static bool HasDirectLabel(ImmutableArray<CudaStatementIr> statements)
    {
        foreach (var statement in statements)
        {
            if (ContainsDirectLabel(statement))
                return true;
        }
        return false;
    }

    private static bool ContainsDirectLabel(CudaStatementIr statement) => statement switch
    {
        CudaLabelStatementIr => true,
        CudaStatementGroupIr group => HasDirectLabel(group.Statements),
        _ => false
    };

    private static bool IsUserDeclaration(CudaStatementIr statement)
    {
        if (statement is CudaVariableDeclarationStatementIr or CudaFixedArrayDeclarationStatementIr or
            CudaStorageDeclarationStatementIr)
        {
            return true;
        }
        if (statement is CudaStatementGroupIr group)
        {
            foreach (var child in group.Statements)
            {
                if (IsUserDeclaration(child))
                    return true;
            }
        }
        return false;
    }

    private static void AddScopedAroundLabels(
        CudaStatementIr statement,
        ImmutableArray<CudaStatementIr>.Builder result)
    {
        if (statement is CudaStatementGroupIr group && ContainsDirectLabel(group))
        {
            foreach (var child in group.Statements)
                AddScopedAroundLabels(child, result);
            return;
        }
        if (!IsUserDeclaration(statement) &&
            statement is not (CudaLabelStatementIr or CudaBlockStatementIr or
                CudaForStatementIr or CudaWhileStatementIr or CudaDoWhileStatementIr) &&
            DeclaresInItsScope(statement))
        {
            result.Add(new CudaBlockStatementIr([statement], statement.Location));
            return;
        }
        result.Add(statement);
    }

    private CudaStatementIr LowerStatement(StatementSyntax syntax, IOperation? operation = null) => syntax.Kind() switch
    {
        SyntaxKind.Block => LowerBlock((BlockSyntax)syntax, operation as IBlockOperation),
        SyntaxKind.LocalDeclarationStatement => LowerLocalDeclaration((LocalDeclarationStatementSyntax)syntax, operation as IVariableDeclarationGroupOperation),
        SyntaxKind.ExpressionStatement => LowerExpressionStatement((ExpressionStatementSyntax)syntax, operation as IExpressionStatementOperation),
        SyntaxKind.IfStatement => LowerIfStatement((IfStatementSyntax)syntax, operation as IConditionalOperation),
        SyntaxKind.WhileStatement => LowerWhileStatement((WhileStatementSyntax)syntax, operation as IWhileLoopOperation),
        SyntaxKind.DoStatement => LowerDoStatement((DoStatementSyntax)syntax, operation as IWhileLoopOperation),
        SyntaxKind.ForStatement => LowerFor((ForStatementSyntax)syntax, operation as IForLoopOperation),
        SyntaxKind.ForEachStatement => LowerForEach((ForEachStatementSyntax)syntax, operation as IForEachLoopOperation),
        SyntaxKind.SwitchStatement => LowerSwitch((SwitchStatementSyntax)syntax, operation as ISwitchOperation),
        SyntaxKind.LabeledStatement => LowerLabeledStatement((LabeledStatementSyntax)syntax, operation as ILabeledOperation),
        SyntaxKind.GotoStatement or SyntaxKind.GotoCaseStatement or SyntaxKind.GotoDefaultStatement =>
            LowerGotoStatement((GotoStatementSyntax)syntax, operation as IBranchOperation),
        SyntaxKind.ReturnStatement => LowerReturn((ReturnStatementSyntax)syntax, operation as IReturnOperation),
        SyntaxKind.BreakStatement => LowerBreak((BreakStatementSyntax)syntax),
        SyntaxKind.ContinueStatement => new CudaContinueStatementIr(syntax.GetLocation()),
        SyntaxKind.LocalFunctionStatement or SyntaxKind.EmptyStatement =>
            new CudaEmptyStatementIr(syntax.GetLocation()),
        _ => UnsupportedStatement(syntax)
    };

    private CudaExpressionStatementIr LowerExpressionStatement(
        ExpressionStatementSyntax expression,
        IExpressionStatementOperation? statementOperation = null) =>
        new(
            statementOperation is not null
                ? LowerExpressionWithOperation(expression.Expression, statementOperation.Operation)
                : LowerExpression(expression.Expression),
            expression.GetLocation());

    private CudaIfStatementIr LowerIfStatement(
        IfStatementSyntax conditional,
        IConditionalOperation? conditionalOperation = null) =>
        new(
            conditionalOperation is not null
                ? LowerConditionWithOperation(conditional.Condition, conditionalOperation.Condition)
                : LowerCondition(conditional, conditional.Condition),
            LowerStatement(conditional.Statement, conditionalOperation?.WhenTrue),
            conditional.Else is null ? null : LowerStatement(conditional.Else.Statement, conditionalOperation?.WhenFalse),
            conditional.GetLocation());

    private CudaWhileStatementIr LowerWhileStatement(
        WhileStatementSyntax loop,
        IWhileLoopOperation? loopOperation = null) =>
        new(
            loopOperation is not null
                ? LowerConditionWithOperation(loop.Condition, loopOperation.Condition)
                : LowerCondition(loop, loop.Condition),
            LowerStatement(loop.Statement, loopOperation?.Body),
            loop.GetLocation());

    private CudaDoWhileStatementIr LowerDoStatement(
        DoStatementSyntax loop,
        IWhileLoopOperation? loopOperation = null) =>
        new(
            ScopeForContinue(LowerStatement(loop.Statement, loopOperation?.Body), loop, loop.Statement),
            loopOperation is not null
                ? LowerConditionWithOperation(loop.Condition, loopOperation.Condition)
                : LowerCondition(loop, loop.Condition),
            NewDoContinueLabel(),
            loop.GetLocation());

    private CudaReturnStatementIr LowerReturn(
        ReturnStatementSyntax syntax,
        IReturnOperation? returnOperation = null)
    {
        if (syntax.Expression is null)
        {
            // A constructor's function returns the value it constructs.
            return new CudaReturnStatementIr(
                function.IsConstructor
                    ? ReferenceExpression(ConstructedName, function.Symbol.ContainingType, syntax)
                    : null,
                syntax.GetLocation());
        }
        var returned = returnOperation is not null
            ? returnOperation.ReturnedValue
            : GetOperation(syntax) is IReturnOperation operation
                ? operation.ReturnedValue
                : null;
        var expression = function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly
            ? returned is null
                ? LowerReferenceExpression(syntax.Expression)
                : LowerReferenceOperation(returned)
            : returned is null
                ? LowerExpression(syntax.Expression)
                : LowerOperation(returned);
        if (returned is not null)
            RejectDroppedConst(function.Symbol.ReturnType, returned, false);
        return new CudaReturnStatementIr(expression, syntax.GetLocation());
    }

    private CudaStatementIr LowerLocalDeclaration(
        LocalDeclarationStatementSyntax syntax,
        IVariableDeclarationGroupOperation? declarationGroup = null)
    {
        if (plan.TryGetFixedLocalArray(syntax, out var fixedArray))
            return LowerFixedArray(syntax, fixedArray, declarationGroup);

        if (syntax.Declaration.Variables.Count == 1 &&
            syntax.Declaration.Variables[0].Initializer?.Value is { RawKind: (int)SyntaxKind.StackAllocArrayCreationExpression } &&
            TryLowerRuntimeStackAllocDeclaration(syntax, out var runtimeStackAlloc))
        {
            return runtimeStackAlloc;
        }

        return LowerVariableDeclaration(syntax.Declaration, syntax.Modifiers, syntax, declarationGroup);
    }

    // .NET zeroes locals. A pointer to one, or the elements of a buffer in it, can be read before every part is
    // assigned, so those start as zero here too.
    private bool IsReadableWithoutAssignment(ILocalSymbol local, VariableDeclaratorSyntax variable)
    {
        if (HasBuffer(local.Type))
            return true;
        SyntaxNode? member = null;
        for (var current = variable.Parent; current is not null; current = current.Parent)
        {
            if (current is MemberDeclarationSyntax or LocalFunctionStatementSyntax)
            {
                member = current;
                break;
            }
        }
        return member is not null && GetAddressTakenLocals(member).Contains(local);
    }

    private HashSet<ILocalSymbol> GetAddressTakenLocals(SyntaxNode member)
    {
        if (ReferenceEquals(addressTakenMember, member) && addressTakenLocals is not null)
            return addressTakenLocals;
        var locals = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        foreach (var node in member.DescendantNodes())
        {
            if (node is PrefixUnaryExpressionSyntax address &&
                address.IsKind(SyntaxKind.AddressOfExpression))
            {
                foreach (var operandNode in address.Operand.DescendantNodesAndSelf())
                {
                    if (operandNode is IdentifierNameSyntax name &&
                        GetLocalSymbol(name) is { } local)
                    {
                        locals.Add(local);
                    }
                }
            }
        }
        addressTakenMember = member;
        addressTakenLocals = locals;
        return locals;
    }

    private bool HasBuffer(ITypeSymbol type)
    {
        if (type is not INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure)
            return false;
        var cache = hasBufferCache ??= new Dictionary<ITypeSymbol, bool>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(structure, out var cached))
            return cached;
        var result = ComputeHasBuffer(structure);
        cache[structure] = result;
        return result;
    }

    private bool ComputeHasBuffer(INamedTypeSymbol structure)
    {
        foreach (var attribute in structure.GetAttributes())
        {
            if (string.Equals(attribute.AttributeClass?.Name, "InlineArrayAttribute", StringComparison.Ordinal))
                return true;
        }
        foreach (var member in structure.GetMembers())
        {
            if (member is IFieldSymbol { IsStatic: false } field &&
                (field.IsFixedSizeBuffer || HasBuffer(field.Type)))
            {
                return true;
            }
        }
        return false;
    }

    private static IVariableDeclaratorOperation? FindVariableDeclaratorOperation(
        IVariableDeclarationGroupOperation? declarationGroup,
        VariableDeclaratorSyntax variable)
    {
        if (declarationGroup is null)
            return null;
        foreach (var declaration in declarationGroup.Declarations)
        {
            foreach (var declarator in declaration.Declarators)
            {
                if (ReferenceEquals(declarator.Syntax, variable))
                    return declarator;
            }
        }
        return null;
    }

    private CudaStatementIr LowerVariableDeclaration(
        VariableDeclarationSyntax declaration,
        SyntaxTokenList modifiers,
        SyntaxNode ownerSyntax,
        IVariableDeclarationGroupOperation? declarationGroup = null)
    {
        if (declaration.Variables.Count == 1)
        {
            var singleVariable = declaration.Variables[0];
            var singleOp = FindVariableDeclaratorOperation(declarationGroup, singleVariable) ??
                GetOperation(singleVariable) as IVariableDeclaratorOperation;
            if ((singleOp?.Symbol ?? semanticModel.GetDeclaredSymbol(singleVariable) as ILocalSymbol) is not { } singleLocal)
                return new CudaStatementGroupIr([], ownerSyntax.GetLocation());
            if (singleLocal.RefKind == RefKind.None)
            {
                return LowerSingleValueLocalDeclaration(
                    singleLocal,
                    singleVariable,
                    singleOp,
                    declaration,
                    modifiers,
                    ownerSyntax);
            }
            PrefixBuffer refStatements = default;
            LowerRefLocalDeclaration(singleLocal, singleVariable, declaration, ref refStatements);
            return WrapStatementsOrSingle(refStatements.ToImmutable(), ownerSyntax);
        }

        PrefixBuffer statements = default;
        foreach (var variable in declaration.Variables)
        {
            var variableOperation = FindVariableDeclaratorOperation(declarationGroup, variable) ??
                GetOperation(variable) as IVariableDeclaratorOperation;
            if ((variableOperation?.Symbol ?? semanticModel.GetDeclaredSymbol(variable) as ILocalSymbol) is not { } local)
                continue;
            if (local.RefKind != RefKind.None)
                LowerRefLocalDeclaration(local, variable, declaration, ref statements);
            else
                LowerValueLocalDeclaration(local, variable, variableOperation, declaration, modifiers, ref statements);
        }
        return WrapStatementsOrSingle(statements.ToImmutable(), ownerSyntax);
    }

    private static CudaStatementIr WrapStatementsOrSingle(
        ImmutableArray<CudaStatementIr> statements,
        SyntaxNode ownerSyntax) =>
        statements.Length == 1 && statements[0] is not CudaBlockStatementIr
            ? statements[0]
            : new CudaStatementGroupIr(statements, ownerSyntax.GetLocation());

    private CudaStatementIr LowerSingleValueLocalDeclaration(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        IVariableDeclaratorOperation? variableOperation,
        VariableDeclarationSyntax declaration,
        SyntaxTokenList modifiers,
        SyntaxNode ownerSyntax)
    {
        var statement = BuildValueLocalDeclaration(
            local,
            variable,
            variableOperation,
            declaration,
            modifiers,
            out var initializerPrefix);
        return initializerPrefix.IsEmpty
            ? statement
            : new CudaStatementGroupIr(AppendPrefix(initializerPrefix, statement), ownerSyntax.GetLocation());
    }

    private void LowerRefLocalDeclaration(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        VariableDeclarationSyntax declaration,
        ref PrefixBuffer statements)
    {
        if (variable.Initializer is null)
        {
            ReportUnsupported(variable);
            return;
        }
        var reference = LowerReferenceExpression(variable.Initializer.Value);
        statements.AddRange(reference.Prefix);
        var refDeepReadOnly = local.Type is IPointerTypeSymbol && reference.Value.HoldsReadOnlyPointer;
        var typeName = FormatType(local.Type, refDeepReadOnly, declaration.Type);
        if (refDeepReadOnly)
            (readOnlyPointerLocals ??= new(SymbolEqualityComparer.Default)).Add(local);
        if (local.Type is IPointerTypeSymbol &&
            (reference.Value.PointsToReadOnlySlot || local.RefKind == RefKind.RefReadOnly))
        {
            typeName += " const";
        }
        else if (local.RefKind == RefKind.RefReadOnly)
        {
            typeName = "const " + typeName;
        }
        statements.Add(new CudaVariableDeclarationStatementIr(
            typeName + "*",
            GetIdentifierCached(local),
            reference.Value,
            false,
            variable.GetLocation()));
    }

    private void LowerValueLocalDeclaration(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        IVariableDeclaratorOperation? variableOperation,
        VariableDeclarationSyntax declaration,
        SyntaxTokenList modifiers,
        ref PrefixBuffer statements)
    {
        var statement = BuildValueLocalDeclaration(
            local,
            variable,
            variableOperation,
            declaration,
            modifiers,
            out var initializerPrefix);
        if (!initializerPrefix.IsEmpty)
            statements.AddRange(initializerPrefix);
        statements.Add(statement);
    }

    private CudaVariableDeclarationStatementIr BuildValueLocalDeclaration(
        ILocalSymbol local,
        VariableDeclaratorSyntax variable,
        IVariableDeclaratorOperation? variableOperation,
        VariableDeclarationSyntax declaration,
        SyntaxTokenList modifiers,
        out ImmutableArray<CudaStatementIr> initializerPrefix)
    {
        CudaExpressionIr? initializer = null;
        var initializerSyntax = variable.Initializer?.Value;
        IOperation? initializerOperation = null;
        if (initializerSyntax is not null)
        {
            var initializerValueOp = variableOperation?.Initializer?.Value;
            initializerOperation = UnwrapImplicitConversions(initializerValueOp);
            var contextualConversion = MatchContextualConversion(initializerValueOp, initializerSyntax);
            initializer = contextualConversion is not null
                ? LowerOperation(contextualConversion)
                : LowerExpressionWithOperation(initializerSyntax, initializerOperation);
        }
        else if (IsReadableWithoutAssignment(local, variable) ||
            local.Type is IPointerTypeSymbol && plan.IsArrayHolder(local))
        {
            initializer = ValueExpression(new CudaValueIr(
                "{}",
                local.Type,
                CudaEffectIr.None,
                true,
                variable));
        }
        initializerPrefix = initializer is null ? [] : initializer.Prefix;
        var viewMutability = initializer?.Value.ViewMutability ?? CudaViewMutability.None;
        if (viewMutability != CudaViewMutability.None)
            viewMutabilities[local] = viewMutability;
        var isPointer = local.Type is IPointerTypeSymbol;
        var readOnlyPointer = isPointer &&
            (viewMutability == CudaViewMutability.ReadOnly ||
             initializer?.Value.PointsToReadOnly == true ||
             initializerSyntax is not null &&
             (initializerOperation ?? GetOperation(initializerSyntax)) is { } pointerInitOp &&
             IsReadOnlyPointerExpression(pointerInitOp));
        if (readOnlyPointer)
            (readOnlyPointerLocals ??= new(SymbolEqualityComparer.Default)).Add(local);
        var localTypeName = TryFormatPrimitiveSpecialType(local.Type.SpecialType);
        var isArrayView = false;
        if (localTypeName is null)
        {
            isArrayView = !isPointer &&
                local.Type.SpecialType == SpecialType.None &&
                plan.IsArrayViewType(local.Type);
            var deepReadOnly = viewMutability == CudaViewMutability.ReadOnly || readOnlyPointer;
            localTypeName = (local.Type is INamedTypeSymbol { TypeKind: TypeKind.Struct or TypeKind.Class } &&
                CudaFunctionsMetadata.IsInFunctionsNamespace(local.Type)
                ? TryGetFunctionsLocalTypeName(local, initializerSyntax, declaration.Type.GetLocation(), initializerOperation)
                : null) ??
                FormatType(local.Type, deepReadOnly, declaration.Type);
        }
        var localName = GetIdentifierCached(local);
        (localCache ??= new Dictionary<ILocalSymbol, LocalCacheEntry>(ReferenceEqualityComparer.Instance))[local] =
            new LocalCacheEntry(localName, null, isArrayView, isPointer);
        return new CudaVariableDeclarationStatementIr(
            localTypeName,
            localName,
            initializer?.Value,
            modifiers.Count > 0 && modifiers.Any(SyntaxKind.ConstKeyword),
            variable.GetLocation());
    }

    private static IOperation? UnwrapImplicitConversions(IOperation? operation)
    {
        while (operation is { Kind: OperationKind.Conversion, IsImplicit: true })
            operation = ((IConversionOperation)operation).Operand;
        return operation;
    }

    private static IConversionOperation? MatchContextualConversion(
        IOperation? candidate,
        ExpressionSyntax expression)
    {
        if (expression is StackAllocArrayCreationExpressionSyntax)
            return null;
        while (candidate is IConversionOperation conversion)
        {
            if (!conversion.Conversion.IsIdentity &&
                conversion.Operand is not (IObjectCreationOperation or IDefaultValueOperation) &&
                conversion.Syntax.RawKind == expression.RawKind &&
                conversion.Syntax.SyntaxTree == expression.SyntaxTree &&
                conversion.Syntax.Span == expression.Span)
            {
                return conversion;
            }
            if (!conversion.Conversion.IsIdentity)
                break;
            candidate = conversion.Operand;
        }
        return null;
    }

    private CudaStatementIr LowerFixedArray(
        LocalDeclarationStatementSyntax syntax,
        CudaFixedLocalArrayPlan fixedArray,
        IVariableDeclarationGroupOperation? declarationGroup = null)
    {
        if (fixedArray.Length == 0)
        {
            var elementName = FormatType(
                fixedArray.ElementType,
                false,
                syntax.Declaration.Type);
            var viewName = fixedArray.IsReadOnly
                ? "csharp2cuda_readonly_array_view"
                : "csharp2cuda_array_view";
            var mutability = fixedArray.IsReadOnly
                ? CudaViewMutability.ReadOnly
                : CudaViewMutability.Writable;
            viewMutabilities[fixedArray.Symbol] = mutability;
            var location = syntax.GetLocation();
            return new CudaVariableDeclarationStatementIr(
                $"{viewName}<{elementName}>",
                GetIdentifierCached(fixedArray.Symbol),
                new CudaValueIr(
                    $"{viewName}<{elementName}>(nullptr, 0, false)",
                    fixedArray.Symbol.Type,
                    CudaEffectIr.None,
                    false,
                    location)
                {
                    ViewMutability = mutability
                },
                false,
                location);
        }
        PrefixBuffer statements = default;
        var initializers = ImmutableArray.CreateBuilder<CudaValueIr>(fixedArray.Initializers.Length);
        var declarationOperation = FindVariableDeclaratorOperation(declarationGroup, syntax.Declaration.Variables[0]) ??
            GetOperation(syntax.Declaration.Variables[0]);
        foreach (var expression in fixedArray.Initializers)
        {
            var contextualConversion = FindContextualConversionOperation(
                declarationOperation,
                expression);
            var lowered = contextualConversion is null
                ? LowerExpression(expression)
                : LowerOperation(contextualConversion);
            // Statements of this element run before the braces that hold the elements in front of it, so those
            // that are not constants are saved first: C# has evaluated them by then.
            if (!lowered.Prefix.IsEmpty)
            {
                for (var index = 0; index < initializers.Count; index++)
                {
                    if (!GetConstantValue(fixedArray.Initializers[index]).HasValue)
                        initializers[index] = PinValue(initializers[index], ref statements);
                }
            }
            statements.AddRange(lowered.Prefix);
            initializers.Add(lowered.Value);
        }
        var bindingKind = fixedArray.IsPointer
            ? CudaFixedArrayBindingKind.Pointer
            : fixedArray.IsReadOnly
                ? CudaFixedArrayBindingKind.ReadOnlyView
                : CudaFixedArrayBindingKind.WritableView;
        viewMutabilities[fixedArray.Symbol] = fixedArray.IsReadOnly
            ? CudaViewMutability.ReadOnly
            : CudaViewMutability.Writable;
        var elementTypeName = FormatType(fixedArray.ElementType, false, syntax.Declaration.Type);
        var creation = CudaEmissionPlan.WithoutParentheses(syntax.Declaration.Variables[0].Initializer!.Value);
        if (plan.TryGetLoopRows(creation, out var holders))
        {
            LowerArrayRow(fixedArray, elementTypeName, holders, initializers, syntax.GetLocation(), ref statements);
            return WrapStatementsOrSingle(statements.ToImmutable(), syntax);
        }
        statements.Add(new CudaFixedArrayDeclarationStatementIr(
            elementTypeName,
            NewTemporaryName() + "_storage",
            fixedArray.Length,
            fixedArray.IsReadOnly,
            initializers.MoveToImmutable(),
            syntax.GetLocation())
        {
            BindingKind = bindingKind,
            BindingName = GetIdentifierCached(fixedArray.Symbol),
            ZeroInitialize = fixedArray.ZeroInitialize
        });
        return WrapStatementsOrSingle(statements.ToImmutable(), syntax);
    }

    // Takes a row that no variable points into, fills it as C# fills a new array, and binds the variable to it.
    // Each row has one unused element after the array, so that the end of one row is not the start of the next.
    private void LowerArrayRow(
        CudaFixedLocalArrayPlan array,
        string elementTypeName,
        ImmutableArray<CudaArrayHolder> holders,
        ImmutableArray<CudaValueIr>.Builder initializers,
        Location location,
        ref PrefixBuffer statements)
    {
        var intType = IntType;
        var boolType = BoolType;
        var name = NewTemporaryName();
        var table = name + "_rows";
        var row = name + "_row";
        var storage = name + "_storage";
        (rows ??= []).Add(new CudaVariableDeclarationStatementIr(
            elementTypeName,
            holders.IsEmpty
                ? string.Create(CultureInfo.InvariantCulture, $"{storage}[{array.Length}]")
                : string.Create(CultureInfo.InvariantCulture, $"{table}[{holders.Length + 1}][{(long)array.Length + 1}]"),
            null,
            false,
            location));

        CudaValueIr Value(string code, ITypeSymbol type, CudaEffectIr effects) =>
            new(code, type, effects, false, location);
        CudaVariableDeclarationStatementIr Declare(string typeName, string variable, string? value) =>
            new(typeName, variable, value is null ? null : Value(value, intType, CudaEffectIr.Read), false, location);

        if (!holders.IsEmpty)
        {
            plan.RequireArrayRows();
            statements.Add(Declare("int", row, "0"));
            string taken;
            if (holders.Length == 1)
            {
                taken = $"csharp2cuda_points_into({HeldAddress(holders[0])}, {table}[{row}])";
            }
            else
            {
                var checks = new string[holders.Length];
                for (var index = 0; index < holders.Length; index++)
                    checks[index] = $"csharp2cuda_points_into({HeldAddress(holders[index])}, {table}[{row}])";
                taken = string.Join(" || ", checks);
            }
            statements.Add(new CudaWhileStatementIr(
                ValueExpression(Value(taken, boolType, CudaEffectIr.Read)),
                new CudaExpressionStatementIr(ValueExpression(Value($"++{row}", intType, CudaEffectIr.Write)), location),
                location));
            statements.Add(Declare(elementTypeName + "*", storage, $"{table}[{row}]"));
        }

        var length = array.Length.ToString(CultureInfo.InvariantCulture);
        for (var index = 0; index < initializers.Count; index++)
        {
            statements.Add(new CudaExpressionStatementIr(
                ValueExpression(Value(
                    string.Create(CultureInfo.InvariantCulture, $"{storage}[{index}] = {initializers[index].Code}"),
                    array.ElementType,
                    CudaEffectIr.Write)),
                location));
        }
        if (initializers.Count == 0 && array.ZeroInitialize)
        {
            var element = name + "_element";
            statements.Add(new CudaForStatementIr(
                [Declare("int", element, "0")],
                ValueExpression(Value($"({element} < {length})", boolType, CudaEffectIr.Read)),
                [ValueExpression(Value($"++{element}", intType, CudaEffectIr.Write))],
                new CudaExpressionStatementIr(
                    ValueExpression(Value($"{storage}[{element}] = {{}}", array.ElementType, CudaEffectIr.Write)),
                    location),
                NewForContinueLabel(),
                location));
        }

        var bound = GetIdentifierCached(array.Symbol);
        var view = array.IsReadOnly ? "csharp2cuda_readonly_array_view" : "csharp2cuda_array_view";
        statements.Add(array.IsPointer
            ? Declare(elementTypeName + "*", bound, storage)
            : Declare($"{view}<{elementTypeName}>", $"{bound}({storage}, {length}, false)", null));
    }

    private string HeldAddress(CudaArrayHolder holder)
    {
        if (holder.Variable is not { } symbol)
            return collectionNames![holder.Collection!] + ".data";
        var (type, refKind) = symbol is ILocalSymbol local
            ? (local.Type, local.RefKind)
            : (((IParameterSymbol)symbol).Type, RefKind.None);
        var name = GetIdentifierCached(symbol);
        return refKind != RefKind.None || type is IPointerTypeSymbol ? name : name + ".data";
    }

    private CudaForStatementIr LowerFor(
        ForStatementSyntax syntax,
        IForLoopOperation? loopOperation = null)
    {
        PrefixBuffer initializers = default;
        if (syntax.Declaration is not null)
        {
            initializers.Add(LowerVariableDeclaration(
                syntax.Declaration,
                default,
                syntax.Declaration,
                FindForDeclarationGroup(loopOperation, syntax.Declaration)));
        }
        foreach (var initializer in syntax.Initializers)
        {
            var initializerOp = loopOperation is not null
                ? FindExpressionInOperations(loopOperation.Before, initializer)
                : null;
            initializers.Add(new CudaExpressionStatementIr(
                LowerExpressionWithOperation(initializer, initializerOp),
                initializer.GetLocation()));
        }

        ImmutableArray<CudaExpressionIr> incrementors;
        if (syntax.Incrementors.Count == 0)
        {
            incrementors = [];
        }
        else if (syntax.Incrementors.Count == 1)
        {
            var singleIncrementor = syntax.Incrementors[0];
            var singleIncrementorOp = loopOperation is not null
                ? FindExpressionInOperations(loopOperation.AtLoopBottom, singleIncrementor)
                : null;
            incrementors = [LowerExpressionWithOperation(singleIncrementor, singleIncrementorOp)];
        }
        else
        {
            var incrementorBuilder = ImmutableArray.CreateBuilder<CudaExpressionIr>(syntax.Incrementors.Count);
            foreach (var incrementor in syntax.Incrementors)
            {
                var incrementorOp = loopOperation is not null
                    ? FindExpressionInOperations(loopOperation.AtLoopBottom, incrementor)
                    : null;
                incrementorBuilder.Add(LowerExpressionWithOperation(incrementor, incrementorOp));
            }
            incrementors = incrementorBuilder.MoveToImmutable();
        }
        return new CudaForStatementIr(
            initializers.ToImmutable(),
            syntax.Condition is null
                ? null
                : loopOperation is not null
                    ? LowerConditionWithOperation(syntax.Condition, loopOperation.Condition)
                    : LowerCondition(syntax, syntax.Condition),
            incrementors,
            ScopeForContinue(LowerStatement(syntax.Statement, loopOperation?.Body), syntax, syntax.Statement),
            NewForContinueLabel(),
            syntax.GetLocation());
    }

    private static IVariableDeclarationGroupOperation? FindForDeclarationGroup(
        IForLoopOperation? loopOperation,
        VariableDeclarationSyntax declaration)
    {
        if (loopOperation is null)
            return null;
        foreach (var before in loopOperation.Before)
        {
            if (before is IVariableDeclarationGroupOperation group &&
                ReferenceEquals(group.Syntax, declaration))
            {
                return group;
            }
        }
        return null;
    }

    private static IOperation? FindExpressionInOperations(
        ImmutableArray<IOperation> operations,
        ExpressionSyntax expression)
    {
        foreach (var item in operations)
        {
            if (item is IExpressionStatementOperation statement &&
                ReferenceEquals(statement.Operation.Syntax, expression))
            {
                return statement.Operation;
            }
            if (ReferenceEquals(item.Syntax, expression))
                return item;
        }
        return null;
    }

    // continue is a goto to a label after the body, which C++ does not allow past a declaration of the same block.
    private static CudaStatementIr ScopeForContinue(CudaStatementIr body, StatementSyntax loop, StatementSyntax statement)
    {
        if (body is CudaBlockStatementIr)
            return body;
        foreach (var node in loop.DescendantNodes(node => node == loop || node is not
                (ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax or
                    LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax)))
        {
            if (node is ContinueStatementSyntax)
                return new CudaBlockStatementIr([body], statement.GetLocation());
        }
        return body;
    }

    // A jump over these statements would cross a declaration.
    private static bool DeclaresInItsScope(CudaStatementIr statement) => statement switch
    {
        CudaStatementGroupIr group => HasScopeDeclaration(group.Statements),
        CudaVariableDeclarationStatementIr or CudaFixedArrayDeclarationStatementIr => true,
        CudaExpressionStatementIr expression => !expression.Expression.Prefix.IsEmpty,
        CudaIfStatementIr conditional => !conditional.Condition.Prefix.IsEmpty,
        CudaReturnStatementIr returned => returned.Expression is { Prefix.IsEmpty: false },
        CudaSwitchStatementIr selection => !selection.Value.Prefix.IsEmpty,
        _ => false
    };

    private CudaStatementGroupIr LowerLabeledStatement(
        LabeledStatementSyntax syntax,
        ILabeledOperation? labeledOperation = null)
    {
        var label = labeledOperation is not null
            ? labeledOperation.Label
            : GetOperation(syntax) is ILabeledOperation labeled
                ? labeled.Label
                : semanticModel.GetDeclaredSymbol(syntax) as ILabelSymbol;
        if (label is null)
            return new CudaStatementGroupIr([UnsupportedStatement(syntax)], syntax.GetLocation());
        var target = new CudaLabelStatementIr(
            GetIdentifierCached(label),
            syntax.Identifier.GetLocation());
        return new CudaStatementGroupIr(
            [target, LowerStatement(syntax.Statement, labeledOperation?.Operation)],
            syntax.GetLocation());
    }

    private static bool JumpsBackwardAcrossLocalStorage(ILabelSymbol label, GotoStatementSyntax syntax)
    {
        var labelSpan = label.Locations.FirstOrDefault(loc => loc.SourceTree == syntax.SyntaxTree)?.SourceSpan;
        if (labelSpan is not { } target || target.Start >= syntax.SpanStart)
            return false;
        var root = syntax.Ancestors().FirstOrDefault(static n => n is BaseMethodDeclarationSyntax or LocalFunctionStatementSyntax);
        if (root is null)
            return false;
        return root.DescendantNodes(static n => n is not (LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax))
            .Any(node => node.SpanStart >= target.Start &&
                node.SpanStart <= syntax.SpanStart &&
                node is CollectionExpressionSyntax or
                    ArrayCreationExpressionSyntax or
                    ImplicitArrayCreationExpressionSyntax or
                    StackAllocArrayCreationExpressionSyntax);
    }

    private CudaStatementIr LowerGotoStatement(
        GotoStatementSyntax syntax,
        IBranchOperation? branchOperation = null)
    {
        if (syntax.IsKind(SyntaxKind.GotoStatement))
        {
            if (syntax.Expression is null ||
                (branchOperation is { Target: { } directTarget }
                    ? directTarget
                    : GetOperation(syntax) is IBranchOperation { Target: { } branchTarget }
                        ? branchTarget
                        : semanticModel.GetSymbolInfo(syntax.Expression).Symbol as ILabelSymbol) is not { } label ||
                JumpsBackwardAcrossLocalStorage(label, syntax))
            {
                return UnsupportedStatement(syntax);
            }
            return new CudaGotoStatementIr(GetIdentifierCached(label), syntax.GetLocation());
        }
        if ((syntax.IsKind(SyntaxKind.GotoCaseStatement) || syntax.IsKind(SyntaxKind.GotoDefaultStatement)) &&
            switchGotoLabels is not null &&
            switchGotoLabels.TryGetValue(syntax, out var targetLabel))
        {
            return new CudaGotoStatementIr(targetLabel, syntax.GetLocation());
        }
        return UnsupportedStatement(syntax);
    }

    private Dictionary<SyntaxNode, string>? RegisterSwitchGotoTargets(SwitchStatementSyntax syntax)
    {
        Dictionary<SyntaxNode, string>? sectionLabels = null;
        foreach (var node in syntax.DescendantNodes(node => node == syntax || node is not
                (SwitchStatementSyntax or LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax)))
        {
            if (node is not GotoStatementSyntax branch ||
                !(branch.IsKind(SyntaxKind.GotoCaseStatement) || branch.IsKind(SyntaxKind.GotoDefaultStatement)))
            {
                continue;
            }
            var targetSection = FindSwitchGotoTargetSection(syntax, branch);
            if (targetSection is null)
                continue;
            sectionLabels ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance);
            if (!sectionLabels.TryGetValue(targetSection, out var sectionLabel))
            {
                sectionLabel = NewSwitchCaseLabel();
                sectionLabels[targetSection] = sectionLabel;
            }
            (switchGotoLabels ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance))[branch] = sectionLabel;
        }
        return sectionLabels;
    }

    private SwitchSectionSyntax? FindSwitchGotoTargetSection(
        SwitchStatementSyntax syntax,
        GotoStatementSyntax branch)
    {
        if (branch.IsKind(SyntaxKind.GotoDefaultStatement))
        {
            foreach (var section in syntax.Sections)
            {
                foreach (var label in section.Labels)
                {
                    if (label is DefaultSwitchLabelSyntax)
                        return section;
                }
            }
            return null;
        }
        if (branch.Expression is null)
            return null;
        var targetConstant = GetConstantValue(branch.Expression);
        if (!targetConstant.HasValue)
            return null;
        foreach (var section in syntax.Sections)
        {
            foreach (var label in section.Labels)
            {
                if (label is CaseSwitchLabelSyntax caseLabel)
                {
                    var labelConstant = GetConstantValue(caseLabel.Value);
                    if (labelConstant.HasValue && Equals(labelConstant.Value, targetConstant.Value))
                        return section;
                }
            }
        }
        return null;
    }

    // C# gives all sections of a switch one scope, C++ does not allow a case label after a declaration in it.
    private ImmutableArray<CudaStatementIr> LowerSwitchSection(
        SwitchStatementSyntax selection,
        SwitchSectionSyntax section,
        Dictionary<SyntaxNode, string>? sectionLabels,
        ISwitchOperation? switchOperation,
        ISwitchCaseOperation? switchCase,
        ref bool computedEscapingSections,
        ref HashSet<SyntaxNode>? escapingSections)
    {
        var rawStatements = switchCase is not null
            ? LowerBlockStatements(section.Statements, switchCase.Body)
            : LowerStatements(section.Statements);
        var statements = ScopeAroundLabels(rawStatements);
        if (section != selection.Sections[^1] && HasScopeDeclaration(statements))
        {
            if (!computedEscapingSections)
            {
                computedEscapingSections = true;
                escapingSections = ComputeSwitchSectionsWithEscapingLocals(selection, switchOperation);
            }
            if (escapingSections is null || !escapingSections.Contains(section))
                statements = [new CudaBlockStatementIr(statements, section.GetLocation())];
        }
        return sectionLabels is not null && sectionLabels.TryGetValue(section, out var sectionLabel)
            ? PrependPrefix(new CudaLabelStatementIr(sectionLabel, section.GetLocation()), statements)
            : statements;
    }

    private static bool HasScopeDeclaration(ImmutableArray<CudaStatementIr> statements)
    {
        foreach (var statement in statements)
        {
            if (DeclaresInItsScope(statement))
                return true;
        }
        return false;
    }

    private HashSet<SyntaxNode>? ComputeSwitchSectionsWithEscapingLocals(
        SwitchStatementSyntax selection,
        ISwitchOperation? switchOperation = null)
    {
        if (selection.Sections.Count <= 1)
            return null;
        if ((switchOperation ?? GetOperation(selection) as ISwitchOperation) is { } resolvedSwitch &&
            AreSwitchCasesAligned(selection, resolvedSwitch) &&
            TryComputeEscapingSwitchSectionsFromOperation(selection, resolvedSwitch, out var escaping))
        {
            return escaping;
        }
        return ComputeEscapingSwitchSectionsFromSyntax(selection);
    }

    private static bool AreSwitchCasesAligned(
        SwitchStatementSyntax selection,
        ISwitchOperation switchOperation)
    {
        if (switchOperation.Cases.Length != selection.Sections.Count)
            return false;
        for (var index = 0; index < selection.Sections.Count; index++)
        {
            if (!ReferenceEquals(switchOperation.Cases[index].Syntax, selection.Sections[index]))
                return false;
        }
        return true;
    }

    private bool TryComputeEscapingSwitchSectionsFromOperation(
        SwitchStatementSyntax selection,
        ISwitchOperation switchOperation,
        out HashSet<SyntaxNode>? escapingSections)
    {
        escapingSections = null;
        Dictionary<ILocalSymbol, int>? declaredSection = null;
        List<(ILocalSymbol Local, int SectionIndex)>? pendingReferences = null;
        var stack = new Stack<IOperation>();
        for (var sectionIndex = 0; sectionIndex < switchOperation.Cases.Length; sectionIndex++)
        {
            stack.Push(switchOperation.Cases[sectionIndex]);
            while (stack.Count > 0)
            {
                var current = stack.Pop();
                if (!InspectSwitchSectionOperation(
                        selection,
                        current,
                        sectionIndex,
                        ref declaredSection,
                        ref pendingReferences,
                        ref escapingSections))
                {
                    escapingSections = null;
                    return false;
                }
                foreach (var child in current.ChildOperations)
                    stack.Push(child);
            }
        }
        if (declaredSection is not null && pendingReferences is not null)
        {
            foreach (var (local, referenceSection) in pendingReferences)
            {
                if (declaredSection.TryGetValue(local, out var declarationSection) &&
                    declarationSection != referenceSection)
                {
                    escapingSections ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
                    escapingSections.Add(selection.Sections[declarationSection]);
                }
            }
        }
        return true;
    }

    private bool InspectSwitchSectionOperation(
        SwitchStatementSyntax selection,
        IOperation operation,
        int sectionIndex,
        ref Dictionary<ILocalSymbol, int>? declaredSection,
        ref List<(ILocalSymbol Local, int SectionIndex)>? pendingReferences,
        ref HashSet<SyntaxNode>? escapingSections)
    {
        if (operation is IVariableDeclaratorOperation { Syntax: VariableDeclaratorSyntax, Symbol: { } declaredLocal })
        {
            declaredSection ??= new Dictionary<ILocalSymbol, int>(SymbolEqualityComparer.Default);
            declaredSection[declaredLocal] = sectionIndex;
            return true;
        }
        if (operation is ILocalReferenceOperation
            {
                IsDeclaration: false,
                Syntax: IdentifierNameSyntax,
                Local: { } referencedLocal
            })
        {
            RecordSwitchSectionLocalReference(
                selection,
                referencedLocal,
                sectionIndex,
                declaredSection,
                ref pendingReferences,
                ref escapingSections);
            return true;
        }
        if (operation is IBranchOperation { Syntax: GotoStatementSyntax { Expression: { } branchExpression } })
        {
            foreach (var node in branchExpression.DescendantNodesAndSelf())
            {
                if (node is IdentifierNameSyntax name &&
                    GetLocalSymbol(name) is { } branchLocal)
                {
                    RecordSwitchSectionLocalReference(
                        selection,
                        branchLocal,
                        sectionIndex,
                        declaredSection,
                        ref pendingReferences,
                        ref escapingSections);
                }
            }
            return true;
        }
        if (operation.Kind == OperationKind.Invalid)
            return false;
        if (operation.Kind == OperationKind.None)
        {
            if (operation.Syntax is FixedStatementSyntax ||
                (operation.Syntax is ElementAccessExpressionSyntax && operation.ChildOperations.Count != 2))
            {
                return false;
            }
            if (operation.ChildOperations.Count == 0 &&
                operation.Syntax is IdentifierNameSyntax identifier &&
                semanticModel.GetSymbolInfo(identifier).Symbol is ILocalSymbol noneLocal)
            {
                RecordSwitchSectionLocalReference(
                    selection,
                    noneLocal,
                    sectionIndex,
                    declaredSection,
                    ref pendingReferences,
                    ref escapingSections);
            }
        }
        return true;
    }

    private static void RecordSwitchSectionLocalReference(
        SwitchStatementSyntax selection,
        ILocalSymbol local,
        int sectionIndex,
        Dictionary<ILocalSymbol, int>? declaredSection,
        ref List<(ILocalSymbol Local, int SectionIndex)>? pendingReferences,
        ref HashSet<SyntaxNode>? escapingSections)
    {
        if (declaredSection is not null && declaredSection.TryGetValue(local, out var declarationSection))
        {
            if (declarationSection != sectionIndex)
            {
                escapingSections ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
                escapingSections.Add(selection.Sections[declarationSection]);
            }
            return;
        }
        if (sectionIndex < selection.Sections.Count - 1)
        {
            pendingReferences ??= [];
            pendingReferences.Add((local, sectionIndex));
        }
    }

    private HashSet<SyntaxNode>? ComputeEscapingSwitchSectionsFromSyntax(SwitchStatementSyntax selection)
    {
        Dictionary<string, List<(ILocalSymbol Local, int SectionIndex)>>? localsByName = null;
        for (var sectionIndex = 0; sectionIndex < selection.Sections.Count; sectionIndex++)
        {
            foreach (var node in selection.Sections[sectionIndex].DescendantNodes())
            {
                if (node is VariableDeclaratorSyntax declarator &&
                    GetDeclaredLocalSymbol(declarator) is { } local)
                {
                    localsByName ??= new Dictionary<string, List<(ILocalSymbol Local, int SectionIndex)>>(
                        StringComparer.Ordinal);
                    if (!localsByName.TryGetValue(local.Name, out var list))
                    {
                        list = [];
                        localsByName[local.Name] = list;
                    }
                    list.Add((local, sectionIndex));
                }
            }
        }
        if (localsByName is null)
            return null;

        HashSet<SyntaxNode>? escapingSections = null;
        for (var sectionIndex = 0; sectionIndex < selection.Sections.Count; sectionIndex++)
        {
            foreach (var node in selection.Sections[sectionIndex].DescendantNodes())
            {
                if (node is IdentifierNameSyntax name &&
                    localsByName.TryGetValue(name.Identifier.ValueText, out var candidates) &&
                    HasUnmarkedOtherSectionCandidate(selection, candidates, sectionIndex, escapingSections) &&
                    semanticModel.GetSymbolInfo(name).Symbol is ILocalSymbol symbol)
                {
                    foreach (var (candidateLocal, candidateSection) in candidates)
                    {
                        if (candidateSection != sectionIndex &&
                            SymbolEqualityComparer.Default.Equals(candidateLocal, symbol))
                        {
                            escapingSections ??= new HashSet<SyntaxNode>(SyntaxNodeReferenceComparer.Instance);
                            escapingSections.Add(selection.Sections[candidateSection]);
                        }
                    }
                }
            }
        }
        return escapingSections;
    }

    private static bool HasUnmarkedOtherSectionCandidate(
        SwitchStatementSyntax selection,
        List<(ILocalSymbol Local, int SectionIndex)> candidates,
        int currentSectionIndex,
        HashSet<SyntaxNode>? escapingSections)
    {
        foreach (var (_, candidateSection) in candidates)
        {
            if (candidateSection != currentSectionIndex &&
                (escapingSections is null || !escapingSections.Contains(selection.Sections[candidateSection])))
            {
                return true;
            }
        }
        return false;
    }

    private CudaForStatementIr LowerForEach(
        ForEachStatementSyntax syntax,
        IForEachLoopOperation? loopOperation = null)
    {
        var rawCollection = loopOperation is not null ? UnwrapImplicitConversions(loopOperation.Collection) : null;
        var matchedCollection = rawCollection is { IsImplicit: false } && ReferenceEquals(rawCollection.Syntax, syntax.Expression)
            ? rawCollection
            : null;
        var collectionType = matchedCollection?.Type ?? GetExpressionType(syntax.Expression);
        var iteration = (loopOperation ?? GetOperation(syntax) as IForEachLoopOperation) is
        {
            LoopControlVariable: IVariableDeclaratorOperation loopVariable
        }
            ? loopVariable.Symbol
            : semanticModel.GetDeclaredSymbol(syntax) as ILocalSymbol;
        if (iteration is null)
            return InvalidForEach(syntax);
        if (!plan.IsArrayViewType(collectionType))
        {
            return plan.TryGetInlineArray(ResolveType(collectionType), out var element, out var length)
                ? LowerInlineArrayForEach(syntax, iteration, collectionType!, element, length, matchedCollection, loopOperation?.Body)
                : InvalidForEach(syntax);
        }

        var location = syntax.GetLocation();
        var expressionLocation = syntax.Expression.GetLocation();
        var collection = matchedCollection is not null
            ? LowerExpressionWithOperation(syntax.Expression, matchedCollection)
            : LowerExpression(syntax.Expression);
        var collectionName = NewTemporaryName();
        (collectionNames ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance))[syntax] = collectionName;
        var collectionDeclaration = new CudaVariableDeclarationStatementIr(
            FormatType(
                collection.Value.Type!,
                collection.Value.ViewMutability == CudaViewMutability.ReadOnly,
                syntax.Expression),
            collectionName,
            collection.Value,
            false,
            expressionLocation);
        var indexName = NewTemporaryName();
        var intType = IntType;
        var boolType = BoolType;
        var indexDeclaration = new CudaVariableDeclarationStatementIr(
            "int",
            indexName,
            new CudaValueIr("0", intType, CudaEffectIr.None, true, location),
            false,
            location);
        var initializers = AppendPrefix(collection.Prefix, collectionDeclaration, indexDeclaration);

        var isReference = iteration.RefKind != RefKind.None || syntax.Type is RefTypeSyntax;
        var isReadOnlyReference = iteration.RefKind == RefKind.RefReadOnly ||
            syntax.Type is RefTypeSyntax { ReadOnlyKeyword.RawKind: not 0 };
        if (isReference && !isReadOnlyReference &&
            collection.Value.ViewMutability == CudaViewMutability.ReadOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                syntax.Type.GetLocation(),
                iteration.Name));
        }
        var iterationTypeName = FormatType(
            iteration.Type,
            false,
            syntax.Type);
        if (isReference && isReadOnlyReference)
            iterationTypeName = "const " + iterationTypeName;
        if (isReference)
            iterationTypeName += "*";
        var iterationValueType = isReference
            ? GetPointerType(iteration.Type)
            : iteration.Type;
        var iterationCode = isReference
            ? $"&(({collectionName})[{indexName}])"
            : $"({collectionName})[{indexName}]";
        var iterationDeclaration = new CudaVariableDeclarationStatementIr(
            iterationTypeName,
            GetIdentifierCached(iteration),
            new CudaValueIr(
                iterationCode,
                iterationValueType,
                CudaEffectIr.Read,
                false,
                location),
            false,
            location);
        var loweredBody = LowerStatement(syntax.Statement, loopOperation?.Body);
        var body = new CudaStatementGroupIr(
            [iterationDeclaration, loweredBody],
            syntax.Statement.GetLocation());
        var condition = ValueExpression(new CudaValueIr(
            $"({indexName} < {collectionName}.get_length())",
            boolType,
            CudaEffectIr.None,
            false,
            expressionLocation));
        var increment = ValueExpression(new CudaValueIr(
            $"++{indexName}",
            intType,
            CudaEffectIr.Write,
            false,
            location));
        return new CudaForStatementIr(
            initializers,
            condition,
            [increment],
            ScopeForContinue(body, syntax, syntax.Statement),
            NewForContinueLabel(),
            location);
    }

    private CudaForStatementIr InvalidForEach(ForEachStatementSyntax syntax)
    {
        var location = syntax.GetLocation();
        ReportUnsupported(syntax);
        return new CudaForStatementIr(
            [],
            null,
            [],
            new CudaEmptyStatementIr(location),
            NewForContinueLabel(),
            location);
    }

    private CudaForStatementIr LowerInlineArrayForEach(
        ForEachStatementSyntax syntax,
        ILocalSymbol iteration,
        ITypeSymbol collectionType,
        CudaFieldPlan element,
        int length,
        IOperation? matchedCollection = null,
        IOperation? bodyOperation = null)
    {
        var location = syntax.GetLocation();
        PrefixBuffer initializers = default;
        var isReference = iteration.RefKind != RefKind.None || syntax.Type is RefTypeSyntax;
        var isReadOnlyReference = iteration.RefKind == RefKind.RefReadOnly ||
            syntax.Type is RefTypeSyntax { ReadOnlyKeyword.RawKind: not 0 };
        var collectionName = NewTemporaryName();
        var accessPrefix = BindInlineArrayCollection(
            syntax,
            iteration,
            collectionType,
            collectionName,
            isReference,
            isReadOnlyReference,
            ref initializers,
            matchedCollection);
        var indexName = NewTemporaryName();
        var intType = IntType;
        var boolType = BoolType;
        initializers.Add(new CudaVariableDeclarationStatementIr(
            "int",
            indexName,
            new CudaValueIr("0", intType, CudaEffectIr.None, true, location),
            false,
            location));
        var iterationTypeName = FormatType(iteration.Type, false, syntax.Type);
        if (isReference && isReadOnlyReference)
            iterationTypeName = "const " + iterationTypeName;
        if (isReference)
            iterationTypeName += "*";
        var iterationValueType = isReference
            ? GetPointerType(iteration.Type)
            : iteration.Type;
        var elementAccess = $"({accessPrefix}).{GetIdentifierCached(element.Symbol)}[{indexName}]";
        var iterationCode = isReference ? $"&({elementAccess})" : elementAccess;
        var iterationDeclaration = new CudaVariableDeclarationStatementIr(
            iterationTypeName,
            GetIdentifierCached(iteration),
            new CudaValueIr(iterationCode, iterationValueType, CudaEffectIr.Read, false, location),
            false,
            location);
        var body = new CudaStatementGroupIr(
            [iterationDeclaration, LowerStatement(syntax.Statement, bodyOperation)],
            syntax.Statement.GetLocation());
        var condition = ValueExpression(new CudaValueIr(
            $"({indexName} < {length.ToString(CultureInfo.InvariantCulture)})",
            boolType,
            CudaEffectIr.None,
            false,
            syntax.Expression));
        var increment = ValueExpression(new CudaValueIr(
            $"++{indexName}",
            intType,
            CudaEffectIr.Write,
            false,
            location));
        return new CudaForStatementIr(
            initializers.ToImmutable(),
            condition,
            [increment],
            ScopeForContinue(body, syntax, syntax.Statement),
            NewForContinueLabel(),
            location);
    }

    private string BindInlineArrayCollection(
        ForEachStatementSyntax syntax,
        ILocalSymbol iteration,
        ITypeSymbol collectionType,
        string collectionName,
        bool isReference,
        bool isReadOnlyReference,
        ref PrefixBuffer initializers,
        IOperation? matchedCollection = null)
    {
        var collectionOperation = matchedCollection ?? GetOperation(syntax.Expression);
        if (collectionOperation is not null && IsVariable(collectionOperation))
        {
            var isReadOnlySource = IsReadOnlyPlace(collectionOperation) ||
                CudaStorageAnalysis.IsConstInCuda(collectionOperation, function);
            if (isReference && !isReadOnlyReference && isReadOnlySource)
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ViewEscape,
                    syntax.Type.GetLocation(),
                    iteration.Name));
            }
            if (!isReference &&
                IsMisaligned(collectionOperation) &&
                TryBindPackedPointerInlineArray(collectionOperation, ref initializers, true, out var pinnedAccess))
            {
                return pinnedAccess;
            }
            var place = LowerPlace(collectionOperation);
            initializers.AddRange(place.Prefix);
            if (!isReference && place.Packed is { } packed)
                return PinnedPath(place, WithReadOnlyContainer(packed, true), ref initializers);
            var expressionLocation = syntax.Expression.GetLocation();
            var pointerIsConst = !isReference || isReadOnlyReference || isReadOnlySource;
            var pointerType = (pointerIsConst ? "const " : string.Empty) +
                FormatType(collectionType, false, expressionLocation) + "*";
            (collectionNames ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance))[syntax] = collectionName;
            initializers.Add(new CudaVariableDeclarationStatementIr(
                pointerType,
                collectionName,
                new CudaValueIr(
                    EscapingAddress(place),
                    GetPointerType(collectionType),
                    place.Effects,
                    false,
                    expressionLocation),
                false,
                expressionLocation));
            return $"*({collectionName})";
        }
        if (isReference && !isReadOnlyReference)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                syntax.Type.GetLocation(),
                iteration.Name));
        }
        var collection = LowerExpression(syntax.Expression);
        initializers.AddRange(collection.Prefix);
        (collectionNames ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance))[syntax] = collectionName;
        var collectionLocation = syntax.Expression.GetLocation();
        initializers.Add(new CudaVariableDeclarationStatementIr(
            FormatType(collectionType, false, collectionLocation),
            collectionName,
            collection.Value,
            false,
            collectionLocation));
        return collectionName;
    }

    private static CudaPackedMember WithReadOnlyContainer(CudaPackedMember packed, bool readOnly)
    {
        if (!readOnly || packed.Container is not { } container)
            return packed;
        return container.Packed is { } outer
            ? packed with { Container = container with { Packed = WithReadOnlyContainer(outer, true) } }
            : packed with { Container = container with { IsConst = true } };
    }

    private static bool HasPatternSwitchLabel(SwitchStatementSyntax syntax)
    {
        foreach (var section in syntax.Sections)
        {
            foreach (var label in section.Labels)
            {
                if (label is CasePatternSwitchLabelSyntax)
                    return true;
            }
        }
        return false;
    }

    private CudaStatementIr LowerSwitch(
        SwitchStatementSyntax syntax,
        ISwitchOperation? switchOperation = null)
    {
        if (HasPatternSwitchLabel(syntax) &&
            (switchOperation ?? GetOperation(syntax) as ISwitchOperation) is { } operation)
        {
            return LowerPatternSwitch(syntax, operation);
        }

        var alignedCases = switchOperation is not null && AreSwitchCasesAligned(syntax, switchOperation);
        var sectionLabels = RegisterSwitchGotoTargets(syntax);
        var sections = ImmutableArray.CreateBuilder<CudaSwitchSectionIr>(syntax.Sections.Count);
        var computedEscapingSections = false;
        HashSet<SyntaxNode>? escapingSections = null;
        for (var sectionIndex = 0; sectionIndex < syntax.Sections.Count; sectionIndex++)
        {
            var section = syntax.Sections[sectionIndex];
            var switchCase = alignedCases ? switchOperation!.Cases[sectionIndex] : null;
            var alignedClauses = switchCase is not null && switchCase.Clauses.Length == section.Labels.Count;
            var labels = ImmutableArray.CreateBuilder<string?>(section.Labels.Count);
            for (var sectionLabelIndex = 0; sectionLabelIndex < section.Labels.Count; sectionLabelIndex++)
            {
                var label = section.Labels[sectionLabelIndex];
                if (label is DefaultSwitchLabelSyntax)
                {
                    labels.Add(null);
                    continue;
                }
                var caseLabel = (CaseSwitchLabelSyntax)label;
                var value = caseLabel.Value;
                var clause = alignedClauses && ReferenceEquals(switchCase!.Clauses[sectionLabelIndex].Syntax, caseLabel)
                    ? switchCase.Clauses[sectionLabelIndex] as ISingleValueCaseClauseOperation
                    : GetOperation(caseLabel) as ISingleValueCaseClauseOperation;
                var constant = clause is not null &&
                    UnwrapImplicitConversions(clause.Value) is { ConstantValue.HasValue: true } unwrappedClauseValue
                    ? unwrappedClauseValue.ConstantValue
                    : GetConstantValue(value);
                if (!constant.HasValue || constant.Value is null)
                {
                    ReportUnsupported(value);
                    labels.Add("0");
                    continue;
                }
                var convertedType = clause?.Value.Type ?? semanticModel.GetTypeInfo(value).ConvertedType;
                labels.Add(FormatConstant(constant.Value, convertedType));
            }
            sections.Add(new CudaSwitchSectionIr(
                labels.MoveToImmutable(),
                LowerSwitchSection(
                    syntax,
                    section,
                    sectionLabels,
                    switchOperation,
                    switchCase,
                    ref computedEscapingSections,
                    ref escapingSections),
                section.GetLocation()));
        }
        return new CudaSwitchStatementIr(
            switchOperation is not null
                ? LowerConditionWithOperation(syntax.Expression, switchOperation.Value)
                : LowerCondition(syntax, syntax.Expression),
            sections.MoveToImmutable(),
            syntax.GetLocation());
    }

    // GetOperation of the expression alone leaves out a user conversion applied to its value.
    private CudaExpressionIr LowerCondition(StatementSyntax statement, ExpressionSyntax expression)
    {
        var statementOperation = GetOperation(statement);
        IOperation? condition = statementOperation is null
            ? null
            : statementOperation.Kind switch
            {
                OperationKind.Conditional => ((IConditionalOperation)statementOperation).Condition,
                OperationKind.Loop when statementOperation is IWhileLoopOperation whileLoop => whileLoop.Condition,
                OperationKind.Loop when statementOperation is IForLoopOperation forLoop => forLoop.Condition,
                OperationKind.Switch => ((ISwitchOperation)statementOperation).Value,
                _ => null
            };
        return LowerConditionWithOperation(expression, condition);
    }

    private CudaExpressionIr LowerConditionWithOperation(ExpressionSyntax expression, IOperation? condition)
    {
        if (condition is { Kind: OperationKind.Conversion } &&
            ((IConversionOperation)condition).OperatorMethod is not null)
        {
            return LowerOperation(condition);
        }
        return LowerExpressionWithOperation(expression, condition);
    }

    private CudaExpressionIr LowerExpressionWithOperation(ExpressionSyntax syntax, IOperation? operation)
    {
        while (true)
        {
            var syntaxKind = syntax.Kind();
            if (syntaxKind == SyntaxKind.ParenthesizedExpression)
            {
                syntax = ((ParenthesizedExpressionSyntax)syntax).Expression;
                if (operation is { Kind: OperationKind.Parenthesized })
                    operation = ((IParenthesizedOperation)operation).Operand;
                continue;
            }
            if (syntaxKind == SyntaxKind.UncheckedExpression)
            {
                syntax = ((CheckedExpressionSyntax)syntax).Expression;
                continue;
            }
            break;
        }
        var finalKind = syntax.Kind();
        if (finalKind == SyntaxKind.StackAllocArrayCreationExpression)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }
        while (operation is { Kind: OperationKind.Parenthesized })
            operation = ((IParenthesizedOperation)operation).Operand;
        if (operation is { IsImplicit: false } && ReferenceEquals(operation.Syntax, syntax))
        {
            if (finalKind is SyntaxKind.UnaryPlusExpression or SyntaxKind.UnaryMinusExpression or
                SyntaxKind.BitwiseNotExpression or SyntaxKind.LogicalNotExpression &&
                operation.ConstantValue.HasValue &&
                operation.Type is { } constantType)
            {
                return ValueExpression(new CudaValueIr(
                    FormatConstant(operation.ConstantValue.Value, constantType),
                    constantType,
                    CudaEffectIr.None,
                    true,
                    syntax));
            }
            if (syntax is not PrefixUnaryExpressionSyntax || !operation.ConstantValue.HasValue)
                return LowerOperation(operation);
        }
        return LowerExpression(syntax);
    }

    private CudaExpressionIr LowerExpression(ExpressionSyntax syntax)
    {
        while (true)
        {
            var kind = syntax.Kind();
            if (kind == SyntaxKind.ParenthesizedExpression)
            {
                syntax = ((ParenthesizedExpressionSyntax)syntax).Expression;
                continue;
            }

            // unchecked(x) has no operation of its own; its conversions and operators carry the context.
            if (kind == SyntaxKind.UncheckedExpression)
            {
                syntax = ((CheckedExpressionSyntax)syntax).Expression;
                continue;
            }

            break;
        }

        var finalKind = syntax.Kind();
        if (finalKind == SyntaxKind.StackAllocArrayCreationExpression)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }

        var operation = GetOperation(syntax);
        if (finalKind is SyntaxKind.UnaryPlusExpression or SyntaxKind.UnaryMinusExpression or
            SyntaxKind.BitwiseNotExpression or SyntaxKind.LogicalNotExpression)
        {
            var unwrapped = UnwrapImplicitConversions(operation);
            var constant = unwrapped is { ConstantValue.HasValue: true }
                ? unwrapped.ConstantValue
                : unwrapped is { Kind: OperationKind.Literal or OperationKind.Unary }
                    ? default
                    : semanticModel.GetConstantValue(syntax);
            if (constant.HasValue)
            {
                var constantType = unwrapped?.Type ?? semanticModel.GetTypeInfo(syntax).Type;
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, constantType),
                    constantType,
                    CudaEffectIr.None,
                    true,
                    syntax));
            }
        }

        if (operation is null)
        {
            var constant = semanticModel.GetConstantValue(syntax);
            if (constant.HasValue)
            {
                var constantType = semanticModel.GetTypeInfo(syntax).Type;
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, constantType),
                    constantType,
                    CudaEffectIr.None,
                    true,
                    syntax));
            }
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }
        return LowerOperation(operation);
    }

    private CudaExpressionIr LowerReferenceExpressionWithOperation(ExpressionSyntax syntax, IOperation? operation)
    {
        while (syntax is RefExpressionSyntax or ParenthesizedExpressionSyntax)
        {
            if (syntax is RefExpressionSyntax reference)
            {
                syntax = reference.Expression;
            }
            else
            {
                syntax = ((ParenthesizedExpressionSyntax)syntax).Expression;
                if (operation is { Kind: OperationKind.Parenthesized })
                    operation = ((IParenthesizedOperation)operation).Operand;
            }
        }
        while (operation is { Kind: OperationKind.Parenthesized })
            operation = ((IParenthesizedOperation)operation).Operand;
        if (operation is { IsImplicit: false } && ReferenceEquals(operation.Syntax, syntax))
            return LowerReferenceOperation(operation);
        return LowerReferenceExpression(syntax);
    }

    private CudaExpressionIr LowerReferenceExpression(ExpressionSyntax syntax)
    {
        while (syntax is RefExpressionSyntax or ParenthesizedExpressionSyntax)
        {
            syntax = syntax is RefExpressionSyntax reference
                ? reference.Expression
                : ((ParenthesizedExpressionSyntax)syntax).Expression;
        }
        var operation = GetOperation(syntax);
        if (operation is null)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }
        return LowerReferenceOperation(operation);
    }

    private CudaExpressionIr LowerReferenceOperation(IOperation operation)
    {
        if (operation.Kind == OperationKind.Invocation)
        {
            var invocation = (IInvocationOperation)operation;
            if (invocation.TargetMethod.ReturnsByRef ||
                invocation.TargetMethod.ReturnsByRefReadonly)
            {
                return LowerInvocation(invocation, preserveReference: true);
            }
        }
        if (!IsVariable(operation))
            return UnsupportedExpression(operation);
        var place = LowerPlace(operation);
        var pointerType = GetPointerType(place.Type);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                EscapingAddress(place),
                pointerType,
                place.Effects,
                false,
                operation.Syntax));
    }

    private CudaExpressionIr LowerOperation(IOperation operation) => operation.Kind switch
    {
        OperationKind.LocalReference => LowerLocalReference((ILocalReferenceOperation)operation),
        OperationKind.ParameterReference => LowerParameterReference((IParameterReferenceOperation)operation),
        OperationKind.Binary => LowerBinary((IBinaryOperation)operation),
        OperationKind.Conversion => LowerConversionOrSpecial((IConversionOperation)operation),
        OperationKind.Literal => LowerLiteralOrSpecial((ILiteralOperation)operation),
        OperationKind.Invocation => LowerInvocation((IInvocationOperation)operation),
        OperationKind.FieldReference => LowerField((IFieldReferenceOperation)operation),
        OperationKind.ArrayElementReference => LowerElement((IArrayElementReferenceOperation)operation),
        OperationKind.Unary => LowerUnary((IUnaryOperation)operation),
        OperationKind.SimpleAssignment => LowerSimpleAssignment((ISimpleAssignmentOperation)operation),
        OperationKind.Parenthesized => LowerOperation(((IParenthesizedOperation)operation).Operand),
        OperationKind.CompoundAssignment => LowerCompoundAssignment((ICompoundAssignmentOperation)operation),
        OperationKind.Increment or OperationKind.Decrement => LowerIncrement((IIncrementOrDecrementOperation)operation),
        OperationKind.PropertyReference => LowerProperty((IPropertyReferenceOperation)operation),
        OperationKind.Conditional => LowerConditional((IConditionalOperation)operation),
        OperationKind.ObjectCreation => LowerObjectCreation((IObjectCreationOperation)operation),
        OperationKind.DefaultValue => LowerDefaultValue((IDefaultValueOperation)operation),
        OperationKind.ImplicitIndexerReference => LowerImplicitIndexer((IImplicitIndexerReferenceOperation)operation),
        OperationKind.InlineArrayAccess => LowerInlineArrayAccess((IInlineArrayAccessOperation)operation),
        OperationKind.AddressOf => LowerAddress((IAddressOfOperation)operation),
        OperationKind.ArrayCreation or OperationKind.AnonymousObjectCreation or OperationKind.DelegateCreation =>
            ManagedAllocationExpression(operation),
        OperationKind.With => LowerWith((IWithOperation)operation),
        OperationKind.Tuple => LowerTuple((ITupleOperation)operation),
        OperationKind.TupleBinary => LowerTupleBinary((ITupleBinaryOperation)operation),
        OperationKind.DeconstructionAssignment => LowerDeconstruction((IDeconstructionAssignmentOperation)operation),
        OperationKind.IsPattern => LowerIsPattern((IIsPatternOperation)operation),
        OperationKind.SwitchExpression => LowerSwitchExpression((ISwitchExpressionOperation)operation),
        OperationKind.Argument => LowerArgumentOrSpecial((IArgumentOperation)operation),
        OperationKind.InstanceReference => LowerInstance((IInstanceReferenceOperation)operation),
        OperationKind.SizeOf => LowerSizeOf((ISizeOfOperation)operation),
        OperationKind.None => LowerNoneOrPointerOperation(operation),
        _ => LowerOtherOrSpecialOperation(operation)
    };

    private CudaExpressionIr LowerConversionOrSpecial(IConversionOperation conversion)
    {
        var syntaxKind = conversion.Syntax.Kind();
        if (syntaxKind == SyntaxKind.Utf8StringLiteralExpression &&
            TryLowerUtf8StringLiteral(conversion, out var utf8Literal))
        {
            return utf8Literal;
        }
        if (syntaxKind == SyntaxKind.PointerIndirectionExpression)
            return LowerIndirection(conversion);
        return LowerConversion(conversion);
    }

    private CudaExpressionIr LowerLiteralOrSpecial(ILiteralOperation literal)
    {
        if (literal.Syntax.IsKind(SyntaxKind.Utf8StringLiteralExpression) &&
            TryLowerUtf8StringLiteral(literal, out var utf8Literal))
        {
            return utf8Literal;
        }
        return LowerLiteral(literal);
    }

    private CudaExpressionIr LowerArgumentOrSpecial(IArgumentOperation argument)
    {
        var syntaxKind = argument.Syntax.Kind();
        if (syntaxKind == SyntaxKind.Utf8StringLiteralExpression &&
            TryLowerUtf8StringLiteral(argument, out var utf8Literal))
        {
            return utf8Literal;
        }
        if (syntaxKind == SyntaxKind.PointerIndirectionExpression)
            return LowerIndirection(argument);
        return LowerOperation(argument.Value);
    }

    private CudaExpressionIr LowerNoneOrPointerOperation(IOperation operation)
    {
        var syntaxKind = operation.Syntax.Kind();
        if (syntaxKind == SyntaxKind.PointerIndirectionExpression)
            return LowerIndirection(operation);
        if (syntaxKind == SyntaxKind.ElementAccessExpression)
            return LowerPointerElement(operation);
        if (syntaxKind == SyntaxKind.Utf8StringLiteralExpression &&
            TryLowerUtf8StringLiteral(operation, out var utf8Literal))
        {
            return utf8Literal;
        }
        return LowerNoneOperation(operation);
    }

    private CudaExpressionIr LowerOtherOrSpecialOperation(IOperation operation)
    {
        var syntaxKind = operation.Syntax.Kind();
        if (syntaxKind == SyntaxKind.Utf8StringLiteralExpression &&
            TryLowerUtf8StringLiteral(operation, out var utf8Literal))
        {
            return utf8Literal;
        }
        if (syntaxKind == SyntaxKind.PointerIndirectionExpression)
            return LowerIndirection(operation);
        return UnsupportedExpression(operation);
    }

    private static CudaExpressionIr LowerLiteral(ILiteralOperation literal)
    {
        var constant = literal.ConstantValue;
        return ValueExpression(new CudaValueIr(
            FormatConstant(constant.HasValue ? constant.Value : null, literal.Type),
            literal.Type,
            CudaEffectIr.None,
            true,
            literal.Syntax));
    }

    private CudaExpressionIr LowerSizeOf(ISizeOfOperation sizeOf) => ValueExpression(new CudaValueIr(
        $"((int)sizeof({FormatType(ResolveType(sizeOf.TypeOperand)!, false, sizeOf.Syntax)}))",
        sizeOf.Type,
        CudaEffectIr.None,
        true,
        sizeOf.Syntax));

    private CudaExpressionIr LowerDefaultValue(IDefaultValueOperation value)
    {
        if (value.Type is null)
            return UnsupportedExpression(value);
        if (value.Type is IArrayTypeSymbol { Rank: 1 } array)
        {
            plan.RequireArrayViews();
            var element = FormatType(array.ElementType, false, value.Syntax);
            return ValueExpression(new CudaValueIr(
                $"csharp2cuda_array_view<{element}>(nullptr, 0, true)",
                value.Type,
                CudaEffectIr.None,
                false,
                value.Syntax)
            {
                ViewMutability = CudaViewMutability.Writable
            });
        }
        if (value.Type is INamedTypeSymbol view && plan.IsSpanType(view, out var readOnly))
        {
            var element = FormatType(view.TypeArguments[0], false, value.Syntax);
            var viewName = readOnly
                ? "csharp2cuda_readonly_array_view"
                : "csharp2cuda_array_view";
            return ValueExpression(new CudaValueIr(
                $"{viewName}<{element}>(nullptr, 0, false)",
                value.Type,
                CudaEffectIr.None,
                false,
                value.Syntax)
            {
                ViewMutability = readOnly
                    ? CudaViewMutability.ReadOnly
                    : CudaViewMutability.Writable
            });
        }
        var code = value.Type switch
        {
            IPointerTypeSymbol => "nullptr",
            { SpecialType: SpecialType.System_Boolean } => "false",
            { SpecialType: SpecialType.System_Single } => "0.0f",
            { SpecialType: SpecialType.System_Double } => "0.0",
            { SpecialType: not SpecialType.None } => "0",
            INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration
                when CudaFunctionsMetadata.TryGetBuiltInTypeName(enumeration, out var enumCudaName) =>
                    FormatFunctionsEnumDefault(enumeration, enumCudaName),
            INamedTypeSymbol { TypeKind: TypeKind.Enum } => "0",
            _ => $"{FormatType(value.Type, false, value.Syntax)}{{}}"
        };
        return ValueExpression(new CudaValueIr(
            code,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Syntax));
    }

    private string FormatFunctionsEnumDefault(INamedTypeSymbol enumeration, string enumCudaName)
    {
        RecordFunctionsTypeHeaders(enumeration);
        return $"{enumCudaName}{{}}";
    }

    private CudaExpressionIr LowerNoneOperation(IOperation operation)
    {
        // A stackalloc that declares a local is planned as that local's array and never gets here. Anywhere else its only
        // child is the element count, which must not stand for the memory.
        if (operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax)
        {
            ReportUnsupported(operation.Syntax);
            return InvalidExpression(operation.Syntax);
        }

        if (operation.ChildOperations.Count == 1)
            return LowerOperation(GetFirstChildOperation(operation));

        if (operation.Syntax is ParenthesizedExpressionSyntax parenthesized)
            return LowerExpression(parenthesized.Expression);

        if (operation.Syntax is PrefixUnaryExpressionSyntax unary &&
            unary.Kind() is SyntaxKind.UnaryPlusExpression or SyntaxKind.UnaryMinusExpression or
                SyntaxKind.BitwiseNotExpression or SyntaxKind.LogicalNotExpression)
        {
            var constant = operation.ConstantValue.HasValue
                ? operation.ConstantValue
                : semanticModel.GetConstantValue(unary);
            if (constant.HasValue)
            {
                var constantType = operation.Type ?? semanticModel.GetTypeInfo(unary).Type;
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, constantType),
                    constantType,
                    CudaEffectIr.None,
                    true,
                    unary));
            }
        }

        if (operation.Syntax is IdentifierNameSyntax identifier)
        {
            var symbol = semanticModel.GetSymbolInfo(identifier).Symbol;
            return symbol switch
            {
                ILocalSymbol local => ReferenceExpression(
                    GetIdentifierCached(local),
                    local.Type,
                    identifier),
                IParameterSymbol parameter => ReferenceExpression(
                    GetIdentifierCached(parameter),
                    parameter.Type,
                    identifier),
                IFieldSymbol field when plan.TryGetIdentifier(field, out var name) => ReferenceExpression(
                    name,
                    field.Type,
                    identifier),
                _ => UnsupportedExpression(operation)
            };
        }

        return UnsupportedExpression(operation);
    }

    private CudaExpressionIr FormatConstantFieldValue(IFieldReferenceOperation field)
    {
        var constantCode = FormatConstant(field.Field.ConstantValue, field.Field.Type);
        var fieldType = ResolveType(field.Field.Type);
        if (fieldType is INamedTypeSymbol { TypeKind: TypeKind.Enum } &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(fieldType, out var enumCudaType))
        {
            RecordFunctionsTypeHeaders(fieldType);
            constantCode = $"(({enumCudaType})({constantCode}))";
        }
        return ValueExpression(new CudaValueIr(
            constantCode,
            field.Field.Type,
            CudaEffectIr.None,
            true,
            field.Syntax));
    }

    private static CudaExpressionIr LowerParameterField(IFieldReferenceOperation field, CudaParameterPlan parameter)
    {
        if (parameter.IsArray)
        {
            return ReferenceExpression(
                parameter.CudaName,
                field.Field.Type,
                field.Syntax,
                CudaViewMutability.ReadOnly);
        }
        return parameter.BakedLiteral is not null
            ? ValueExpression(new CudaValueIr(
                parameter.BakedLiteral,
                field.Field.Type,
                CudaEffectIr.None,
                true,
                field.Syntax))
            : ReferenceExpression(
                parameter.CudaName,
                field.Field.Type,
                field.Syntax);
    }

    private InstanceFieldInfo GetInstanceFieldInfo(IFieldSymbol fieldSymbol)
    {
        var cache = instanceFieldCache ??= new Dictionary<IFieldSymbol, InstanceFieldInfo>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(fieldSymbol, out var info))
            return info;
        var hasName = plan.TryGetIdentifier(fieldSymbol, out var name) ||
            CudaFunctionsMetadata.TryGetVectorFieldName(fieldSymbol, out name);
        var hasFieldPlan = plan.TryGetField(fieldSymbol, out var fieldPlan);
        var isUnsupported = !hasName || (hasFieldPlan && fieldPlan.IsInlineArrayElementField);
        var isExplicitLayout = !isUnsupported && plan.TryGetExplicitFieldLayout(fieldSymbol, out _, out _);
        var isInlineArray = hasFieldPlan && fieldPlan.InlineArrayLength > 0;
        var isInlineArrayBuffer = plan.IsInlineArrayBufferField(fieldSymbol);
        info = new InstanceFieldInfo(
            hasName ? name : null,
            isUnsupported,
            isExplicitLayout,
            isInlineArray,
            isInlineArrayBuffer);
        cache[fieldSymbol] = info;
        return info;
    }

    private CudaExpressionIr LowerField(IFieldReferenceOperation field)
    {
        var fieldSymbol = field.Field;
        if (fieldSymbol.IsStatic)
        {
            if (TryLowerStaticField(field, fieldSymbol, out var staticResult))
                return staticResult;
        }
        if (fieldSymbol.ContainingType.IsTupleType && TryGetTupleFieldName(fieldSymbol, out var tupleFieldName))
        {
            if (field.Instance is null)
                return UnsupportedExpression(field);
            var instance = Materialize(LowerOperation(field.Instance), out var tuplePrefix);
            return new CudaExpressionIr(
                tuplePrefix,
                new CudaValueIr(
                    $"({instance.Code}).{tupleFieldName}",
                    field.Type,
                    CudaEffectIr.Read,
                    false,
                    field.Syntax));
        }
        var fieldInfo = GetInstanceFieldInfo(fieldSymbol);
        if (fieldInfo.IsUnsupported)
        {
            ReportUnsupported(field.Syntax);
            return InvalidExpression(field.Syntax);
        }
        if (fieldInfo.IsExplicitLayout)
        {
            var place = LowerExplicitFieldPlace(field);
            return new CudaExpressionIr(
                place.Prefix,
                new CudaValueIr(
                    place.AccessCode,
                    field.Type,
                    CudaEffectIr.Read,
                    false,
                    field.Syntax));
        }
        var fieldInstance = field.Instance;
        if (fieldInstance is null)
            return ReferenceExpression(fieldInfo.EmittedName!, field.Type, field.Syntax);

        // The value of an inline array is its address. Only an element access keeps it inside the expression.
        if (fieldInfo.IsInlineArray && IsMisaligned(field) &&
            !(field.Parent is { } parent && IsPointerElement(parent)))
        {
            ReportUnsupported(field.Syntax);
        }

        return LowerInstanceField(field, fieldInstance, fieldInfo);
    }

    private bool TryLowerStaticField(
        IFieldReferenceOperation field,
        IFieldSymbol fieldSymbol,
        out CudaExpressionIr result)
    {
        if (hasParameters && plan.TryGetParameter(fieldSymbol, out var parameter))
        {
            result = LowerParameterField(field, parameter);
            return true;
        }
        if (plan.TryGetDeviceVariable(fieldSymbol, out var deviceVariable))
        {
            result = ReferenceExpression(deviceVariable.EmittedName, field.Type, field.Syntax);
            return true;
        }
        if (fieldSymbol.HasConstantValue)
        {
            if (CudaFunctionsMetadata.TryGetConstFieldCudaName(fieldSymbol, out var constFieldName))
            {
                RecordFunctionsTypeHeaders(ResolveType(fieldSymbol.Type));
                result = ReferenceExpression(
                    constFieldName,
                    fieldSymbol.Type,
                    field.Syntax);
                return true;
            }
            if (fieldSymbol.Type.TypeKind != TypeKind.Enum &&
                !fieldSymbol.Locations.Any(static location => location.IsInSource) &&
                !plan.TryGetRuntimeField(fieldSymbol, out _))
            {
                ReportUnsupported(field.Syntax);
                result = InvalidExpression(field.Syntax);
                return true;
            }
            result = FormatConstantFieldValue(field);
            return true;
        }
        if (CudaStorageAnalysis.IsNeverSet(fieldSymbol))
        {
            result = ValueExpression(new CudaValueIr(
                FormatType(fieldSymbol.Type, false, field.Syntax) + "{}",
                fieldSymbol.Type,
                CudaEffectIr.None,
                true,
                field.Syntax));
            return true;
        }
        if (plan.TryGetRuntimeField(fieldSymbol, out var runtimeFieldCode) &&
            runtimeFieldCode is not null)
        {
            result = ReferenceExpression(
                runtimeFieldCode,
                fieldSymbol.Type,
                field.Syntax);
            return true;
        }
        if (hasConstantArrays && plan.TryGetConstantArray(fieldSymbol, out var constant))
        {
            // As a value the table is a read-only array with its length; element access indexes the table itself.
            plan.RequireArrayViews();
            result = ValueExpression(new CudaValueIr(
                $"csharp2cuda_readonly_array_view<int>({constant.EmittedName}, {constant.Values.Length.ToString(CultureInfo.InvariantCulture)})",
                fieldSymbol.Type,
                CudaEffectIr.None,
                false,
                field.Syntax)
            {
                ViewMutability = CudaViewMutability.ReadOnly
            });
            return true;
        }
        result = null!;
        return false;
    }

    private CudaExpressionIr LowerInstanceField(
        IFieldReferenceOperation field,
        IOperation fieldInstance,
        InstanceFieldInfo fieldInfo)
    {
        var name = fieldInfo.EmittedName!;
        ImmutableArray<CudaStatementIr> prefix;
        string code;
        if (IsPointerMemberAccess(field))
        {
            var instance = Materialize(LowerOperation(fieldInstance), out prefix);
            code = $"({instance.Code})->{name}";
        }
        else if (IsPointerIndirection(fieldInstance))
        {
            var instance = LowerOperation(GetSingleChildOperation(fieldInstance));
            var saved = Materialize(instance, out prefix);
            code = $"({saved.Code})->{name}";
        }
        else if (IsVariable(fieldInstance) || IsFieldOfFreshValue(fieldInstance))
        {
            // The field is read from the original: a copy of the struct would miss what is written before the read.
            var instance = LowerPlace(fieldInstance);
            prefix = instance.Prefix;
            code = $"({instance.AccessCode}).{name}";
        }
        else
        {
            var instance = LowerOperation(fieldInstance);
            var saved = Materialize(instance, out prefix);
            code = $"({saved.Code}).{name}";
        }
        // C# gives the pointer that is stored; an array of a const struct gives a pointer to const in C++.
        var castToMutable = fieldInfo.IsInlineArray && IsCastToMutableInlineArray(field, fieldInstance);
        if (castToMutable)
        {
            code = $"const_cast<{FormatType(field.Type!, false, field.Syntax)}>({code})";
        }
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                field.Type,
                CudaEffectIr.Read,
                false,
                field.Syntax)
            {
                PointsToReadOnly = fieldInfo.IsInlineArrayBuffer &&
                    !castToMutable &&
                    (IsReadOnlyPlace(field) || CudaStorageAnalysis.IsConstInCuda(field, function))
            });
    }

    private ParameterCacheEntry GetParameterEntry(IParameterSymbol parameter, ITypeSymbol? type)
    {
        var cache = parameterCache ??= new Dictionary<IParameterSymbol, ParameterCacheEntry>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(parameter, out var entry))
            return entry;
        CudaCapturePlan? capture = null;
        var captured = hasCaptures && function.TryGetCapture(parameter, out capture);
        var name = captured ? capture!.EmittedName : GetIdentifierCached(parameter);
        var isGridConstant = IsGridConstantParameter(function, parameter);
        var indirect = captured
            ? capture!.ByReference
            : parameter.RefKind != RefKind.None && !isGridConstant;
        var code = indirect ? $"*({name})" : name;
        var addressCode = indirect ? name : null;
        var viewMutability = GetViewMutability(parameter, type);
        var pointsToReadOnly = plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
        entry = new ParameterCacheEntry(code, addressCode, isGridConstant, viewMutability, pointsToReadOnly);
        cache[parameter] = entry;
        return entry;
    }

    private LocalCacheEntry GetLocalEntry(ILocalSymbol local)
    {
        var cache = localCache ??= new Dictionary<ILocalSymbol, LocalCacheEntry>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(local, out var entry))
            return entry;
        CudaCapturePlan? capture = null;
        var captured = hasCaptures && function.TryGetCapture(local, out capture);
        var name = captured ? capture!.EmittedName : GetIdentifierCached(local);
        var indirect = captured
            ? capture!.ByReference
            : local.RefKind != RefKind.None;
        var code = indirect ? $"*({name})" : name;
        var type = local.Type;
        var isPointer = type is IPointerTypeSymbol;
        var isArrayView = !isPointer &&
            type.SpecialType == SpecialType.None &&
            plan.IsArrayViewType(type);
        entry = new LocalCacheEntry(code, indirect ? name : null, isArrayView, isPointer);
        cache[local] = entry;
        return entry;
    }

    private void GetLocalPlaceCodes(ILocalSymbol local, out string accessCode, out string addressCode)
    {
        var cache = localCache ??= new Dictionary<ILocalSymbol, LocalCacheEntry>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(local, out var entry))
        {
            accessCode = entry.Code;
            if (entry.AddressCode is { } cachedAddress)
            {
                addressCode = cachedAddress;
                return;
            }
            addressCode = $"&({entry.Code})";
            cache[local] = entry with { AddressCode = addressCode };
            return;
        }
        CudaCapturePlan? capture = null;
        var captured = hasCaptures && function.TryGetCapture(local, out capture);
        var name = captured ? capture!.EmittedName : GetIdentifierCached(local);
        var indirect = captured
            ? capture!.ByReference
            : local.RefKind != RefKind.None;
        accessCode = indirect ? $"*({name})" : name;
        addressCode = indirect ? name : $"&({name})";
        var type = local.Type;
        var isPointer = type is IPointerTypeSymbol;
        var isArrayView = !isPointer &&
            type.SpecialType == SpecialType.None &&
            plan.IsArrayViewType(type);
        cache[local] = new LocalCacheEntry(accessCode, addressCode, isArrayView, isPointer);
    }

    private CudaExpressionIr LowerParameterReference(IParameterReferenceOperation parameter)
    {
        var entry = GetParameterEntry(parameter.Parameter, parameter.Type);
        return ReferenceExpression(
            entry.Code,
            parameter.Type,
            parameter.Syntax,
            entry.ViewMutability,
            entry.PointsToReadOnly);
    }

    private CudaExpressionIr LowerLocalReference(ILocalReferenceOperation local)
    {
        var symbol = local.Local;
        var entry = GetLocalEntry(symbol);
        var type = local.Type;
        var viewMutability = entry.IsArrayView
            ? GetViewMutability(symbol, type)
            : CudaViewMutability.None;
        var pointsToReadOnly = entry.IsPointer &&
            readOnlyPointerLocals is not null &&
            readOnlyPointerLocals.Contains(symbol);
        return ReferenceExpression(
            entry.Code,
            type,
            local.Syntax,
            viewMutability,
            pointsToReadOnly);
    }

    private CudaExpressionIr LowerProperty(IPropertyReferenceOperation property)
    {
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property.Property, out var builtInProperty))
        {
            RecordFunctionsTypeHeaders(ResolveType(property.Type));
            if (property.Instance is null)
                return ReferenceExpression(builtInProperty, property.Type, property.Syntax);
            var builtInPlace = LowerBuiltInPropertyPlace(property, property.Instance, builtInProperty);
            return new CudaExpressionIr(
                builtInPlace.Prefix,
                new CudaValueIr(
                    builtInPlace.AccessCode,
                    property.Type,
                    builtInPlace.Effects,
                    false,
                    property.Syntax));
        }
        if (property.Instance is not null && CudaFunctionsMetadata.IsCLongValueProperty(property.Property))
        {
            var instance = Materialize(LowerOperation(property.Instance), out var valuePrefix).Code;
            var castType = FormatType(property.Type!, false, property.Syntax);
            return new CudaExpressionIr(
                valuePrefix,
                new CudaValueIr(
                    $"(({castType})({instance}))",
                    property.Type,
                    CudaEffectIr.None,
                    false,
                    property.Syntax));
        }
        if (property.Instance is not null &&
            property.Property is { Name: "Length", ContainingType.SpecialType: SpecialType.System_Array } &&
            TryGetParameterField(property.Instance) is { IsArray: true } lengthParameter)
        {
            return ValueExpression(new CudaValueIr(
                lengthParameter.ArrayLength.ToString(CultureInfo.InvariantCulture),
                property.Type,
                CudaEffectIr.None,
                true,
                property.Syntax));
        }
        if (plan.TryGetProperty(property.Property, out var propertyPlan))
        {
            if (property.Instance is null)
                return UnsupportedExpression(property);
            var instance = Materialize(LowerOperation(property.Instance), out var prefix);
            var name = GetIdentifierCached(propertyPlan.Symbol);
            var access = property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression) ? "->" : ".";
            return new CudaExpressionIr(
                prefix,
                new CudaValueIr(
                    $"({instance.Code}){access}{name}",
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                    property.Syntax));
        }
        if (property.Property.GetMethod is { } getter &&
            plan.InvokedAccessor(property, getter, function) is { } resolvedGetter &&
            TryGetUserDefinedCall(resolvedGetter, out _, out var getterCall))
        {
            return LowerPropertyGetter(property, resolvedGetter, getterCall);
        }
        if (property.Property.IsIndexer &&
            property.Instance is not null &&
            property.Arguments.Length == 1)
        {
            var target = Materialize(LowerOperation(property.Instance), out var targetPrefix);
            var index = Materialize(LowerOperation(property.Arguments[0].Value), out var indexPrefix);
            return new CudaExpressionIr(
                ConcatPrefix(targetPrefix, indexPrefix),
                new CudaValueIr(
                    $"({target.Code})[{index.Code}]",
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                    property.Syntax));
        }
        if (property.Instance is not null &&
            (property.Property.Name is "Length" or "IsEmpty") &&
            plan.IsArrayViewType(property.Instance.Type))
        {
            var instance = Materialize(LowerOperation(property.Instance), out var prefix);
            var code = string.Equals(property.Property.Name, "Length", StringComparison.Ordinal)
                ? $"({instance.Code}).get_length()"
                : $"({instance.Code}).is_empty()";
            return new CudaExpressionIr(
                prefix,
                new CudaValueIr(
                    code,
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                    property.Syntax));
        }
        ReportUnsupported(property.Syntax);
        return InvalidExpression(property.Syntax);
    }

    private CudaExpressionIr LowerElement(IArrayElementReferenceOperation element)
    {
        if (element.Indices.Length != 1)
        {
            ReportUnsupported(element.Syntax);
            return InvalidExpression(element.Syntax);
        }
        var indexOperation = element.Indices[0];
        var isRange = indexOperation.Kind == OperationKind.Range;
        CudaConstantArrayPlan? constantArray = null;
        CudaExpressionIr targetExpression;
        if (hasConstantArrays &&
            !isRange &&
            element.ArrayReference.Kind == OperationKind.FieldReference &&
            ((IFieldReferenceOperation)element.ArrayReference).Field is { IsStatic: true } staticField &&
            plan.TryGetConstantArray(staticField, out var foundConstant))
        {
            constantArray = foundConstant;
            targetExpression = ReferenceExpression(
                foundConstant.EmittedName,
                staticField.Type,
                element.ArrayReference.Syntax,
                CudaViewMutability.ReadOnly);
        }
        else
        {
            targetExpression = LowerOperation(element.ArrayReference);
        }
        PrefixBuffer prefix = default;
        prefix.AddRange(targetExpression.Prefix);
        var target = targetExpression.Value;
        if (target.Type is IPointerTypeSymbol)
            target = MaterializeValue(target, ref prefix);
        target = PinSingleOperand(element.ArrayReference, target, indexOperation, ref prefix, directOnly: true);
        if (isRange)
            return LowerRangeAccess(target, (IRangeOperation)indexOperation, element.Type!, ref prefix, element.Syntax.GetLocation());
        var index = constantArray is not null
            ? LowerConstantArrayIndex(indexOperation, constantArray, target, ref prefix)
            : LowerIndexArgument(indexOperation, target, ref prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                element.Type,
                CudaEffectIr.Read,
                false,
                element.Syntax));
    }

    private CudaValueIr LowerConstantArrayIndex(
        IOperation argument,
        CudaConstantArrayPlan constant,
        CudaValueIr target,
        ref PrefixBuffer prefix)
    {
        var length = constant.Values.Length;
        var location = argument.Syntax.GetLocation();
        CudaValueIr index;
        if (argument is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEnd)
        {
            var value = Materialize(LowerOperation(fromEnd.Operand), ref prefix);
            index = MaterializeValue(
                new CudaValueIr(
                    $"csharp2cuda_index_from_end({length.ToString(CultureInfo.InvariantCulture)}, {value.Code})",
                    IntType,
                    CudaEffectIr.Trap,
                    false,
                    location),
                ref prefix);
        }
        else
        {
            index = LowerIndexArgument(argument, target, ref prefix);
            if (argument.ConstantValue is { HasValue: true, Value: int constantIndex } &&
                constantIndex >= 0 &&
                constantIndex < length)
            {
                return index;
            }
        }
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(new CudaValueIr(
                $"(unsigned long long)({index.Code}) >= {length.ToString(CultureInfo.InvariantCulture)}ULL",
                BoolType,
                CudaEffectIr.Read,
                false,
                location)),
            new CudaTrapStatementIr(location),
            null,
            location));
        return index;
    }

    private CudaExpressionIr LowerImplicitIndexer(IImplicitIndexerReferenceOperation indexer)
    {
        PrefixBuffer prefix = default;
        var target = Materialize(LowerOperation(indexer.Instance), ref prefix);
        // Only an array or a span has a form for ^ and ranges; on another type they call its Length and indexer.
        if (!plan.IsArrayViewType(indexer.Instance.Type))
            ReportUnsupported(indexer.Syntax);
        if (indexer.Argument is IRangeOperation range)
            return LowerRangeAccess(target, range, indexer.Type!, ref prefix, indexer.Syntax.GetLocation());
        var argument = LowerIndexArgument(indexer.Argument, target, ref prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{argument.Code}]",
                indexer.Type,
                CudaEffectIr.Read,
                false,
                indexer.Syntax)
            {
                ViewMutability = target.ViewMutability
            });
    }

    private CudaExpressionIr LowerInlineArrayAccess(IInlineArrayAccessOperation access)
    {
        var place = LowerInlineArrayAccessPlace(access);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                place.AccessCode,
                access.Type,
                place.Effects,
                false,
                access.Syntax));
    }

    private CudaExpressionIr LowerRangeAccess(
        CudaValueIr target,
        IRangeOperation range,
        ITypeSymbol resultType,
        ref PrefixBuffer prefix,
        Location location)
    {
        target = MaterializeForReuse(target, ref prefix);
        CudaValueIr? startOperand = null;
        var startFromEnd = false;
        if (range.LeftOperand is not null)
        {
            startOperand = LowerRangeEndpointOperand(
                range.LeftOperand,
                ref prefix,
                out startFromEnd);
        }
        CudaValueIr? endOperand = null;
        var endFromEnd = false;
        if (range.RightOperand is not null)
        {
            if (startOperand is not null && range.LeftOperand is not null)
                startOperand = PinSingleOperand(range.LeftOperand, startOperand, range.RightOperand, ref prefix);
            endOperand = LowerRangeEndpointOperand(
                range.RightOperand,
                ref prefix,
                out endFromEnd);
        }
        var length = MaterializeValue(new CudaValueIr(
            $"({target.Code}).get_length()",
            IntType,
            CudaEffectIr.Read,
            false,
            range.Syntax), ref prefix);
        var start = startOperand is null
            ? new CudaValueIr(
                "0",
                length.Type,
                CudaEffectIr.None,
                true,
                range.Syntax)
            : ResolveRangeEndpoint(startOperand, startFromEnd, length);
        var end = endOperand is null
            ? length
            : ResolveRangeEndpoint(endOperand, endFromEnd, length);
        start = MaterializeForReuse(start, ref prefix);
        end = MaterializeValue(end, ref prefix);
        var sliceCode =
            $"({target.Code}).slice({start.Code}, ({end.Code}) - ({start.Code}))";
        var resultMutability = target.ViewMutability;
        if (target.Type is IArrayTypeSymbol { Rank: 1 } array &&
            resultType is IArrayTypeSymbol)
        {
            var elementName = FormatType(array.ElementType, false, location);
            var storageName = NewTemporaryName() + "_range_storage";
            prefix.Add(new CudaFixedArrayDeclarationStatementIr(
                elementName,
                storageName,
                CudaEmissionPlan.MaximumFixedLocalElementCount,
                false,
                [],
                location));
            sliceCode =
                $"csharp2cuda_copy_array({sliceCode}, {storageName}, " +
                $"{CudaEmissionPlan.MaximumFixedLocalElementCount})";
            resultMutability = CudaViewMutability.Writable;
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                sliceCode,
                resultType,
                CudaEffectIr.Read,
                false,
                location)
            {
                ViewMutability = resultMutability
            });
    }

    private CudaValueIr LowerRangeEndpointOperand(
        IOperation endpoint,
        ref PrefixBuffer prefix,
        out bool fromEnd)
    {
        fromEnd = false;
        if (endpoint.Kind == OperationKind.Conversion)
        {
            var conversion = (IConversionOperation)endpoint;
            if (conversion.Type is { SpecialType: SpecialType.None } && plan.IsIndexType(conversion.Type))
                return Materialize(LowerOperation(conversion.Operand), ref prefix);
        }
        if (endpoint.Kind == OperationKind.Unary)
        {
            var unary = (IUnaryOperation)endpoint;
            if (unary.OperatorKind == UnaryOperatorKind.Hat)
            {
                fromEnd = true;
                return Materialize(LowerOperation(unary.Operand), ref prefix);
            }
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedRangeOperation,
            endpoint.Syntax.GetLocation(),
            endpoint.Syntax.ToString()));
        return new CudaValueIr(
            "csharp2cuda_invalid",
            IntType,
            CudaEffectIr.None,
            true,
            endpoint.Syntax);
    }

    private static CudaValueIr ResolveRangeEndpoint(
        CudaValueIr operand,
        bool fromEnd,
        CudaValueIr length) => fromEnd
        ? operand with
        {
            Code = $"csharp2cuda_index_from_end({length.Code}, {operand.Code})",
            Type = length.Type,
            Effects = CudaEffectIr.Trap,
            IsSimple = false
        }
        : operand;

    private CudaValueIr LowerIndexArgument(
        IOperation argument,
        CudaValueIr target,
        ref PrefixBuffer prefix)
    {
        if (argument.Kind == OperationKind.Unary)
        {
            var fromEnd = (IUnaryOperation)argument;
            if (fromEnd.OperatorKind == UnaryOperatorKind.Hat)
            {
                var value = Materialize(LowerOperation(fromEnd.Operand), ref prefix);
                var length = MaterializeValue(new CudaValueIr(
                    $"({target.Code}).get_length()",
                    IntType,
                    CudaEffectIr.Read,
                    false,
                    argument.Syntax), ref prefix);
                return new CudaValueIr(
                    $"csharp2cuda_index_from_end({length.Code}, {value.Code})",
                    length.Type,
                    CudaEffectIr.Trap,
                    false,
                    argument.Syntax);
            }
        }
        else if (argument.Kind == OperationKind.Conversion)
        {
            var conversion = (IConversionOperation)argument;
            if (conversion.Type is { SpecialType: SpecialType.None } && plan.IsIndexType(conversion.Type))
                return Materialize(LowerOperation(conversion.Operand), ref prefix);
        }
        return Materialize(LowerOperation(argument), ref prefix);
    }

    private CudaExpressionIr LowerPointerElement(IOperation element)
    {
        CudaExpressionIr targetExpression;
        CudaExpressionIr indexExpression;
        if (TryGetTwoChildOperations(element, out var targetOperation, out var indexOperation))
        {
            if (targetOperation is IFieldReferenceOperation array &&
                IsInlineArrayMember(array) &&
                IsMisaligned(array))
            {
                return LowerMisalignedPointerElementValue(element);
            }
            targetExpression = LowerOperation(targetOperation);
            indexExpression = LowerOperation(indexOperation);
        }
        else if (TryGetInlineArray(element, out var fallbackArray) && IsMisaligned(fallbackArray))
        {
            return LowerMisalignedPointerElementValue(element);
        }
        else if (element.Syntax is ElementAccessExpressionSyntax syntax &&
            syntax.ArgumentList.Arguments.Count == 1)
        {
            return LowerPointerElement(syntax);
        }
        else
        {
            ReportUnsupported(element.Syntax);
            return InvalidExpression(element.Syntax);
        }
        var target = Materialize(targetExpression, out var targetPrefix);
        var index = Materialize(indexExpression, out var indexPrefix);
        var elementType = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type;
        return new CudaExpressionIr(
            ConcatPrefix(targetPrefix, indexPrefix),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                elementType,
                CudaEffectIr.Read,
                false,
                element.Syntax)
            {
                PointsToReadOnly = element.Type is IPointerTypeSymbol && IsReadOnlyPointerExpression(element)
            });
    }

    private CudaExpressionIr LowerMisalignedPointerElementValue(IOperation element)
    {
        var place = LowerPlace(element);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                place.AccessCode,
                place.Type,
                CudaEffectIr.Read,
                false,
                element.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerPointerElement(ElementAccessExpressionSyntax syntax)
    {
        if (syntax.ArgumentList.Arguments.Count != 1)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax);
        }

        var target = Materialize(LowerExpression(syntax.Expression), out var targetPrefix);
        var index = Materialize(
            LowerExpression(syntax.ArgumentList.Arguments[0].Expression),
            out var indexPrefix);
        return new CudaExpressionIr(
            ConcatPrefix(targetPrefix, indexPrefix),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                GetExpressionType(syntax),
                CudaEffectIr.Read,
                false,
                syntax)
            {
                PointsToReadOnly = target.PointsToReadOnly
            });
    }

    private CudaExpressionIr LowerIndirection(IOperation indirection)
    {
        var pointer = Materialize(
            LowerOperation(GetSingleChildOperation(indirection)),
            out var prefix);
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                $"*({pointer.Code})",
                indirection.Type,
                CudaEffectIr.Read,
                false,
                indirection.Syntax)
            {
                PointsToReadOnly = IsReadOnlyPointerExpression(indirection)
            });
    }

    private CudaParameterPlan? TryGetParameterField(IOperation operation)
    {
        while (operation is IConversionOperation { Conversion.IsIdentity: true } conversion)
            operation = conversion.Operand;
        return operation is IFieldReferenceOperation field &&
            plan.TryGetParameter(field.Field, out var parameter)
            ? parameter
            : null;
    }

    private void ReportParameterWrite(IOperation operation) =>
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ConstantWrite,
            operation.Syntax.GetLocation(),
            ((IFieldReferenceOperation)UnwrapIdentity(operation)).Field.Name));

    private static IOperation UnwrapIdentity(IOperation operation)
    {
        while (operation is IConversionOperation { Conversion.IsIdentity: true } conversion)
            operation = conversion.Operand;
        return operation;
    }

    private CudaExpressionIr LowerAddress(IAddressOfOperation address)
    {
        if (TryGetParameterField(address.Reference) is not null)
        {
            ReportParameterWrite(address.Reference);
            return InvalidExpression(address.Syntax);
        }
        var place = LowerPlace(address.Reference);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                EscapingAddress(place),
                address.Type,
                place.Effects,
                false,
                address.Syntax)
            {
                PointsToReadOnly = place.IsConst
            });
    }

    private bool TryLowerRecordMemberInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        out CudaExpressionIr result)
    {
        if (CudaEmissionPlan.IsGeneratedRecordMember(targetMethod) &&
            !CudaFunctionsMetadata.IsFunctionsNamedType(targetMethod.ContainingType))
        {
            if (string.Equals(targetMethod.Name, nameof(object.Equals), StringComparison.Ordinal) &&
                invocation.Instance is not null &&
                targetMethod.Parameters is [{ Type: var compared }] &&
                SymbolEqualityComparer.Default.Equals(compared, targetMethod.ContainingType))
            {
                result = LowerRecordEquality(
                    invocation.Instance,
                    invocation.Arguments[0].Value,
                    negate: false,
                    invocation.Type,
                    invocation.Syntax.GetLocation(),
                    receiverByReference: true);
                return true;
            }
            if (string.Equals(targetMethod.Name, "Deconstruct", StringComparison.Ordinal) && invocation.Instance is not null)
            {
                result = LowerRecordDeconstruct(invocation, targetMethod);
                return true;
            }
        }
        result = null!;
        return false;
    }

    private ResolvedCallInfo ResolveInvocationCallInfo(IMethodSymbol sourceTarget)
    {
        var cache = callInfoCache ??= new Dictionary<IMethodSymbol, ResolvedCallInfo>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(sourceTarget, out var cached))
            return cached;
        var targetMethod = plan.ResolveMethod(sourceTarget, function);
        var isCudaAnyOrder = IsCudaAnyOrderMethod(targetMethod);
        var isConsteval = !isCudaAnyOrder && CudaFunctionsMetadata.IsConstevalMethod(targetMethod);
        var isRecordMember = !isCudaAnyOrder && !isConsteval &&
            CudaEmissionPlan.IsGeneratedRecordMember(targetMethod) &&
            !CudaFunctionsMetadata.IsFunctionsNamedType(targetMethod.ContainingType);
        CudaCallPlan? call = null;
        CudaFunctionPlan? targetFunction = null;
        ImmutableArray<int> templateOrdinals = [];
        var isPureCall = false;
        if (!isCudaAnyOrder && !isConsteval && !isRecordMember)
        {
            call = plan.GetCallPlan(targetMethod);
            if (call is not null)
            {
                if (plan.TryGetFunction(targetMethod, out var plannedFunction))
                {
                    targetFunction = plannedFunction;
                    templateOrdinals = plan.GetTemplateParameterOrdinals(plannedFunction);
                }
                isPureCall = plan.IsPureCall(targetMethod);
            }
        }
        var info = new ResolvedCallInfo(
            targetMethod,
            isCudaAnyOrder,
            isConsteval,
            isRecordMember,
            call,
            targetFunction,
            templateOrdinals,
            isPureCall);
        cache[sourceTarget] = info;
        return info;
    }

    private IMethodSymbol ResolveInvocationSourceTarget(IInvocationOperation invocation)
    {
        if (invocation.Instance is not null && TryGetDirectAnonymousFunction(invocation.Instance, out var anonymous))
            return anonymous.Symbol;
        if (invocation.TargetMethod.ContainingType.TypeKind == TypeKind.Interface)
            return plan.InvokedMethod(invocation, function);
        return invocation.TargetMethod;
    }

    private CudaExpressionIr LowerInvocation(
        IInvocationOperation invocation,
        bool preserveReference = false)
    {
        var reducedFrom = invocation.TargetMethod.ReducedFrom;
        var info = ResolveInvocationCallInfo(ResolveInvocationSourceTarget(invocation));
        var targetMethod = info.TargetMethod;
        if (info.IsCudaAnyOrder)
        {
            var location = invocation.Syntax.GetLocation();
            ReportInvalidUnroll(location, InvalidAnyOrderMessage);
            return InvalidExpression(location);
        }
        if (info.IsConsteval && TryLowerConstevalInvocation(invocation, targetMethod, out var constevalInvocation))
            return constevalInvocation;
        if (info.IsRecordMember && TryLowerRecordMemberInvocation(invocation, targetMethod, out var recordInvocation))
            return recordInvocation;

        var call = info.Call;
        var targetFunction = info.TargetFunction;
        var templateOrdinals = info.TemplateOrdinals;
        var isPureCall = info.IsPureCall;
        if (info.IsRecordMember)
        {
            call = plan.GetCallPlan(targetMethod);
            if (call is not null)
            {
                if (plan.TryGetFunction(targetMethod, out var plannedFunction))
                {
                    targetFunction = plannedFunction;
                    templateOrdinals = plan.GetTemplateParameterOrdinals(plannedFunction);
                }
                isPureCall = plan.IsPureCall(targetMethod);
            }
        }
        if (call is null)
        {
            var location = invocation.Syntax.GetLocation();
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedCall,
                location,
                invocation.TargetMethod.ToDisplayString(
                    SymbolDisplayFormat.CSharpErrorMessageFormat)));
            return InvalidExpression(location);
        }

        if (CudaFunctionsMetadata.IsFunctionsCallKind(call.Kind))
        {
            if (TryLowerFunctionsLayoutInvocation(invocation, targetMethod, call, out var layoutResult))
                return layoutResult;
            return LowerFunctionsInvocation(invocation, targetMethod, call, preserveReference);
        }
        if (call.Kind == CudaCallKind.SliceView)
            return LowerSliceView(invocation);
        if (call.Kind == CudaCallKind.AsSpanView)
            return LowerAsSpanView(invocation);
        if (TryLowerIntrinsicCall(invocation, targetMethod, call, preserveReference, out var intrinsic))
            return intrinsic;

        return LowerPlannedInvocation(
            invocation,
            targetMethod,
            call,
            targetFunction,
            templateOrdinals,
            isPureCall,
            reducedFrom is not null,
            preserveReference);
    }

    private bool TryLowerIntrinsicCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        if (call.Kind is CudaCallKind.ClearView or CudaCallKind.FillView or
            CudaCallKind.CopyView or CudaCallKind.TryCopyView)
        {
            result = LowerViewOperation(invocation, call);
            return true;
        }
        if (call.Kind == CudaCallKind.Unroll)
        {
            result = LowerUnrollOrStorage(invocation, call.Kind);
            return true;
        }
        if (TryLowerBuiltInCall(invocation, targetMethod, call.Kind, preserveReference, out var builtIn))
        {
            result = builtIn;
            return true;
        }
        result = null!;
        return false;
    }

    private CudaExpressionIr LowerPlannedInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        CudaFunctionPlan? targetFunction,
        ImmutableArray<int> templateOrdinals,
        bool isPureCall,
        bool isReducedExtension,
        bool preserveReference)
    {
        var hasInstance = targetFunction is not null
            ? targetFunction.HasInstance
            : !targetMethod.IsStatic;
        var captureCount = targetFunction is not null ? targetFunction.Captures.Length : 0;
        if (!isReducedExtension &&
            captureCount == 0 &&
            templateOrdinals.IsEmpty &&
            invocation.Arguments.Length == targetMethod.Parameters.Length)
        {
            if (!hasInstance &&
                targetMethod.Parameters.Length <= 3 &&
                TryLowerSimpleStaticInvocation(
                    invocation,
                    targetMethod,
                    call,
                    isPureCall,
                    preserveReference,
                    out var simpleResult))
            {
                return simpleResult;
            }
            if (hasInstance &&
                targetMethod.Parameters.Length <= 1 &&
                invocation.Instance is not null &&
                !IsPointerMethodAccess(invocation) &&
                TryLowerSimpleInstanceInvocation(
                    invocation,
                    targetMethod,
                    call,
                    isPureCall,
                    preserveReference,
                    out var simpleInstanceResult))
            {
                return simpleInstanceResult;
            }
        }

        PrefixBuffer prefix = default;
        var templateSuffix = !templateOrdinals.IsEmpty
            ? BuildUserTemplateCallSuffix(invocation, targetMethod, isReducedExtension, templateOrdinals)
            : string.Empty;
        var argumentCount = targetMethod.Parameters.Length + (hasInstance ? 1 : 0) + captureCount;
        string?[] arguments = argumentCount == 0 ? [] : new string?[argumentCount];
        var argumentOffset = hasInstance ? 1 : 0;
        if (hasInstance)
        {
            if (invocation.Instance is null || IsPointerMethodAccess(invocation))
                return UnsupportedExpression(invocation);
            arguments[0] = LowerInstanceAddress(invocation.Instance, ref prefix, targetMethod);
        }
        else if (isReducedExtension)
        {
            if (invocation.Instance is null)
                return UnsupportedExpression(invocation);
            arguments[0] = LowerCallArgument(
                invocation.Instance,
                targetMethod.Parameters[0],
                ref prefix);
        }
        var explicitArguments = OrderArgumentsBySource(invocation.Arguments, skipDefaultArguments: true);
        PopulateInvocationArguments(
            invocation,
            targetMethod,
            isReducedExtension,
            argumentOffset,
            arguments,
            ref prefix,
            explicitArguments,
            templateOrdinals);
        if (targetFunction is not null)
        {
            for (var index = 0; index < targetFunction.Captures.Length; index++)
            {
                arguments[argumentOffset + targetMethod.Parameters.Length + index] =
                    LowerCaptureArgument(targetFunction.Captures[index], ref prefix);
            }
        }
        var finalArguments = templateOrdinals.IsEmpty
            ? arguments
            : FilterTemplateArguments(arguments, argumentOffset, templateOrdinals);
        foreach (ref var argument in finalArguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        var callCode = templateSuffix.Length > 0
            ? $"{call.Name}{templateSuffix}({string.Join(", ", finalArguments)})"
            : FormatCall(call, finalArguments);
        return FinishPlannedInvocation(
            invocation,
            targetMethod,
            callCode,
            prefix.ToImmutable(),
            isPureCall,
            preserveReference);
    }

    private bool TryLowerSimpleInstanceInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool isPureCall,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        if (targetMethod.Parameters.Length == 0)
        {
            PrefixBuffer prefix = default;
            var receiver = LowerInstanceAddress(invocation.Instance!, ref prefix, targetMethod);
            result = FinishPlannedInvocation(
                invocation,
                targetMethod,
                FormatCall(call, receiver),
                prefix.ToImmutable(),
                isPureCall,
                preserveReference);
            return true;
        }
        var arg0 = invocation.Arguments[0];
        var param0 = targetMethod.Parameters[0];
        if (!IsSimpleStaticValueArgument(arg0, param0, 0))
        {
            result = null!;
            return false;
        }
        PrefixBuffer oneArgPrefix = default;
        var receiverAddress = LowerInstanceAddress(invocation.Instance!, ref oneArgPrefix, targetMethod);
        var argValue = LowerSimpleValueArgument(arg0, param0, out var argPrefix);
        oneArgPrefix.AddRange(argPrefix);
        result = FinishPlannedInvocation(
            invocation,
            targetMethod,
            FormatCall(call, receiverAddress, argValue.Code),
            oneArgPrefix.ToImmutable(),
            isPureCall,
            preserveReference);
        return true;
    }

    private bool TryLowerSimpleStaticInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool isPureCall,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        switch (targetMethod.Parameters.Length)
        {
            case 0:
                result = FinishPlannedInvocation(
                    invocation,
                    targetMethod,
                    call.Name + "()",
                    [],
                    isPureCall,
                    preserveReference);
                return true;
            case 1:
                return TryLowerSingleArgStaticInvocation(
                    invocation,
                    targetMethod,
                    call,
                    isPureCall,
                    preserveReference,
                    out result);
            case 2:
                return TryLowerTwoArgStaticInvocation(
                    invocation,
                    targetMethod,
                    call,
                    isPureCall,
                    preserveReference,
                    out result);
            case 3:
                return TryLowerThreeArgStaticInvocation(
                    invocation,
                    targetMethod,
                    call,
                    isPureCall,
                    preserveReference,
                    out result);
            default:
                result = null!;
                return false;
        }
    }

    private bool IsSimpleStaticValueArgument(
        IArgumentOperation argument,
        IParameterSymbol parameter,
        int expectedOrdinal) =>
        argument.ArgumentKind == ArgumentKind.Explicit &&
        argument.Parameter is { Ordinal: var ordinal } &&
        ordinal == expectedOrdinal &&
        parameter.RefKind == RefKind.None &&
        !(parameter.Type.SpecialType == SpecialType.None &&
          plan.IsArrayViewType(parameter.Type) &&
          IsNullConstant(argument.Value));

    private CudaValueIr LowerSimpleValueArgument(
        IArgumentOperation argument,
        IParameterSymbol targetParameter,
        out ImmutableArray<CudaStatementIr> argPrefix)
    {
        RejectReadOnlyArgument(argument.Value, targetParameter);
        if (targetParameter.Type.SpecialType == SpecialType.None)
            RejectScopedAtomicRefArgument(argument.Value, targetParameter);
        var lowered = LowerOperation(argument.Value);
        if (lowered.Value.ViewMutability == CudaViewMutability.ReadOnly &&
            plan.IsViewParameterWritable(targetParameter))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                argument.Syntax.GetLocation(),
                targetParameter.Name));
        }
        return Materialize(lowered, out argPrefix);
    }

    private bool TryLowerSingleArgStaticInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool isPureCall,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        var argument = invocation.Arguments[0];
        var targetParameter = targetMethod.Parameters[0];
        if (!IsSimpleStaticValueArgument(argument, targetParameter, 0))
        {
            result = null!;
            return false;
        }
        var materialized = LowerSimpleValueArgument(argument, targetParameter, out var argPrefix);
        var callCode = FormatCall(call, materialized.Code);
        result = FinishPlannedInvocation(
            invocation,
            targetMethod,
            callCode,
            argPrefix,
            isPureCall,
            preserveReference);
        return true;
    }

    private bool TryLowerTwoArgStaticInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool isPureCall,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        var arg0 = invocation.Arguments[0];
        var arg1 = invocation.Arguments[1];
        var param0 = targetMethod.Parameters[0];
        var param1 = targetMethod.Parameters[1];
        if (!IsSimpleStaticValueArgument(arg0, param0, 0) ||
            !IsSimpleStaticValueArgument(arg1, param1, 1) ||
            arg0.Syntax.SpanStart > arg1.Syntax.SpanStart)
        {
            result = null!;
            return false;
        }
        var first = LowerSimpleValueArgument(arg0, param0, out var firstPrefix);
        if (MayOperationWrite(arg1.Value) && CanBeAffectedByLaterOperand(arg0.Value, first))
        {
            var later = OperandOrder.Analyze(arg1.Value);
            if (later.Writes && OperandOrder.CanChange(OperandOrder.Analyze(arg0.Value), later))
            {
                first = PinValue(
                    first with
                    {
                        PointsToReadOnly = first.PointsToReadOnly || IsReadOnlyPointerExpression(arg0.Value)
                    },
                    ref firstPrefix);
            }
        }
        var second = LowerSimpleValueArgument(arg1, param1, out var secondPrefix);
        var callCode = FormatCall(call, first.Code, second.Code);
        result = FinishPlannedInvocation(
            invocation,
            targetMethod,
            callCode,
            ConcatPrefix(firstPrefix, secondPrefix),
            isPureCall,
            preserveReference);
        return true;
    }

    private bool TryLowerThreeArgStaticInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call,
        bool isPureCall,
        bool preserveReference,
        out CudaExpressionIr result)
    {
        var arg0 = invocation.Arguments[0];
        var arg1 = invocation.Arguments[1];
        var arg2 = invocation.Arguments[2];
        var param0 = targetMethod.Parameters[0];
        var param1 = targetMethod.Parameters[1];
        var param2 = targetMethod.Parameters[2];
        if (!IsSimpleStaticValueArgument(arg0, param0, 0) ||
            !IsSimpleStaticValueArgument(arg1, param1, 1) ||
            !IsSimpleStaticValueArgument(arg2, param2, 2) ||
            arg0.Syntax.SpanStart > arg1.Syntax.SpanStart ||
            arg1.Syntax.SpanStart > arg2.Syntax.SpanStart ||
            MayOperationWrite(arg1.Value) ||
            MayOperationWrite(arg2.Value))
        {
            result = null!;
            return false;
        }
        var first = LowerSimpleValueArgument(arg0, param0, out var firstPrefix);
        var second = LowerSimpleValueArgument(arg1, param1, out var secondPrefix);
        var third = LowerSimpleValueArgument(arg2, param2, out var thirdPrefix);
        var callCode = FormatCall(call, first.Code, second.Code, third.Code);
        result = FinishPlannedInvocation(
            invocation,
            targetMethod,
            callCode,
            ConcatPrefix(firstPrefix, secondPrefix, thirdPrefix),
            isPureCall,
            preserveReference);
        return true;
    }

    private CudaExpressionIr FinishPlannedInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        string callCode,
        ImmutableArray<CudaStatementIr> prefix,
        bool isPureCall,
        bool preserveReference)
    {
        var effects = isPureCall ? CudaEffectIr.None : CudaEffectIr.Call;
        var resultType = ResolveType(invocation.Type);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
            {
                resultType = GetPointerType(targetMethod.ReturnType);
            }
            else
            {
                callCode = $"*({callCode})";
            }
        }
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                callCode,
                resultType,
                effects,
                false,
                invocation.Syntax)
            {
                PointsToReadOnly = preserveReference && targetMethod.ReturnsByRefReadonly
            });
    }

    private static string FormatCallArgument(ImmutableArray<string?> casts, int index, string? argument) =>
        !casts.IsDefault && index < casts.Length && casts[index] is { } type
            ? $"(({type})({argument}))"
            : argument ?? string.Empty;

    private static string FormatCall(CudaCallPlan call, string? arg0) =>
        $"{call.Name}({FormatCallArgument(call.Casts, 0, arg0)})";

    private static string FormatCall(CudaCallPlan call, string? arg0, string? arg1) =>
        $"{call.Name}({FormatCallArgument(call.Casts, 0, arg0)}, {FormatCallArgument(call.Casts, 1, arg1)})";

    private static string FormatCall(CudaCallPlan call, string? arg0, string? arg1, string? arg2) =>
        $"{call.Name}({FormatCallArgument(call.Casts, 0, arg0)}, {FormatCallArgument(call.Casts, 1, arg1)}, {FormatCallArgument(call.Casts, 2, arg2)})";

    private static string FormatCall(CudaCallPlan call, List<string> arguments)
    {
        var count = arguments.Count;
        if (count == 0)
            return call.Name + "()";
        if (count == 1)
            return FormatCall(call, arguments[0]);
        if (count == 2)
            return FormatCall(call, arguments[0], arguments[1]);
        if (count == 3)
            return FormatCall(call, arguments[0], arguments[1], arguments[2]);
        var casts = call.Casts;
        if (casts.IsDefault)
            return $"{call.Name}({string.Join(", ", arguments)})";
        var formatted = new string[count];
        for (var index = 0; index < count; index++)
            formatted[index] = FormatCallArgument(casts, index, arguments[index]);
        return $"{call.Name}({string.Join(", ", formatted)})";
    }

    private static string FormatCall(CudaCallPlan call, string?[] arguments)
    {
        var casts = call.Casts;
        if (arguments.Length == 0)
            return call.Name + "()";
        if (arguments.Length == 1)
            return $"{call.Name}({FormatCallArgument(casts, 0, arguments[0])})";
        if (arguments.Length == 2)
        {
            return $"{call.Name}({FormatCallArgument(casts, 0, arguments[0])}, {FormatCallArgument(casts, 1, arguments[1])})";
        }
        if (arguments.Length == 3)
        {
            return $"{call.Name}({FormatCallArgument(casts, 0, arguments[0])}, {FormatCallArgument(casts, 1, arguments[1])}, {FormatCallArgument(casts, 2, arguments[2])})";
        }
        if (casts.IsDefault)
            return $"{call.Name}({string.Join(", ", arguments)})";
        var formatted = new string?[arguments.Length];
        for (var index = 0; index < arguments.Length; index++)
            formatted[index] = FormatCallArgument(casts, index, arguments[index]);
        return $"{call.Name}({string.Join(", ", formatted)})";
    }

    private bool CanAnyLaterExplicitArgumentWrite(ImmutableArray<IArgumentOperation> explicitArguments)
    {
        var first = true;
        foreach (var argument in explicitArguments)
        {
            if (first)
            {
                first = false;
                continue;
            }
            if (MayOperationWrite(argument.Value))
                return true;
        }
        return false;
    }

    private static bool IsPointerMethodAccess(IInvocationOperation invocation) =>
        invocation.Syntax is InvocationExpressionSyntax
        {
            Expression: MemberAccessExpressionSyntax
            {
                RawKind: (int)SyntaxKind.PointerMemberAccessExpression
            }
        };

    private OperandSlot LowerValueInvocationArgument(
        IArgumentOperation argument,
        IParameterSymbol targetParameter,
        List<OperandSlot> slotOperands,
        ref PrefixBuffer prefix)
    {
        PinEarlierOperands(slotOperands, argument.Value, ref prefix);
        RejectReadOnlyArgument(argument.Value, targetParameter);
        if (targetParameter.Type.SpecialType == SpecialType.None)
            RejectScopedAtomicRefArgument(argument.Value, targetParameter);
        var lowered = LowerOperation(argument.Value);
        if (lowered.Value.ViewMutability == CudaViewMutability.ReadOnly &&
            plan.IsViewParameterWritable(targetParameter))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                argument.Syntax.GetLocation(),
                targetParameter.Name));
        }
        var valueSlot = new OperandSlot(argument.Value, Materialize(lowered, ref prefix));
        slotOperands.Add(valueSlot);
        return valueSlot;
    }

    private void PopulateInvocationArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int argumentOffset,
        string?[] arguments,
        ref PrefixBuffer prefix,
        ImmutableArray<IArgumentOperation> explicitArguments,
        ImmutableArray<int> templateOrdinals = default)
    {
        if (explicitArguments.Length == 1)
        {
            PopulateSingleExplicitArgument(
                explicitArguments[0],
                targetMethod,
                isReducedExtension,
                argumentOffset,
                arguments,
                ref prefix,
                templateOrdinals);
        }
        else if (!explicitArguments.IsEmpty && !CanAnyLaterExplicitArgumentWrite(explicitArguments))
        {
            foreach (var argument in explicitArguments)
            {
                PopulateSingleExplicitArgument(
                    argument,
                    targetMethod,
                    isReducedExtension,
                    argumentOffset,
                    arguments,
                    ref prefix,
                    templateOrdinals);
            }
        }
        else if (!explicitArguments.IsEmpty)
        {
            PopulateOrderedExplicitArguments(
                explicitArguments,
                targetMethod,
                isReducedExtension,
                argumentOffset,
                arguments,
                ref prefix,
                templateOrdinals);
        }
        if (explicitArguments.Length < invocation.Arguments.Length)
        {
            PopulateDefaultInvocationArguments(
                invocation.Arguments,
                targetMethod,
                isReducedExtension,
                argumentOffset,
                arguments,
                ref prefix,
                templateOrdinals);
        }
    }

    private void PopulateOrderedExplicitArguments(
        ImmutableArray<IArgumentOperation> explicitArguments,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int argumentOffset,
        string?[] arguments,
        ref PrefixBuffer prefix,
        ImmutableArray<int> templateOrdinals)
    {
        var slots = new List<(OperandSlot Slot, int Index)>(explicitArguments.Length);
        var slotOperands = new List<OperandSlot>(explicitArguments.Length);
        foreach (var argument in explicitArguments)
        {
            // Only a value passed through __arglist has no parameter.
            if (argument.Parameter is null)
            {
                ReportArgList(argument.Syntax);
                continue;
            }
            var ordinal = argument.Parameter.Ordinal;
            if (isReducedExtension)
                ordinal++;
            if (!templateOrdinals.IsDefaultOrEmpty && templateOrdinals.Contains(ordinal))
                continue;
            var targetParameter = targetMethod.Parameters[ordinal];
            if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection)
            {
                PinEarlierOperands(slotOperands, argument.Value, ref prefix);
                var paramsSlot = new OperandSlot(
                    argument.Value,
                    LowerExpandedParamsArgument(argument, targetParameter, ref prefix));
                slotOperands.Add(paramsSlot);
                slots.Add((paramsSlot, argumentOffset + ordinal));
                continue;
            }
            if (targetParameter.RefKind == RefKind.None)
            {
                if (targetParameter.Type.SpecialType == SpecialType.None &&
                    plan.IsArrayViewType(targetParameter.Type) &&
                    IsNullConstant(argument.Value))
                {
                    arguments[argumentOffset + ordinal] = CreateNullView(
                        targetParameter,
                        argument.Syntax.GetLocation());
                    continue;
                }
                slots.Add((
                    LowerValueInvocationArgument(argument, targetParameter, slotOperands, ref prefix),
                    argumentOffset + ordinal));
            }
            else
            {
                slots.Add((
                    AddArgumentOperand(slotOperands, argument.Value, targetParameter, ref prefix),
                    argumentOffset + ordinal));
            }
        }
        foreach (ref readonly var slotEntry in CollectionsMarshal.AsSpan(slots))
        {
            var (slot, slotIndex) = slotEntry;
            arguments[slotIndex] = slot.Code;
        }
    }

    private void PopulateDefaultInvocationArguments(
        ImmutableArray<IArgumentOperation> invocationArguments,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int argumentOffset,
        string?[] arguments,
        ref PrefixBuffer prefix,
        ImmutableArray<int> templateOrdinals)
    {
        foreach (var argument in invocationArguments)
        {
            if (argument.ArgumentKind != ArgumentKind.DefaultValue || argument.Parameter is null)
                continue;
            var ordinal = argument.Parameter.Ordinal + (isReducedExtension ? 1 : 0);
            if (!templateOrdinals.IsDefaultOrEmpty && templateOrdinals.Contains(ordinal))
                continue;
            var targetParameter = targetMethod.Parameters[ordinal];
            arguments[argumentOffset + ordinal] = targetParameter.RefKind == RefKind.None
                ? Materialize(LowerOperation(argument.Value), ref prefix).Code
                : LowerCallArgument(argument.Value, targetParameter, ref prefix);
        }
    }

    private void PopulateSingleExplicitArgument(
        IArgumentOperation argument,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int argumentOffset,
        string?[] arguments,
        ref PrefixBuffer prefix,
        ImmutableArray<int> templateOrdinals)
    {
        if (argument.Parameter is null)
        {
            ReportArgList(argument.Syntax);
            return;
        }
        var ordinal = argument.Parameter.Ordinal;
        if (isReducedExtension)
            ordinal++;
        if (!templateOrdinals.IsDefaultOrEmpty && templateOrdinals.Contains(ordinal))
            return;
        var targetParameter = targetMethod.Parameters[ordinal];
        if (argument.ArgumentKind is ArgumentKind.ParamArray or ArgumentKind.ParamCollection)
        {
            arguments[argumentOffset + ordinal] = LowerExpandedParamsArgument(argument, targetParameter, ref prefix);
            return;
        }
        if (targetParameter.RefKind == RefKind.None)
        {
            if (targetParameter.Type.SpecialType == SpecialType.None &&
                plan.IsArrayViewType(targetParameter.Type) &&
                IsNullConstant(argument.Value))
            {
                arguments[argumentOffset + ordinal] = CreateNullView(
                    targetParameter,
                    argument.Syntax.GetLocation());
                return;
            }
            RejectReadOnlyArgument(argument.Value, targetParameter);
            if (targetParameter.Type.SpecialType == SpecialType.None)
                RejectScopedAtomicRefArgument(argument.Value, targetParameter);
            var lowered = LowerOperation(argument.Value);
            if (lowered.Value.ViewMutability == CudaViewMutability.ReadOnly &&
                plan.IsViewParameterWritable(targetParameter))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ViewEscape,
                    argument.Syntax.GetLocation(),
                    targetParameter.Name));
            }
            arguments[argumentOffset + ordinal] = Materialize(lowered, ref prefix).Code;
            return;
        }
        if (targetParameter.Type.SpecialType == SpecialType.None)
            RejectScopedAtomicRefArgument(argument.Value, targetParameter);
        arguments[argumentOffset + ordinal] = LowerCallArgument(argument.Value, targetParameter, ref prefix);
    }

    private static bool TryGetDirectAnonymousFunction(
        IOperation? operation,
        out IAnonymousFunctionOperation anonymous)
    {
        while (operation is { Kind: OperationKind.Conversion })
            operation = ((IConversionOperation)operation).Operand;
        if (operation is { Kind: OperationKind.DelegateCreation } &&
            ((IDelegateCreationOperation)operation).Target is IAnonymousFunctionOperation value)
        {
            anonymous = value;
            return true;
        }
        anonymous = null!;
        return false;
    }

    private string LowerCaptureArgument(
        CudaCapturePlan capture,
        ref PrefixBuffer prefix)
    {
        if (function.TryGetCapture(capture.Symbol, out var forwarded))
        {
            if (capture.ByReference)
                return forwarded.ByReference
                    ? forwarded.EmittedName
                    : $"&({forwarded.EmittedName})";
            var code = forwarded.ByReference
                ? $"*({forwarded.EmittedName})"
                : forwarded.EmittedName;
            return MaterializeValue(new CudaValueIr(
                code,
                capture.Type,
                CudaEffectIr.Read,
                true,
                capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation()), ref prefix).Code;
        }

        var name = GetIdentifierCached(capture.Symbol);
        var sourceIsReference = capture.Symbol switch
        {
            IParameterSymbol parameter => parameter.RefKind != RefKind.None && !IsGridConstantParameter(function, parameter),
            ILocalSymbol local => local.RefKind != RefKind.None,
            _ => false
        };
        if (capture.ByReference)
            return sourceIsReference ? name : $"&({name})";
        var valueCode = sourceIsReference ? $"*({name})" : name;
        return MaterializeValue(new CudaValueIr(
            valueCode,
            capture.Type,
            CudaEffectIr.Read,
            true,
            capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation()), ref prefix).Code;
    }

    private string LowerCaptureArgument(
        CudaCapturePlan capture,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (function.TryGetCapture(capture.Symbol, out var forwarded))
        {
            if (capture.ByReference)
                return forwarded.ByReference
                    ? forwarded.EmittedName
                    : $"&({forwarded.EmittedName})";
            var code = forwarded.ByReference
                ? $"*({forwarded.EmittedName})"
                : forwarded.EmittedName;
            return MaterializeValue(new CudaValueIr(
                code,
                capture.Type,
                CudaEffectIr.Read,
                true,
                capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation()), prefix).Code;
        }

        var name = GetIdentifierCached(capture.Symbol);
        var sourceIsReference = capture.Symbol switch
        {
            IParameterSymbol parameter => parameter.RefKind != RefKind.None && !IsGridConstantParameter(function, parameter),
            ILocalSymbol local => local.RefKind != RefKind.None,
            _ => false
        };
        if (capture.ByReference)
            return sourceIsReference ? name : $"&({name})";
        var valueCode = sourceIsReference ? $"*({name})" : name;
        return MaterializeValue(new CudaValueIr(
            valueCode,
            capture.Type,
            CudaEffectIr.Read,
            true,
            capture.Symbol.Locations.FirstOrDefault() ?? function.Syntax.GetLocation()), prefix).Code;
    }

    private string LowerExpandedParamsArgument(
        IArgumentOperation argument,
        IParameterSymbol parameter,
        ref PrefixBuffer prefix)
    {
        ImmutableArray<IOperation> elements;
        if (argument.Value is IArrayCreationOperation
            {
                Initializer: { } initializer
            })
        {
            elements = initializer.ElementValues;
        }
        else if (argument.Value is ICollectionExpressionOperation collection)
        {
            elements = collection.Elements;
        }
        else
        {
            ReportUnsupported(argument.Syntax);
            return "csharp2cuda_invalid";
        }

        ITypeSymbol elementType;
        if (parameter.Type is IArrayTypeSymbol { Rank: 1 } array)
        {
            elementType = ResolveType(array.ElementType)!;
        }
        else if (ResolveType(parameter.Type) is INamedTypeSymbol named &&
            plan.IsSpanType(named, out _))
        {
            elementType = ResolveType(named.TypeArguments[0])!;
        }
        else
        {
            ReportUnsupported(argument.Syntax);
            return "csharp2cuda_invalid";
        }

        var readOnly = !plan.IsViewParameterWritable(parameter);
        var elementName = FormatType(elementType, false, argument.Syntax);
        var viewName = readOnly
            ? "csharp2cuda_readonly_array_view"
            : "csharp2cuda_array_view";
        if (elements.IsEmpty)
            return $"{viewName}<{elementName}>(nullptr, 0, false)";
        if (elements.Length > CudaEmissionPlan.MaximumFixedLocalElementCount)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.FixedLocalStorageLimit,
                argument.Syntax.GetLocation(),
                parameter.Name,
                elements.Length,
                CudaEmissionPlan.MaximumFixedLocalElementCount));
            return "csharp2cuda_invalid";
        }

        var initializers = ImmutableArray.CreateBuilder<CudaValueIr>(elements.Length);
        var elementSlots = new List<OperandSlot>(elements.Length);
        foreach (var element in elements)
            AddOperand(elementSlots, element, ref prefix);
        foreach (ref var elementSlot in CollectionsMarshal.AsSpan(elementSlots))
            initializers.Add(elementSlot.Value);
        var storageName = NewTemporaryName() + "_params";
        prefix.Add(new CudaFixedArrayDeclarationStatementIr(
            elementName,
            storageName,
            elements.Length,
            readOnly,
            initializers.MoveToImmutable(),
            argument.Syntax.GetLocation()));
        return $"{viewName}<{elementName}>({storageName}, {elements.Length}, false)";
    }

    private string CreateNullView(IParameterSymbol parameter, Location location)
    {
        var elementType = parameter.Type switch
        {
            IArrayTypeSymbol { Rank: 1 } array => array.ElementType,
            INamedTypeSymbol named when plan.IsSpanType(named, out _) => named.TypeArguments[0],
            _ => null
        };
        if (elementType is null)
            return "csharp2cuda_invalid";
        var viewName = plan.IsViewParameterWritable(parameter)
            ? "csharp2cuda_array_view"
            : "csharp2cuda_readonly_array_view";
        return $"{viewName}<{FormatType(elementType, false, location)}>(nullptr, 0, true)";
    }

    private static bool IsNullConstant(IOperation operation) =>
        operation.ConstantValue is { HasValue: true, Value: null } ||
        operation is IConversionOperation conversion && IsNullConstant(conversion.Operand);

    // C++ cannot pass a pointer to const to a parameter that is a plain pointer.
    private void RejectReadOnlyArgument(IOperation operation, IParameterSymbol parameter)
    {
        if (parameter.Type is not IPointerTypeSymbol || !IsReadOnlyPointerExpression(operation) ||
            plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName))
        {
            return;
        }

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ReadOnlyArgument,
            operation.Syntax.GetLocation(),
            operation.Syntax.ToString(),
            parameter.Name));
    }

    private string LowerCallArgument(
        IOperation operation,
        IParameterSymbol parameter,
        ref PrefixBuffer prefix)
    {
        RejectScopedAtomicRefArgument(operation, parameter);
        if (parameter.RefKind == RefKind.None)
        {
            RejectReadOnlyArgument(operation, parameter);
            return Materialize(LowerOperation(operation), ref prefix).Code;
        }

        var parameterField = TryGetParameterField(operation);
        if (parameterField is not null && parameter.RefKind is RefKind.Ref or RefKind.Out)
        {
            ReportParameterWrite(operation);
            return "nullptr";
        }

        if (parameter.RefKind is RefKind.Ref or RefKind.Out &&
            FindConstantMemoryField(operation) is { } constantMemoryField)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                operation.Syntax.GetLocation(),
                constantMemoryField.Name));
            return "nullptr";
        }
        if (parameter.RefKind is RefKind.Ref or RefKind.Out &&
            FindParameterArrayField(operation) is { } arrayField)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ConstantWrite,
                operation.Syntax.GetLocation(),
                arrayField.Name));
            return "nullptr";
        }

        // A baked parameter has no storage: an in argument takes a temporary, as any other value does.
        // An in argument of a misaligned member is a copy where the callee cannot tell; elsewhere it is refused.
        if (parameterField?.BakedLiteral is null &&
            (IsVariable(operation) || IsFieldOfFreshValue(operation)) &&
            !(parameter.RefKind == RefKind.In && IsMisaligned(operation) &&
                parameter.ContainingSymbol is IMethodSymbol callee && CopyKeepsValue(operation, callee)))
            return PinAddress(LowerPlace(operation), ref prefix);

        if (parameter.RefKind != RefKind.In)
        {
            ReportUnsupported(operation.Syntax);
            return "nullptr";
        }

        var value = Materialize(LowerOperation(operation), ref prefix);
        return AddressOfCopy(value, parameter.Type, ref prefix, operation.Syntax.GetLocation());
    }

    private bool TryLowerBuiltInCall(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallKind kind,
        bool preserveReference,
        [NotNullWhen(true)] out CudaExpressionIr? result)
    {
        result = kind switch
        {
            CudaCallKind.CompareTo => LowerCompareTo(invocation),
            CudaCallKind.SizeOf => LowerUnsafeSizeOf(invocation, targetMethod),
            CudaCallKind.UnsafeAdd => LowerUnsafeAdd(invocation, preserveReference),
            CudaCallKind.UnsafeAreSame => LowerUnsafePointerComparison(invocation, orderedComparison: false),
            CudaCallKind.UnsafeIsAddressLessThan => LowerUnsafePointerComparison(invocation, orderedComparison: true),
            CudaCallKind.UnsafeByteOffset => LowerUnsafeByteOffset(invocation),
            _ => null
        };
        return result is not null;
    }

    private CudaExpressionIr LowerCompareTo(IInvocationOperation invocation)
    {
        if (invocation.Instance is null || invocation.Arguments.Length != 1)
            return UnsupportedExpression(invocation);
        var left = Materialize(LowerOperation(invocation.Instance), out var leftPrefix);
        var right = Materialize(LowerOperation(invocation.Arguments[0].Value), out var rightPrefix);
        var type = EffectiveType(invocation.Instance.Type);
        var code = type switch
        {
            SpecialType.System_SByte or SpecialType.System_Byte or
                SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char =>
                $"((int)({left.Code}) - (int)({right.Code}))",
            SpecialType.System_Single or SpecialType.System_Double =>
                $"(({left.Code}) < ({right.Code}) ? -1 : (({left.Code}) > ({right.Code}) ? 1 : (({left.Code}) == ({right.Code}) ? 0 : (isnan({left.Code}) ? (isnan({right.Code}) ? 0 : -1) : 1))))",
            _ => $"((int)(({left.Code}) > ({right.Code})) - (int)(({left.Code}) < ({right.Code})))"
        };
        return new CudaExpressionIr(
            ConcatPrefix(leftPrefix, rightPrefix),
            new CudaValueIr(
                code,
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerUnsafeSizeOf(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var type = ResolveType(targetMethod.TypeArguments[0]);
        if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
            return UnsupportedExpression(invocation);
        return ValueExpression(new CudaValueIr(
            $"((int)sizeof({FormatType(type, false, invocation.Syntax)}))",
            invocation.Type,
            CudaEffectIr.None,
            true,
            invocation.Syntax));
    }

    private CudaExpressionIr LowerUnsafeAdd(IInvocationOperation invocation, bool preserveReference)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        PrefixBuffer prefix = default;
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? source = null;
        CudaValueIr? offset = null;
        foreach (var argument in ordered)
        {
            if (argument.Parameter?.Ordinal == 0)
                source = Materialize(LowerReferenceOperation(argument.Value), ref prefix);
            else if (argument.Parameter?.Ordinal == 1)
                offset = Materialize(LowerOperation(argument.Value), ref prefix);
        }
        if (source is null || offset is null)
            return UnsupportedExpression(invocation);
        var pointerCode = $"(({source.Code}) + ({offset.Code}))";
        if (preserveReference)
        {
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    pointerCode,
                    source.Type,
                    CudaEffectIr.Read,
                    false,
                    invocation.Syntax)
                {
                    PointsToReadOnly = source.PointsToReadOnly
                });
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"*({pointerCode})",
                invocation.Type,
                CudaEffectIr.Read,
                false,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerUnsafePointerComparison(IInvocationOperation invocation, bool orderedComparison)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        PrefixBuffer prefix = default;
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? left = null;
        CudaValueIr? right = null;
        foreach (var argument in ordered)
        {
            var lowered = Materialize(LowerReferenceOperation(argument.Value), ref prefix);
            if (argument.Parameter?.Ordinal == 0)
                left = lowered;
            else if (argument.Parameter?.Ordinal == 1)
                right = lowered;
        }
        if (left is null || right is null)
            return UnsupportedExpression(invocation);
        var op = orderedComparison ? "<" : "==";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"(({left.Code}) {op} ({right.Code}))",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerUnsafeByteOffset(IInvocationOperation invocation)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        PrefixBuffer prefix = default;
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? origin = null;
        CudaValueIr? target = null;
        foreach (var argument in ordered)
        {
            var lowered = Materialize(LowerReferenceOperation(argument.Value), ref prefix);
            if (argument.Parameter?.Ordinal == 0)
                origin = lowered;
            else if (argument.Parameter?.Ordinal == 1)
                target = lowered;
        }
        if (origin is null || target is null)
            return UnsupportedExpression(invocation);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"((long long)((const char*)({target.Code}) - (const char*)({origin.Code})))",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerStructObjectCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        IMethodSymbol constructor)
    {
        if (TryLowerConstevalObjectCreation(creation, structure, out var constevalCreation))
            return constevalCreation;
        if (TryLowerFunctionsObjectCreation(creation, structure, out var functionsCreation))
            return functionsCreation;
        if (TryLowerFunctionsValueCtor(creation, structure, out var functionsValueCtor))
            return functionsValueCtor;
        var isRecordConstructor = !constructor.IsImplicitlyDeclared &&
            CudaEmissionPlan.IsGeneratedRecordMember(constructor);
        if (isRecordConstructor &&
            !CudaEmissionPlan.HasRecordInitializers(constructor) &&
            plan.TryGetStruct(structure, out var recordPlan))
        {
            return LowerInitializedCreation(
                creation,
                structure,
                LowerPositionalRecordCreation(
                    creation.Arguments,
                    creation.Syntax,
                    structure,
                    constructor,
                    recordPlan));
        }
        if (constructor.IsImplicitlyDeclared && creation.Arguments.IsEmpty)
        {
            var typeName = FormatType(structure, false, creation.Syntax);
            if (creation.Initializer is { Initializers.IsEmpty: false } initializer)
                return LowerObjectInitializer(structure, typeName, initializer);
            return ValueExpression(new CudaValueIr(
                $"{typeName}{{}}",
                structure,
                CudaEffectIr.None,
                false,
                creation.Syntax));
        }

        if (!TryGetUserDefinedCall(constructor, out var target, out var call))
            return UnsupportedExpression(creation);
        if (creation.Initializer is not null && !structure.IsRecord)
            return UnsupportedExpression(creation);

        return LowerInitializedCreation(
            creation,
            structure,
            LowerConstructorCall(creation.Arguments, creation.Syntax, structure, target, call));
    }

    private CudaExpressionIr LowerObjectCreation(IObjectCreationOperation creation)
    {
        if (!plan.IsArrayViewType(creation.Type))
        {
            if (creation.Type is INamedTypeSymbol functionsClass &&
                CudaFunctionsMetadata.IsFunctionsClassType(functionsClass) &&
                TryLowerFunctionsObjectCreation(creation, functionsClass, out var functionsClassCreation))
            {
                return functionsClassCreation;
            }
            if (creation.Type?.IsReferenceType == true)
                return ManagedAllocationExpression(creation);
            if (creation.Type is INamedTypeSymbol structure &&
                creation.Constructor is { } constructor)
            {
                return LowerStructObjectCreation(creation, structure, constructor);
            }
            return UnsupportedExpression(creation);
        }
        if (
            creation.Type is not INamedTypeSymbol named ||
            !plan.IsSpanType(named, out var readOnly) ||
            creation.Arguments.Length != 2)
        {
            return UnsupportedExpression(creation);
        }

        PrefixBuffer prefix = default;
        var spanArguments = AddArgumentsByParameter(creation.Arguments, ref prefix);
        var address = spanArguments[0].Value;
        var length = spanArguments[1].Value;
        var elementName = FormatType(
            named.TypeArguments[0],
            false,
            creation.Syntax);
        var viewName = readOnly
            ? "csharp2cuda_readonly_array_view"
            : "csharp2cuda_array_view";
        // The cast below would drop const, so what may only be read becomes a read-only view or none.
#pragma warning disable HLQ005 // Exactly one parameter has this ordinal; First would silently accept duplicates.
        var pointer = creation.Arguments.Single(static item => item.Parameter?.Ordinal == 0).Value;
#pragma warning restore HLQ005
        var overReadOnly = address.PointsToReadOnly || IsReadOnlyPointerExpression(pointer, throughCasts: true);
        if (overReadOnly && !readOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                pointer.Syntax.GetLocation(),
                pointer.Syntax.ToString()));
        }
        // C# takes the address as void*; the view takes a pointer to its element.
        var elementPointer = overReadOnly ? $"const {elementName}*" : $"{elementName}*";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{viewName}<{elementName}>(({elementPointer})({address.Code}), {length.Code})",
                creation.Type,
                CudaEffectIr.None,
                false,
                creation.Syntax)
            {
                ViewMutability = readOnly
                    ? CudaViewMutability.ReadOnly
                    : CudaViewMutability.Writable
            });
    }

    // The members are assigned to a new value, one after the other, in the order written.
    private CudaExpressionIr LowerObjectInitializer(
        INamedTypeSymbol structure,
        string typeName,
        IObjectOrCollectionInitializerOperation initializer)
    {
        var location = initializer.Syntax.GetLocation();
        PrefixBuffer prefix = default;
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            typeName,
            name,
            new CudaValueIr("{}", structure, CudaEffectIr.None, true, location),
            false,
            location));
        return LowerMemberInitializers(structure, name, initializer, ref prefix);
    }

    // The initializer after a record's constructor call assigns to the constructed value.
    private CudaExpressionIr LowerInitializedCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        CudaExpressionIr constructed)
    {
        if (creation.Initializer is not { Initializers.IsEmpty: false } initializer)
            return constructed;
        PrefixBuffer prefix = default;
        prefix.AddRange(constructed.Prefix);
        var value = constructed.Value;
        var name = value.IsSimple && value.Effects == CudaEffectIr.None
            ? value.Code
            : DeclareTemporary(FormatType(structure, false, value.Location), value, ref prefix).Code;
        return LowerMemberInitializers(structure, name, initializer, ref prefix);
    }

    // with copies the value, then assigns the members to the copy.
    private CudaExpressionIr LowerWith(IWithOperation with)
    {
        if (ResolveType(with.Type) is not INamedTypeSymbol structure ||
            !plan.TryGetStruct(structure, out var record) ||
            !record.IsRecord ||
            with.Initializer is not { } initializer)
        {
            return UnsupportedExpression(with);
        }
        PrefixBuffer prefix = default;
        var operand = LowerOperation(with.Operand);
        prefix.AddRange(operand.Prefix);
        var copy = DeclareTemporary(
            FormatType(structure, false, with.Operand.Syntax),
            operand.Value,
            ref prefix);
        return LowerMemberInitializers(structure, copy.Code, initializer, ref prefix);
    }

    private CudaExpressionIr LowerMemberInitializers(
        INamedTypeSymbol structure,
        string name,
        IObjectOrCollectionInitializerOperation initializer,
        ref PrefixBuffer prefix)
    {
        var location = initializer.Syntax.GetLocation();
        var enclosing = initializedObject;
        initializedObject = name;
        foreach (var member in initializer.Initializers)
        {
            // I = { V = a } assigns the members of the struct that the field already holds.
            if (member is IMemberInitializerOperation
                {
                    InitializedMember: IFieldReferenceOperation { Type: INamedTypeSymbol { IsValueType: true } } field
                } nested)
            {
                LowerNestedInitializer(field, nested.Initializer, ref prefix);
                continue;
            }
            var assigned = LowerOperation(member);
            prefix.AddRange(assigned.Prefix);
            prefix.Add(new CudaExpressionStatementIr(
                ValueExpression(assigned.Value),
                member.Syntax.GetLocation()));
        }
        initializedObject = enclosing;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(name, structure, CudaEffectIr.None, true, location));
    }

    private void LowerNestedInitializer(
        IFieldReferenceOperation field,
        IObjectOrCollectionInitializerOperation initializer,
        ref PrefixBuffer prefix)
    {
        var place = LowerPlace(field);
        var target = MaterializeTarget(place, ref prefix);
        LowerMemberInitializers((INamedTypeSymbol)ResolveType(field.Type)!, target, initializer, ref prefix);
    }

    private string?[] LowerConstructorArguments(
        ImmutableArray<IArgumentOperation> creationArguments,
        IMethodSymbol target,
        ref PrefixBuffer prefix)
    {
        var arguments = new string?[target.Parameters.Length];
        if (creationArguments.IsEmpty)
            return arguments;
        var ordered = OrderArgumentsBySource(creationArguments);
        if (ordered.Length == 1 || !CanAnyLaterExplicitArgumentWrite(ordered))
        {
            foreach (var argument in ordered)
            {
                // Only a value passed through __arglist has no parameter.
                if (argument.Parameter is null)
                {
                    ReportArgList(argument.Syntax);
                    continue;
                }
                var ordinal = argument.Parameter.Ordinal;
                var parameter = target.Parameters[ordinal];
                RejectScopedAtomicRefArgument(argument.Value, parameter);
                if (parameter.RefKind == RefKind.None)
                {
                    RejectReadOnlyArgument(argument.Value, parameter);
                    arguments[ordinal] = Materialize(LowerOperation(argument.Value), ref prefix).Code;
                }
                else
                {
                    arguments[ordinal] = LowerCallArgument(argument.Value, parameter, ref prefix);
                }
            }
            return arguments;
        }
        var slots = new List<OperandSlot>(ordered.Length);
        var ordinals = new List<int>(ordered.Length);
        foreach (var argument in ordered)
        {
            // Only a value passed through __arglist has no parameter.
            if (argument.Parameter is null)
            {
                ReportArgList(argument.Syntax);
                continue;
            }
            AddArgumentOperand(slots, argument.Value, target.Parameters[argument.Parameter.Ordinal], ref prefix);
            ordinals.Add(argument.Parameter.Ordinal);
        }
        for (var slotIndex = 0; slotIndex < slots.Count; slotIndex++)
            arguments[ordinals[slotIndex]] = slots[slotIndex].Code;
        return arguments;
    }

    private CudaExpressionIr LowerPositionalRecordCreation(
        ImmutableArray<IArgumentOperation> creationArguments,
        SyntaxNode syntax,
        INamedTypeSymbol structure,
        IMethodSymbol constructor,
        CudaStructPlan recordPlan)
    {
        PrefixBuffer recordPrefix = default;
        var recordArguments = new CudaValueIr?[constructor.Parameters.Length];
        var ordered = OrderArgumentsBySource(creationArguments);
        if (ordered.Length <= 1 || !CanAnyLaterExplicitArgumentWrite(ordered))
        {
            foreach (var argument in ordered)
            {
                if (argument.Parameter is null)
                    continue;
                recordArguments[argument.Parameter.Ordinal] = Materialize(LowerOperation(argument.Value), ref recordPrefix);
            }
        }
        else
        {
            var recordSlots = new List<OperandSlot>(ordered.Length);
            var recordOrdinals = new List<int>(ordered.Length);
            foreach (var argument in ordered)
            {
                if (argument.Parameter is null)
                    continue;
                AddOperand(recordSlots, argument.Value, ref recordPrefix);
                recordOrdinals.Add(argument.Parameter.Ordinal);
            }
            for (var slotIndex = 0; slotIndex < recordSlots.Count; slotIndex++)
                recordArguments[recordOrdinals[slotIndex]] = recordSlots[slotIndex].Value;
        }
        var location = syntax.GetLocation();
        var recordType = FormatType(
            structure,
            false,
            location);
        var recordName = NewTemporaryName();
        recordPrefix.Add(new CudaVariableDeclarationStatementIr(
            recordType,
            recordName,
            new CudaValueIr(
                "{}",
                structure,
                CudaEffectIr.None,
                true,
                location),
            false,
            location));
        var components = CudaEmissionPlan.GetRecordComponents(structure);
        if (components.Length != recordArguments.Length)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(location);
        }
        for (var index = 0; index < recordArguments.Length; index++)
        {
            // The record declares this parameter's member, so the value goes nowhere. It is still evaluated.
            if (!IsGeneratedComponent(recordPlan, components[index]))
            {
                if (recordArguments[index] is { IsSimple: false, Type: { } unusedType } unused)
                    DeclareTemporary(TemporaryTypeName(unusedType, unused), unused, ref recordPrefix);
                continue;
            }
            var argument = recordArguments[index] ?? new CudaValueIr(
                "csharp2cuda_invalid",
                constructor.Parameters[index].Type,
                CudaEffectIr.None,
                true,
                location);
            recordPrefix.Add(CreateAssignmentStatement(
                $"({recordName}).{GetIdentifierCached(components[index])}",
                argument,
                location));
        }
        return new CudaExpressionIr(
            recordPrefix.ToImmutable(),
            new CudaValueIr(
                recordName,
                structure,
                CudaEffectIr.None,
                true,
                location));
    }

    private CudaExpressionIr LowerSliceView(IInvocationOperation invocation)
    {
        if (invocation.Instance is null)
            return UnsupportedExpression(invocation);

        PrefixBuffer prefix = default;
        var instance = Materialize(LowerOperation(invocation.Instance), ref prefix);
        var argumentSlots = AddArgumentsByParameter(invocation.Arguments, ref prefix);
        var arguments = argumentSlots.Length == 0 ? [] : new string[argumentSlots.Length];
        for (var index = 0; index < argumentSlots.Length; index++)
            arguments[index] = argumentSlots[index].Value.Code;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({instance.Code}).slice({string.Join(", ", arguments)})",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax)
            {
                ViewMutability = instance.ViewMutability
            });
    }

    private CudaExpressionIr LowerAsSpanView(IInvocationOperation invocation)
    {
        PrefixBuffer prefix = default;
        CudaValueIr? receiver = null;
        if (invocation.TargetMethod.ReducedFrom is not null)
        {
            if (invocation.Instance is null)
                return UnsupportedExpression(invocation);
            receiver = Materialize(LowerOperation(invocation.Instance), ref prefix);
        }
        var argumentSlots = AddArgumentsByParameter(invocation.Arguments, ref prefix, skipDefaultArguments: true);
        var offset = receiver is null ? 0 : 1;
        var totalCount = argumentSlots.Length + offset;
        if (totalCount is < 1 or > 3)
            return UnsupportedExpression(invocation);

        var source = receiver ?? argumentSlots[0].Value;
        var code = $"({source.Code}).as_span()";
        if (totalCount > 1)
        {
            var firstArg = receiver is null ? argumentSlots[1].Value : argumentSlots[0].Value;
            code = totalCount == 2
                ? $"{code}.slice({firstArg.Code})"
                : $"{code}.slice({firstArg.Code}, {(receiver is null ? argumentSlots[2].Value : argumentSlots[1].Value).Code})";
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax)
            {
                ViewMutability = source.ViewMutability == CudaViewMutability.ReadOnly
                    ? CudaViewMutability.ReadOnly
                    : CudaViewMutability.Writable
            });
    }

    private CudaExpressionIr LowerViewOperation(
        IInvocationOperation invocation,
        CudaCallPlan call)
    {
        if (invocation.Instance is null)
            return UnsupportedExpression(invocation);
        PrefixBuffer prefix = default;
        var instance = Materialize(LowerOperation(invocation.Instance), ref prefix);
        if (call.Kind is (CudaCallKind.ClearView or CudaCallKind.FillView) &&
            instance.ViewMutability == CudaViewMutability.ReadOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                invocation.Syntax.GetLocation(),
                invocation.TargetMethod.Name));
        }
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        var arguments = ordered.Length == 0 ? [] : new string[ordered.Length];
        for (var index = 0; index < ordered.Length; index++)
            arguments[index] = Materialize(LowerOperation(ordered[index].Value), ref prefix).Code;
        var effects = call.Kind is CudaCallKind.ClearView or CudaCallKind.FillView or
            CudaCallKind.CopyView or CudaCallKind.TryCopyView
            ? CudaEffectIr.Read | CudaEffectIr.Write
            : CudaEffectIr.Read;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({instance.Code}).{call.Name}({string.Join(", ", arguments)})",
                invocation.Type,
                effects,
                false,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerConversion(IConversionOperation conversion)
    {
        if (!conversion.IsChecked &&
            conversion.OperatorMethod is null &&
            conversion.Operand.Type is { } sourceType &&
            conversion.Type is { } targetType &&
            IsArithmetic(sourceType.SpecialType) &&
            IsArithmetic(targetType.SpecialType))
        {
            return LowerArithmeticConversion(conversion, sourceType.SpecialType, targetType, targetType.SpecialType);
        }
        if (conversion.Operand.Type is { SpecialType: SpecialType.None } &&
            conversion.Type is { SpecialType: SpecialType.None } &&
            conversion.GetConversion().IsInlineArray)
        {
            var location = conversion.Syntax.GetLocation();
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InlineArraySpanConversion,
                location,
                conversion.Operand.Syntax.ToString()));
            return InvalidExpression(location);
        }
        if (conversion.IsChecked)
        {
            ReportUnsupported(conversion.Syntax);
            return InvalidExpression(conversion.Syntax);
        }
        if (TryLowerFunctionsConversion(conversion, out var functionsConversion))
            return functionsConversion;
        if (conversion.OperatorMethod is not null &&
            TryGetUserDefinedCall(conversion.OperatorMethod, out var conversionTarget, out var conversionCall))
        {
            return LowerUserDefinedCall(
                conversionTarget,
                conversionCall,
                conversion.Operand,
                conversion.Type,
                conversion.Syntax.GetLocation());
        }
        if (conversion.Type is IArrayTypeSymbol { Rank: 1 } nullArray && IsNullConstant(conversion.Operand))
            return LowerNullArrayConversion(conversion, nullArray);
        return LowerGeneralConversion(conversion);
    }

    private CudaExpressionIr LowerGeneralConversion(IConversionOperation conversion)
    {
        var operand = LowerOperation(conversion.Operand);
        // `this = default` wraps the default of the struct in a conversion to the same type that is not an identity one.
        if (conversion.Conversion.IsIdentity ||
            conversion.Operand.Kind == OperationKind.DefaultValue &&
            SymbolEqualityComparer.Default.Equals(conversion.Operand.Type, conversion.Type))
        {
            return ReferenceEquals(operand.Value.Type, conversion.Type)
                ? operand
                : operand with
                {
                    Value = operand.Value with { Type = conversion.Type }
                };
        }

        if (conversion.Operand.Type is INamedTypeSymbol sourceTuple &&
            conversion.Type is INamedTypeSymbol targetTuple &&
            CudaEmissionPlan.IsTupleType(sourceTuple) &&
            CudaEmissionPlan.IsTupleType(targetTuple))
        {
            return LowerTupleConversion(
                conversion,
                operand,
                sourceTuple,
                targetTuple);
        }

        if (conversion.Operand.Type is { SpecialType: SpecialType.None } &&
            conversion.Type is { SpecialType: SpecialType.None } &&
            plan.IsArrayViewType(conversion.Operand.Type) &&
            plan.IsArrayViewType(conversion.Type))
        {
            return LowerArrayViewConversion(conversion, operand);
        }

        if (conversion.Operand.Type?.IsValueType == true &&
                conversion.Type?.IsReferenceType == true ||
            conversion.Operand.Type?.IsReferenceType == true &&
                conversion.Type?.IsValueType == true)
        {
            return ManagedAllocationExpression(conversion);
        }

        if (IsConstantThatRunTimeConversionChanges(conversion))
        {
            var typeName = FormatType(conversion.Type!, false, conversion.Syntax);
            return ValueExpression(new CudaValueIr(
                $"(({typeName})({FormatConstant(conversion.ConstantValue.Value, conversion.Type)}))",
                conversion.Type,
                CudaEffectIr.None,
                false,
                conversion.Syntax));
        }

        if (operand.Value.Type?.SpecialType == SpecialType.System_IntPtr &&
            conversion.Type?.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64)
        {
            var castName = conversion.Type.SpecialType == SpecialType.System_Int64
                ? "long long"
                : "unsigned long long";
            return new CudaExpressionIr(
                operand.Prefix,
                new CudaValueIr(
                    $"(({castName})({operand.Value.Code}))",
                    conversion.Type,
                    operand.Value.Effects,
                    false,
                    conversion.Syntax));
        }
        var value = Materialize(operand, out var prefix);
        string code;
        if (conversion.Type is null || !TryPlanConversion(conversion, out var conversionHelper))
        {
            ReportUnsupported(conversion.Syntax);
            code = value.Code;
        }
        else
        {
            code = ConversionCode(conversionHelper, conversion.Type, value.Code, conversion.Syntax);
        }
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                conversion.Type,
                CudaEffectIr.None,
                false,
                conversion.Syntax));
    }

    private CudaExpressionIr LowerArithmeticConversion(
        IConversionOperation conversion,
        SpecialType sourceSpecial,
        ITypeSymbol targetType,
        SpecialType targetSpecial)
    {
        var operand = LowerOperation(conversion.Operand);
        if (sourceSpecial == targetSpecial &&
            (conversion.Conversion.IsIdentity || conversion.Operand.Kind == OperationKind.DefaultValue))
        {
            return ReferenceEquals(operand.Value.Type, targetType)
                ? operand
                : operand with { Value = operand.Value with { Type = targetType } };
        }
        if (sourceSpecial is SpecialType.System_Single or SpecialType.System_Double &&
            IsIntegral(targetSpecial) &&
            IsConstantThatRunTimeConversionChanges(conversion))
        {
            var typeName = TryFormatPrimitiveSpecialType(targetSpecial)!;
            return ValueExpression(new CudaValueIr(
                $"(({typeName})({FormatConstant(conversion.ConstantValue.Value, targetType)}))",
                targetType,
                CudaEffectIr.None,
                false,
                conversion.Syntax));
        }
        var value = Materialize(operand, out var prefix);
        var helper = GetArithmeticConversionHelper(sourceSpecial, targetSpecial);
        var code = helper is not null
            ? $"{helper}({value.Code})"
            : $"(({TryFormatPrimitiveSpecialType(targetSpecial)!})({value.Code}))";
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                targetType,
                CudaEffectIr.None,
                false,
                conversion.Syntax));
    }

    private CudaExpressionIr LowerNullArrayConversion(IConversionOperation conversion, IArrayTypeSymbol nullArray)
    {
        plan.RequireArrayViews();
        var element = FormatType(nullArray.ElementType, false, conversion.Syntax);
        return ValueExpression(new CudaValueIr(
            $"csharp2cuda_array_view<{element}>(nullptr, 0, true)",
            conversion.Type,
            CudaEffectIr.None,
            false,
            conversion.Syntax)
        {
            ViewMutability = CudaViewMutability.Writable
        });
    }

    private CudaExpressionIr LowerArrayViewConversion(IConversionOperation conversion, CudaExpressionIr operand)
    {
        var sourceElement = GetViewElementType(conversion.Operand.Type);
        var targetElement = GetViewElementType(conversion.Type);
        if (sourceElement is null || targetElement is null ||
            !SymbolEqualityComparer.Default.Equals(sourceElement, targetElement))
        {
            ReportUnsupported(conversion.Syntax);
            return InvalidExpression(conversion.Syntax);
        }

        var targetReadOnly = conversion.Type is INamedTypeSymbol targetView &&
            plan.IsSpanType(targetView, out var readOnly) && readOnly;
        if (!targetReadOnly && operand.Value.ViewMutability == CudaViewMutability.ReadOnly)
        {
            var location = conversion.Syntax.GetLocation();
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                location,
                conversion.Syntax.ToString()));
            return InvalidExpression(location);
        }
        return operand with
        {
            Value = operand.Value with
            {
                Type = conversion.Type,
                ViewMutability = targetReadOnly
                    ? CudaViewMutability.ReadOnly
                    : operand.Value.ViewMutability
            }
        };
    }

    // The C# compiler folds an unchecked constant that is out of the target's range, or NaN, to 0.
    // The run-time conversion saturates instead, so the compiler's value is emitted.
    private bool IsConstantThatRunTimeConversionChanges(IConversionOperation conversion)
    {
        if (conversion is not
            {
                ConstantValue: { HasValue: true, Value: { } folded },
                Operand.ConstantValue: { HasValue: true, Value: var source }
            } ||
            source is not (float or double) ||
            !IsIntegral(EffectiveType(conversion.Type)))
        {
            return false;
        }
        var number = folded is char character
            ? character
            : Convert.ToDouble(folded, CultureInfo.InvariantCulture);
        return number != Math.Truncate(Convert.ToDouble(source, CultureInfo.InvariantCulture));
    }

    private CudaExpressionIr LowerTupleConversion(
        IConversionOperation conversion,
        CudaExpressionIr operand,
        INamedTypeSymbol sourceTuple,
        INamedTypeSymbol targetTuple)
    {
        if (sourceTuple.TupleElements.Length != targetTuple.TupleElements.Length)
            return UnsupportedExpression(conversion);

        var location = conversion.Syntax.GetLocation();
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var source = Materialize(operand, prefix);
        var convertedElements = new string[sourceTuple.TupleElements.Length];
        for (var index = 0; index < convertedElements.Length; index++)
        {
            var converted = LowerValueConversion(
                new CudaValueIr(
                    $"({source.Code}).item{index + 1}",
                    sourceTuple.TupleElements[index].Type,
                    CudaEffectIr.Read,
                    false,
                    location),
                sourceTuple.TupleElements[index].Type,
                targetTuple.TupleElements[index].Type,
                prefix,
                location);
            if (converted is null)
            {
                ReportUnsupported(conversion.Syntax);
                return InvalidExpression(location);
            }
            convertedElements[index] = MaterializeValue(converted, prefix).Code;
        }

        var targetName = FormatType(targetTuple, false, location);
        return new CudaExpressionIr(
            FinishBuilder(prefix),
            new CudaValueIr(
                $"{targetName}{{{string.Join(", ", convertedElements)}}}",
                targetTuple,
                CudaEffectIr.None,
                false,
                location));
    }

    // The conversion of a value that is already lowered, with the helpers and operator calls of a conversion that is
    // written. Null: there is no translation.
    private CudaValueIr? LowerValueConversion(
        CudaValueIr value,
        ITypeSymbol sourceType,
        ITypeSymbol targetType,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        if (SymbolEqualityComparer.Default.Equals(sourceType, targetType))
            return value with { Type = targetType };
        var classified = ((CSharpCompilation)semanticModel.Compilation)
            .ClassifyConversion(sourceType, targetType);
        if (classified.IsIdentity)
            return value with { Type = targetType };

        if (sourceType is INamedTypeSymbol sourceTuple &&
            targetType is INamedTypeSymbol targetTuple &&
            CudaEmissionPlan.IsTupleType(sourceTuple) &&
            CudaEmissionPlan.IsTupleType(targetTuple) &&
            sourceTuple.TupleElements.Length == targetTuple.TupleElements.Length)
        {
            var elements = new string[sourceTuple.TupleElements.Length];
            for (var index = 0; index < elements.Length; index++)
            {
                var element = LowerValueConversion(
                    value with
                    {
                        Code = $"({value.Code}).item{index + 1}",
                        Type = sourceTuple.TupleElements[index].Type,
                        IsSimple = false
                    },
                    sourceTuple.TupleElements[index].Type,
                    targetTuple.TupleElements[index].Type,
                    prefix,
                    location);
                if (element is null)
                    return null;
                elements[index] = element.Code;
            }
            return new CudaValueIr(
                $"{FormatType(targetTuple, false, location)}{{{string.Join(", ", elements)}}}",
                targetTuple,
                CudaEffectIr.None,
                false,
                location);
        }

        if (plan.IsArrayViewType(sourceType) && plan.IsArrayViewType(targetType))
        {
            var readOnly = targetType is INamedTypeSymbol view &&
                plan.IsSpanType(view, out var readOnlySpan) && readOnlySpan;
            if (!SymbolEqualityComparer.Default.Equals(GetViewElementType(sourceType), GetViewElementType(targetType)) ||
                !readOnly && value.ViewMutability == CudaViewMutability.ReadOnly)
            {
                return null;
            }
            return value with
            {
                Type = targetType,
                ViewMutability = readOnly ? CudaViewMutability.ReadOnly : value.ViewMutability
            };
        }

        // An index type's operators are the translator's own, and are casts.
        if (classified.MethodSymbol is { } method && !plan.IsIndexType(method.ContainingType))
        {
            if (!TryGetUserDefinedCall(method, out var target, out var call) ||
                CarriesStorage(method.Parameters[0].Type) ||
                CarriesStorage(method.ReturnType))
            {
                return null;
            }
            // A built-in conversion can stand before and after the operator.
            var input = LowerValueConversion(value, sourceType, method.Parameters[0].Type, prefix, location);
            if (input is null)
                return null;
            var result = MaterializeValue(CallConversionOperator(target, call, input, prefix, location), prefix);
            return LowerValueConversion(result, method.ReturnType, targetType, prefix, location);
        }
        if (!classified.Exists ||
            !TryPlanConversion(sourceType, targetType, out var helper))
        {
            return null;
        }
        return new CudaValueIr(
            ConversionCode(helper, targetType, value.Code, location),
            targetType,
            CudaEffectIr.None,
            false,
            location);
    }

    // The view and escape analyses follow invocations. A call that C# makes without one must not move a pointer, a
    // view or a ref struct.
    private bool CarriesStorage(ITypeSymbol type) =>
        type is IPointerTypeSymbol || type.IsRefLikeType || plan.IsArrayViewType(type);

    private string ConversionCode(string? helper, ITypeSymbol targetType, string code, Location location)
    {
        if (helper is null)
            return $"(({FormatType(targetType, false, location)})({code}))";
        var converted = $"{helper}({code})";
        var resolvedTarget = ResolveType(targetType) ?? targetType;
        if (resolvedTarget.TypeKind == TypeKind.Enum &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(resolvedTarget, out _))
        {
            RecordFunctionsTypeHeaders(resolvedTarget);
            return $"(({FormatType(resolvedTarget, false, location)})({converted}))";
        }
        return converted;
    }

    private string ConversionCode(string? helper, ITypeSymbol targetType, string code, SyntaxNode locationSyntax)
    {
        if (helper is null)
            return $"(({FormatType(targetType, false, locationSyntax)})({code}))";
        var converted = $"{helper}({code})";
        var resolvedTarget = ResolveType(targetType) ?? targetType;
        if (resolvedTarget.TypeKind == TypeKind.Enum &&
            CudaFunctionsMetadata.TryGetBuiltInTypeName(resolvedTarget, out _))
        {
            RecordFunctionsTypeHeaders(resolvedTarget);
            return $"(({FormatType(resolvedTarget, false, locationSyntax)})({converted}))";
        }
        return converted;
    }

    private CudaValueIr CallConversionOperator(
        IMethodSymbol target,
        CudaCallPlan call,
        CudaValueIr input,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        var parameter = target.Parameters[0];
        var argument = parameter.RefKind == RefKind.None
            ? input.Code
            : AddressOfCopy(MaterializeValue(input, prefix), parameter.Type, prefix, location);
        return new CudaValueIr(FormatCall(call, argument), target.ReturnType, CudaEffectIr.Call, false, location);
    }

    private string AddressOfCopy(
        CudaValueIr value,
        ITypeSymbol type,
        ref PrefixBuffer prefix,
        Location location)
    {
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(type, false, location),
            name,
            value,
            false,
            location));
        return $"&({name})";
    }

    private string AddressOfCopy(
        CudaValueIr value,
        ITypeSymbol type,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(type, false, location),
            name,
            value,
            false,
            location));
        return $"&({name})";
    }

    private CudaExpressionIr LowerBinary(IBinaryOperation binary)
    {
        if (binary.IsChecked)
        {
            ReportUnsupported(binary.Syntax);
            return InvalidExpression(binary.Syntax);
        }
        var kind = binary.OperatorKind;
        if (kind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals &&
            (binary.LeftOperand.Type is null or { SpecialType: SpecialType.None or SpecialType.System_Object } ||
             binary.RightOperand.Type is null or { SpecialType: SpecialType.None or SpecialType.System_Object }) &&
            TryLowerViewNullComparison(binary, out var viewNullComparison))
        {
            return viewNullComparison;
        }
        if (binary.OperatorMethod is { } operatorMethod &&
            TryLowerOperatorMethodBinary(binary, operatorMethod, out var operatorResult))
        {
            return operatorResult;
        }
        if (kind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr)
            return LowerShortCircuit(binary);

        var prefix = LowerBinaryOperands(binary.LeftOperand, binary.RightOperand, out var left, out var right);
        if (!TryPlanBinary(binary, out var helper))
        {
            ReportUnsupported(binary.Syntax);
            return InvalidExpression(binary.Syntax);
        }

        var code = helper is not null
            ? $"{helper}({left.Code}, {right.Code})"
            : $"(({left.Code}) {GetBinaryOperator(kind)} ({right.Code}))";
        var effects = kind is BinaryOperatorKind.Divide or BinaryOperatorKind.Remainder
            ? CudaEffectIr.Trap
            : CudaEffectIr.None;
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                binary.Type,
                effects,
                false,
                binary.Syntax)
            {
                PointsToReadOnly = binary.Type is IPointerTypeSymbol && IsReadOnlyPointerExpression(binary)
            });
    }

    private bool TryLowerOperatorMethodBinary(
        IBinaryOperation binary,
        IMethodSymbol operatorMethod,
        out CudaExpressionIr result)
    {
        if (CudaEmissionPlan.IsGeneratedRecordMember(operatorMethod) &&
            binary.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals)
        {
            result = LowerRecordEquality(
                binary.LeftOperand,
                binary.RightOperand,
                binary.OperatorKind == BinaryOperatorKind.NotEquals,
                binary.Type,
                binary.Syntax.GetLocation());
            return true;
        }
        if (TryLowerFunctionsBuiltInBinary(binary, out result))
            return true;
        if (CudaFunctionsMetadata.IsFunctionsNamedType(operatorMethod.ContainingType))
        {
            result = UnsupportedExpression(binary);
            return true;
        }
        if (TryGetUserDefinedCall(operatorMethod, out var binaryTarget, out var binaryCall))
        {
            result = LowerUserDefinedCall(
                binaryTarget,
                binaryCall,
                binary.LeftOperand,
                binary.RightOperand,
                binary.Type,
                binary.Syntax.GetLocation());
            return true;
        }
        result = null!;
        return false;
    }

    private bool IsInlineArrayMember(IOperation operation)
    {
        while (operation is IConversionOperation { Type: IPointerTypeSymbol } cast)
            operation = cast.Operand;
        return operation is IFieldReferenceOperation reference &&
            GetInstanceFieldInfo(reference.Field).IsInlineArray;
    }

    private bool TryLowerViewNullComparison(
        IBinaryOperation binary,
        out CudaExpressionIr result)
    {
        IOperation? viewOperation = null;
        var left = UnwrapViewReferenceConversion(binary.LeftOperand);
        var right = UnwrapViewReferenceConversion(binary.RightOperand);
        if (plan.IsArrayViewType(left.Type) && IsNullConstant(right))
            viewOperation = left;
        else if (plan.IsArrayViewType(right.Type) && IsNullConstant(left))
            viewOperation = right;
        if (viewOperation is null)
        {
            result = null!;
            return false;
        }
        var view = Materialize(LowerOperation(viewOperation), out var prefix);
        var code = $"({view.Code}).is_null";
        if (binary.OperatorKind == BinaryOperatorKind.NotEquals)
            code = $"!({code})";
        result = new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                binary.Type,
                CudaEffectIr.Read,
                false,
                binary.Syntax));
        return true;
    }

    private IOperation UnwrapViewReferenceConversion(IOperation operation)
    {
        while (operation is IConversionOperation conversion &&
            plan.IsArrayViewType(conversion.Operand.Type))
        {
            operation = conversion.Operand;
        }
        return operation;
    }

    private CudaExpressionIr LowerShortCircuit(IBinaryOperation binary)
    {
        var location = binary.Syntax.GetLocation();
        var left = Materialize(LowerOperation(binary.LeftOperand), out var leftPrefix);
        var resultName = NewTemporaryName();
        var declaration = new CudaVariableDeclarationStatementIr(
            "bool",
            resultName,
            null,
            false,
            location);
        var right = LowerOperation(binary.RightOperand);
        var rightAssignment = CreateAssignmentStatement(resultName, right.Value, location);
        CudaStatementIr rightBranch = right.Prefix.IsEmpty
            ? rightAssignment
            : new CudaStatementGroupIr(AppendPrefix(right.Prefix, rightAssignment), location);
        var fallback = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd ? "false" : "true";
        var fallbackStatement = CreateAssignmentStatement(
            resultName,
            new CudaValueIr(
                fallback,
                binary.Type,
                CudaEffectIr.None,
                true,
                location),
            location);
        var condition = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd
            ? left
            : left with { Code = $"!({left.Code})" };
        var branch = new CudaIfStatementIr(
            ValueExpression(condition),
            rightBranch,
            fallbackStatement,
            location);
        return new CudaExpressionIr(
            AppendPrefix(leftPrefix, declaration, branch),
            new CudaValueIr(
                resultName,
                binary.Type,
                CudaEffectIr.None,
                true,
                location));
    }

    private CudaExpressionIr LowerUnary(IUnaryOperation unary)
    {
        if (unary.IsChecked)
        {
            ReportUnsupported(unary.Syntax);
            return InvalidExpression(unary.Syntax);
        }
        if (unary.OperatorMethod is { } operatorMethod)
        {
            if (TryGetUserDefinedCall(operatorMethod, out var unaryTarget, out var unaryCall))
            {
                return LowerUserDefinedCall(
                    unaryTarget,
                    unaryCall,
                    unary.Operand,
                    unary.Type,
                    unary.Syntax.GetLocation());
            }
            if (TryLowerFunctionsBuiltInUnary(unary, out var functionsUnary))
                return functionsUnary;
        }
        var operand = Materialize(LowerOperation(unary.Operand), out var prefix);
        if (!TryPlanUnary(unary, out var helper))
        {
            ReportUnsupported(unary.Syntax);
            return InvalidExpression(unary.Syntax);
        }
        var code = helper is not null
            ? $"{helper}({operand.Code})"
            : $"({GetUnaryOperator(unary.OperatorKind)}({operand.Code}))";
        return new CudaExpressionIr(
            prefix,
            new CudaValueIr(
                code,
                unary.Type,
                CudaEffectIr.None,
                false,
                unary.Syntax));
    }

    private CudaExpressionIr LowerSimpleAssignment(ISimpleAssignmentOperation assignment)
    {
        var targetOp = assignment.Target;
        var targetKind = targetOp.Kind;
        if (targetKind == OperationKind.LocalReference)
        {
            var local = ((ILocalReferenceOperation)targetOp).Local;
            if (assignment.IsRef && local.RefKind != RefKind.None)
            {
                var reference = LowerReferenceOperation(assignment.Value);
                var name = GetIdentifierCached(local);
                return new CudaExpressionIr(
                    reference.Prefix,
                    new CudaValueIr(
                        $"*({name} = {reference.Value.Code})",
                        assignment.Type,
                        CudaEffectIr.Write,
                        false,
                        assignment.Syntax));
            }
            if (!assignment.IsRef &&
                local.RefKind == RefKind.None &&
                !hasCaptures &&
                assignment.Type is not IPointerTypeSymbol &&
                targetOp.Type is { SpecialType: not SpecialType.None } &&
                TryFormatPrimitivePointerType(local.Type, false) is { } pointerTypeName)
            {
                return LowerSimplePrimitiveLocalAssignment(assignment, targetOp, local, pointerTypeName);
            }
        }
        if (targetKind == OperationKind.Discard)
            return LowerOperation(assignment.Value);

        if (targetKind == OperationKind.PropertyReference)
        {
            var property = (IPropertyReferenceOperation)targetOp;
            if (!plan.TryGetProperty(property.Property, out _) &&
                property.Property.SetMethod is { } setter &&
                plan.InvokedAccessor(property, setter, function) is { } resolvedSetter &&
                TryGetUserDefinedCall(resolvedSetter, out _, out var setterCall))
            {
                return LowerPropertySetter(property, assignment.Value, resolvedSetter, setterCall);
            }
        }

        if ((assignment.Type is { SpecialType: SpecialType.None } &&
             CudaFunctionsMetadata.IsAtomicRefType(assignment.Type)) ||
            (targetOp.Type is { SpecialType: SpecialType.None } &&
             CudaFunctionsMetadata.IsTemplateConstructorType(targetOp.Type)))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax);
        }
        var place = LowerPlace(targetOp);
        RejectWrite(place, targetOp);
        if (assignment.Type is IPointerTypeSymbol)
            RejectDroppedConst(assignment.Type, assignment.Value, place.HoldsReadOnlyPointer);
        PrefixBuffer prefix = default;
        var target = MaterializeTarget(place, ref prefix);
        var value = Materialize(LowerOperation(assignment.Value), ref prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = {value.Code})",
                assignment.Type,
                CudaEffectIr.Write,
                false,
                assignment.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerSimplePrimitiveLocalAssignment(
        ISimpleAssignmentOperation assignment,
        IOperation targetOp,
        ILocalSymbol local,
        string pointerTypeName)
    {
        GetLocalPlaceCodes(local, out _, out var addressCode);
        var targetIndex = temporaryIndex++;
        var targetName = TempNameAt(targetIndex);
        var targetDeref = DerefTempNameAt(targetIndex);
        var targetLocation = targetOp.Syntax.GetLocation();
        var targetDeclaration = new CudaVariableDeclarationStatementIr(
            pointerTypeName,
            targetName,
            new CudaValueIr(addressCode, null, CudaEffectIr.Read, false, targetLocation),
            false,
            targetLocation);
        var value = Materialize(LowerOperation(assignment.Value), out var valuePrefix);
        return new CudaExpressionIr(
            PrependPrefix(targetDeclaration, valuePrefix),
            new CudaValueIr(
                $"({targetDeref} = {value.Code})",
                assignment.Type,
                CudaEffectIr.Write,
                false,
                assignment.Syntax));
    }

    private CudaExpressionIr LowerTuple(ITupleOperation tuple)
    {
        if (!CudaEmissionPlan.IsTupleType(tuple.Type))
            return UnsupportedExpression(tuple);
        var tupleElements = tuple.Elements;
        PrefixBuffer prefix = default;
        string body;
        if (tupleElements.Length == 2 && !MayOperationWrite(tupleElements[1]))
        {
            var first = Materialize(LowerOperation(tupleElements[0]), ref prefix);
            var second = Materialize(LowerOperation(tupleElements[1]), ref prefix);
            body = $"{first.Code}, {second.Code}";
        }
        else if (tupleElements.Length == 3 &&
            !MayOperationWrite(tupleElements[1]) &&
            !MayOperationWrite(tupleElements[2]))
        {
            var first = Materialize(LowerOperation(tupleElements[0]), ref prefix);
            var second = Materialize(LowerOperation(tupleElements[1]), ref prefix);
            var third = Materialize(LowerOperation(tupleElements[2]), ref prefix);
            body = $"{first.Code}, {second.Code}, {third.Code}";
        }
        else
        {
            var tupleSlots = new List<OperandSlot>(tupleElements.Length);
            foreach (var element in tupleElements)
                AddOperand(tupleSlots, element, ref prefix);
            var elements = new string[tupleSlots.Count];
            for (var index = 0; index < tupleSlots.Count; index++)
                elements[index] = tupleSlots[index].Value.Code;
            body = string.Join(", ", elements);
        }
        var typeName = FormatType(tuple.Type!, false, tuple.Syntax);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{typeName}{{{body}}}",
                tuple.Type,
                CudaEffectIr.None,
                false,
                tuple.Syntax));
    }

    private CudaExpressionIr LowerTupleBinary(ITupleBinaryOperation tuple)
    {
        if (tuple.OperatorKind is not (BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals) ||
            tuple.LeftOperand.Type is not INamedTypeSymbol { IsTupleType: true } tupleType)
        {
            return UnsupportedExpression(tuple);
        }
        var left = LowerOperation(tuple.LeftOperand);
        var leftName = NewTemporaryName();
        var leftLocation = tuple.LeftOperand.Syntax.GetLocation();
        var leftDeclaration = new CudaVariableDeclarationStatementIr(
            FormatType(tuple.LeftOperand.Type!, false, leftLocation),
            leftName,
            left.Value,
            false,
            leftLocation);
        var right = LowerOperation(tuple.RightOperand);
        var rightName = NewTemporaryName();
        var rightLocation = tuple.RightOperand.Syntax.GetLocation();
        var rightDeclaration = new CudaVariableDeclarationStatementIr(
            FormatType(tuple.RightOperand.Type!, false, rightLocation),
            rightName,
            right.Value,
            false,
            rightLocation);
        var equality = BuildTupleEquality(
            tupleType,
            leftName,
            rightName,
            useEqualsSemantics: false);
        if (equality is null)
            return UnsupportedExpression(tuple);
        if (tuple.OperatorKind == BinaryOperatorKind.NotEquals)
            equality = $"!({equality})";
        return new CudaExpressionIr(
            ConcatPrefixAndAppend(
                AppendPrefix(left.Prefix, leftDeclaration),
                right.Prefix,
                rightDeclaration),
            new CudaValueIr(
                equality,
                tuple.Type,
                ComparisonEffects(tupleType),
                false,
                tuple.Syntax));
    }

    private string? BuildTupleEquality(
        INamedTypeSymbol tuple,
        string left,
        string right,
        bool useEqualsSemantics,
        int alignment = int.MaxValue)
    {
        var comparisons = new string[tuple.TupleElements.Length];
        for (var index = 0; index < comparisons.Length; index++)
        {
            var elementType = tuple.TupleElements[index].Type;
            var leftElement = $"({left}).item{index + 1}";
            var rightElement = $"({right}).item{index + 1}";
            var comparison = BuildValueEquality(
                elementType,
                leftElement,
                rightElement,
                useEqualsSemantics,
                alignment);
            if (comparison is null)
                return null;
            comparisons[index] = comparison;
        }
        return $"({string.Join(" && ", comparisons)})";
    }

    private CudaEffectIr ComparisonEffects(ITypeSymbol? type) =>
        CudaEmissionPlan.GetComparedEquals(type)
            .All(method => plan.IsPureCall(plan.ResolveMethod(method, function)))
                ? CudaEffectIr.None
                : CudaEffectIr.Call;

    private CudaExpressionIr LowerRecordEquality(
        IOperation leftOperation,
        IOperation rightOperation,
        bool negate,
        ITypeSymbol? resultType,
        Location location,
        bool receiverByReference = false)
    {
        if (ResolveType(leftOperation.Type) is not INamedTypeSymbol recordType ||
            !plan.TryGetStruct(recordType, out var record) ||
            !record.IsRecord)
        {
            return UnsupportedExpression(leftOperation);
        }
        PrefixBuffer prefix = default;
        // x.Equals(y) reads x when the method runs, after y: an argument that can write is evaluated first.
        CudaValueIr leftValue;
        CudaValueIr rightValue;
        if (receiverByReference && IsVariable(leftOperation) && CanWrite(rightOperation))
        {
            var receiver = LowerPlace(leftOperation);
            prefix.AddRange(receiver.Prefix);
            rightValue = Materialize(LowerOperation(rightOperation), ref prefix);
            leftValue = new CudaValueIr(receiver.AccessCode, recordType, CudaEffectIr.Read, true, location);
        }
        else
        {
            var left = LowerOperation(leftOperation);
            prefix.AddRange(left.Prefix);
            leftValue = left.Value;
            rightValue = null!;
        }
        var leftName = NewTemporaryName();
        var leftLocation = leftOperation.Syntax.GetLocation();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(recordType, false, leftLocation),
            leftName,
            leftValue,
            false,
            leftLocation));
        if (rightValue is null)
        {
            var right = LowerOperation(rightOperation);
            prefix.AddRange(right.Prefix);
            rightValue = right.Value;
        }
        var rightName = NewTemporaryName();
        var rightLocation = rightOperation.Syntax.GetLocation();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(recordType, false, rightLocation),
            rightName,
            rightValue,
            false,
            rightLocation));
        var equality = BuildRecordEquality(record, leftName, rightName);
        if (equality is null)
            return UnsupportedExpression(leftOperation);
        if (negate)
            equality = $"!({equality})";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                equality,
                resultType,
                ComparisonEffects(recordType),
                false,
                location));
    }

    // alignment is how the two values lie where they are: less than their own where a packed struct holds them.
    private string? BuildRecordEquality(
        CudaStructPlan record,
        string left,
        string right,
        int alignment = int.MaxValue)
    {
        if (CudaEmissionPlan.GetDeclaredRecordEquals(record.Symbol) is { } declared)
        {
            // The method takes the address of the left value, which the device cannot use when misaligned.
            if (alignment < record.Layout?.Alignment)
                return null;
            return TryGetUserDefinedCall(declared, out _, out var call)
                    ? $"{call.Name}(&({left}), {right})"
                    : null;
        }
        var comparisons = new List<string>(record.Fields.Count + record.Properties.Count);
        foreach (var member in record.StorageMembers)
        {
            var name = GetIdentifierCached(member.Symbol);
            var comparison = BuildValueEquality(
                member.Type,
                $"({left}).{name}",
                $"({right}).{name}",
                useEqualsSemantics: true,
                TryGetFieldLayout(member.Symbol, out var layout, out var place)
                    ? GetPlacedAlignment(Math.Min(alignment, layout.Alignment), place)
                    : alignment);
            if (comparison is null)
                return null;
            comparisons.Add(comparison);
        }
        return comparisons.Count == 0
            ? "true"
            : $"({string.Join(" && ", comparisons)})";
    }

    private string? BuildValueEquality(
        ITypeSymbol type,
        string left,
        string right,
        bool useEqualsSemantics,
        int alignment = int.MaxValue)
    {
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
            return BuildTupleEquality(tuple, left, right, useEqualsSemantics, alignment);
        if (type is INamedTypeSymbol named &&
            plan.TryGetStruct(named, out var record) &&
            record.IsRecord)
        {
            return BuildRecordEquality(record, left, right, alignment);
        }
        if (type.SpecialType is SpecialType.System_Boolean or
            SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or
            SpecialType.System_Char or SpecialType.System_Int32 or
            SpecialType.System_UInt32 or SpecialType.System_Int64 or
            SpecialType.System_UInt64 ||
            type.TypeKind == TypeKind.Enum ||
            type is IPointerTypeSymbol)
        {
            return $"(({left}) == ({right}))";
        }
        if (type.SpecialType is SpecialType.System_Single or SpecialType.System_Double)
        {
            return useEqualsSemantics
                ? $"((({left}) == ({right})) || (isnan({left}) && isnan({right})))"
                : $"(({left}) == ({right}))";
        }
        return null;
    }

    private CudaExpressionIr LowerRecordDeconstruct(
        IInvocationOperation invocation,
        IMethodSymbol target)
    {
        if (invocation.Instance?.Type is not INamedTypeSymbol recordType ||
            !plan.TryGetStruct(recordType, out var record) ||
            !record.IsRecord)
        {
            return UnsupportedExpression(invocation);
        }
        var components = CudaEmissionPlan.GetRecordComponents(recordType);
        if (components.Length != target.Parameters.Length ||
            invocation.Arguments.Length != components.Length)
        {
            return UnsupportedExpression(invocation);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        // Deconstruct reads its variable while it assigns. A copy does, unless a getter or an argument can write it.
        string instanceName;
        if (IsVariable(invocation.Instance) &&
            (invocation.Arguments.Any(argument =>
                    CanWrite(argument.Value) || MentionsVariable(argument.Value, invocation.Instance)) ||
                components.Any(component => !IsStored(component))))
        {
            var place = LowerPlace(invocation.Instance);
            prefix.AddRange(place.Prefix);
            instanceName = place.AccessCode;
        }
        else
        {
            var instance = LowerOperation(invocation.Instance);
            prefix.AddRange(instance.Prefix);
            instanceName = NewTemporaryName();
            prefix.Add(new CudaVariableDeclarationStatementIr(
                FormatType(recordType, false, invocation.Instance.Syntax.GetLocation()),
                instanceName,
                instance.Value,
                false,
                invocation.Instance.Syntax.GetLocation()));
        }
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        var targets = new Dictionary<IOperation, string>();
        foreach (var argument in ordered)
            LocateDeconstructionTargets(argument.Value, targets, prefix);
        // The method assigns in the order of its parameters.
        foreach (var argument in ordered.OrderBy(static item => item.Parameter?.Ordinal))
        {
            if (argument.Parameter is null)
                continue;
            if (!targets.TryGetValue(argument.Value, out var access))
            {
                var place = LowerPlace(argument.Value);
                RejectWrite(place, argument.Value);
                prefix.AddRange(place.Prefix);
                access = place.AccessCode;
            }
            var component = components[argument.Parameter.Ordinal];
            if (ReadComponent(component, instanceName, argument.Syntax.GetLocation()) is not { } read)
                return UnsupportedExpression(invocation);
            prefix.Add(CreateAssignmentStatement(access, read, argument.Syntax.GetLocation()));
        }
        return new CudaExpressionIr(
            FinishBuilder(prefix),
            new CudaValueIr(
                "((void)0)",
                invocation.Type,
                CudaEffectIr.None,
                true,
                invocation.Syntax));
    }

    private CudaExpressionIr LowerDeconstruction(IDeconstructionAssignmentOperation assignment)
    {
        var isRecord = ResolveType(assignment.Value.Type) is INamedTypeSymbol recordType &&
            plan.TryGetStruct(recordType, out var record) &&
            record.IsRecord;
        // A foreach over pairs is refused as a statement, so what arrives here is an assignment.
        if (assignment.Syntax is not AssignmentExpressionSyntax syntax)
            return UnsupportedExpression(assignment);
        var deconstruction = semanticModel.GetDeconstructionInfo(syntax);
        if (!CudaEmissionPlan.IsTupleType(assignment.Value.Type) && !isRecord && deconstruction.Method is null)
            return UnsupportedExpression(assignment);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var targets = new Dictionary<IOperation, string>();
        LocateDeconstructionTargets(assignment.Target, targets, prefix);
        var value = LowerOperation(assignment.Value);
        prefix.AddRange(value.Prefix);
        var valueName = NewTemporaryName();
        var valueLocation = assignment.Value.Syntax.GetLocation();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(assignment.Value.Type!, false, valueLocation),
            valueName,
            value.Value,
            false,
            valueLocation));
        var declarations = new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        CollectDeconstructionDeclarations(assignment.Target, declarations);
        // C# makes all calls of Deconstruct, then all conversions, then all assignments.
        var state = new DeconstructionState(
            declarations,
            targets,
            prefix,
            ImmutableArray.CreateBuilder<CudaStatementIr>(),
            ImmutableArray.CreateBuilder<CudaStatementIr>(),
            assignment.Parent is not IExpressionStatementOperation);
        if (!LowerDeconstructionTarget(
                assignment.Target,
                deconstruction,
                valueName,
                assignment.Value.Type!,
                state,
                out var result))
        {
            return InvalidExpression(assignment.Syntax);
        }
        prefix.AddRange(state.Conversions);
        prefix.AddRange(state.Assignments);
        // The value of the assignment holds the converted elements; without a conversion a tuple is its own value.
        var usesResult = state.ResultIsUsed &&
            (state.Converted || !CudaEmissionPlan.IsTupleType(assignment.Value.Type));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                usesResult ? result : valueName,
                assignment.Type,
                CudaEffectIr.None,
                true,
                assignment.Syntax));
    }

    private sealed record DeconstructionState(
        ISet<ILocalSymbol> Declarations,
        Dictionary<IOperation, string> Targets,
        ImmutableArray<CudaStatementIr>.Builder Calls,
        ImmutableArray<CudaStatementIr>.Builder Conversions,
        ImmutableArray<CudaStatementIr>.Builder Assignments,
        bool ResultIsUsed)
    {
        public bool Converted { get; set; }
    }

    // A declared or extension Deconstruct is called as C# calls it, on the value, with a temporary for each out.
    private bool TryCallDeconstruct(
        IMethodSymbol method,
        string source,
        DeconstructionState state,
        Location location,
        out string[] parts,
        out ITypeSymbol[] types)
    {
        parts = [];
        types = [];
        if (!TryGetUserDefinedCall(method.GetConstructedReducedFrom() ?? method, out var target, out var call))
            return false;
        var arguments = new List<string>();
        if (!target.IsStatic)
        {
            arguments.Add($"&({source})");
        }
        else
        {
            // An extension that takes the value by ref could change the variable it came from; this is a copy.
            var receiver = target.Parameters[0];
            if (receiver.RefKind == RefKind.Ref)
                return false;
            arguments.Add(receiver.RefKind == RefKind.None ? source : $"&({source})");
        }
        var outputs = target.Parameters.Where(static parameter => parameter.RefKind == RefKind.Out).ToArray();
        if (outputs.Any(output => CarriesStorage(output.Type)))
            return false;
        parts = new string[outputs.Length];
        types = new ITypeSymbol[outputs.Length];
        for (var index = 0; index < outputs.Length; index++)
        {
            parts[index] = NewTemporaryName();
            types[index] = outputs[index].Type;
            state.Calls.Add(new CudaVariableDeclarationStatementIr(
                FormatType(types[index], false, location),
                parts[index],
                new CudaValueIr("{}", types[index], CudaEffectIr.None, true, location),
                false,
                location));
            arguments.Add($"&({parts[index]})");
        }
        state.Calls.Add(CreateCallStatement(call, arguments, location));
        return true;
    }

    private static void CollectDeconstructionDeclarations(
        IOperation operation,
        ISet<ILocalSymbol> declarations,
        bool insideDeclaration = false)
    {
        insideDeclaration |= operation is IDeclarationExpressionOperation;
        if (insideDeclaration && operation is ILocalReferenceOperation local)
            declarations.Add(local.Local);
        foreach (var child in operation.ChildOperations)
            CollectDeconstructionDeclarations(child, declarations, insideDeclaration);
    }

    // C# evaluates the receivers and indexes of all targets, left to right, before the value and before any
    // of the assignments. A target whose address they decide is therefore located first.
    private void LocateDeconstructionTargets(
        IOperation target,
        Dictionary<IOperation, string> targets,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (target is ITupleOperation tuple)
        {
            foreach (var element in tuple.Elements)
                LocateDeconstructionTargets(element, targets, prefix);
            return;
        }
        if (target is IDeclarationExpressionOperation or IDiscardOperation ||
            !IsVariable(target) ||
            HasFixedAddress(target))
        {
            return;
        }
        var place = LowerPlace(target);
        RejectWrite(place, target);
        targets.Add(target, MaterializeTarget(place, prefix));
    }

    // A variable, and a field of one held by value, stay where they are whatever is evaluated or assigned.
    private static bool HasFixedAddress(IOperation target) => target switch
    {
        ILocalReferenceOperation or IParameterReferenceOperation => true,
        IFieldReferenceOperation { Instance: null } => true,
        IFieldReferenceOperation field => !IsPointerMemberAccess(field) &&
            (field.Instance is IInstanceReferenceOperation ||
                field.Instance.Type is { IsValueType: true } && HasFixedAddress(field.Instance)),
        _ => false
    };

    private bool LowerDeconstructionTuple(
        ITupleOperation tuple,
        DeconstructionInfo deconstruction,
        string source,
        ITypeSymbol sourceType,
        DeconstructionState state,
        out string result)
    {
        result = source;
        var location = tuple.Syntax.GetLocation();
        if (!TryGetDeconstructionParts(
                deconstruction,
                source,
                sourceType,
                state,
                location,
                out var parts,
                out var types) ||
            tuple.Elements.Length != parts.Length)
        {
            ReportUnsupported(tuple.Syntax);
            return false;
        }
        var results = new string[parts.Length];
        for (var index = 0; index < parts.Length; index++)
        {
            if (!LowerDeconstructionTarget(
                    tuple.Elements[index],
                    deconstruction.Nested[index],
                    parts[index],
                    types[index],
                    state,
                    out results[index]))
            {
                return false;
            }
        }
        if (state.ResultIsUsed)
            result = $"{FormatType(tuple.Type!, false, location)}{{{string.Join(", ", results)}}}";
        return true;
    }

    // The expressions and types of the parts of one level: of a called Deconstruct, a tuple or a positional record.
    private bool TryGetDeconstructionParts(
        DeconstructionInfo deconstruction,
        string source,
        ITypeSymbol sourceType,
        DeconstructionState state,
        Location location,
        out string[] parts,
        out ITypeSymbol[] types)
    {
        if (deconstruction.Method is { } method && !CudaEmissionPlan.IsGeneratedRecordMember(method))
            return TryCallDeconstruct(method, source, state, location, out parts, out types);
        if (sourceType is INamedTypeSymbol { IsTupleType: true } tupleType)
        {
            var tupleElements = tupleType.TupleElements;
            types = new ITypeSymbol[tupleElements.Length];
            parts = new string[tupleElements.Length];
            var index = 0;
            foreach (var element in tupleElements)
            {
                types[index] = element.Type;
                parts[index] = $"({source}).item{index + 1}";
                index++;
            }
            return true;
        }
        if (sourceType is INamedTypeSymbol recordType &&
            plan.TryGetStruct(recordType, out var record) &&
            record.IsRecord)
        {
            return TryReadComponents(recordType, source, state, location, out parts, out types);
        }
        parts = [];
        types = [];
        return false;
    }

    // The parts a generated Deconstruct gives out. Where one is a getter with a body, each is read into a temporary
    // in the order of the parameters, as the method does.
    private bool TryReadComponents(
        INamedTypeSymbol record,
        string source,
        DeconstructionState state,
        Location location,
        out string[] parts,
        out ITypeSymbol[] types)
    {
        var components = CudaEmissionPlan.GetRecordComponents(record);
        var calls = false;
        foreach (var component in components)
        {
            if (!IsStored(component))
            {
                calls = true;
                break;
            }
        }
        parts = new string[components.Length];
        types = new ITypeSymbol[components.Length];
        for (var index = 0; index < components.Length; index++)
        {
            if (ReadComponent(components[index], source, location) is not { } read)
                return false;
            types[index] = read.Type!;
            parts[index] = calls
                ? DeclareTemporary(FormatType(read.Type!, false, location), read, state.Calls).Code
                : read.Code;
        }
        return true;
    }

    private bool IsStored(ISymbol component) =>
        component is IFieldSymbol ||
        component is IPropertySymbol property && plan.TryGetProperty(property, out _);

    // Reads the member of a record from the variable that holds it, calling its getter where it has a body.
    private CudaValueIr? ReadComponent(ISymbol component, string source, Location location)
    {
        var type = component is IFieldSymbol field ? field.Type : ((IPropertySymbol)component).Type;
        if (IsStored(component))
        {
            return new CudaValueIr(
                $"({source}).{GetIdentifierCached(component)}",
                type,
                CudaEffectIr.Read,
                false,
                location);
        }
        return component is IPropertySymbol { ReturnsByRef: false, ReturnsByRefReadonly: false, GetMethod: { } getter } &&
            TryGetUserDefinedCall(getter, out _, out var call)
                ? new CudaValueIr(FormatCall(call, $"&({source})"), type, CudaEffectIr.Call, false, location)
                : null;
    }

    // True when evaluating the operation can write a variable: it assigns, or it calls a translated function.
    private bool CanWrite(IOperation operation) =>
        operation.DescendantsAndSelf().Any(item => item switch
        {
            IInvocationOperation or IAssignmentOperation or IIncrementOrDecrementOperation => true,
            IObjectCreationOperation { Constructor: { } constructor } => IsPlanned(constructor),
            IPropertyReferenceOperation { Property.GetMethod: { } getter } => IsPlanned(getter),
            IBinaryOperation { OperatorMethod: { } method } => IsPlanned(method),
            IUnaryOperation { OperatorMethod: { } method } => IsPlanned(method),
            IConversionOperation { OperatorMethod: { } method } => IsPlanned(method),
            _ => false
        });

    private bool IsPlanned(IMethodSymbol method) =>
        TryGetUserDefinedCall(method, out _, out _);

    private static bool MentionsVariable(IOperation operation, IOperation variable)
    {
        var symbol = variable switch
        {
            ILocalReferenceOperation local => (ISymbol)local.Local,
            IParameterReferenceOperation parameter => parameter.Parameter,
            _ => null
        };
        return operation.DescendantsAndSelf().Any(item => symbol is not null && SymbolEqualityComparer.Default.Equals(
            symbol,
            item switch
            {
                ILocalReferenceOperation local => local.Local,
                IParameterReferenceOperation parameter => parameter.Parameter,
                _ => null
            }));
    }

    private bool LowerDeconstructionTarget(
        IOperation target,
        DeconstructionInfo deconstruction,
        string source,
        ITypeSymbol sourceType,
        DeconstructionState state,
        out string result)
    {
        result = source;
        if (target is IDeclarationExpressionOperation declaration)
            return LowerDeconstructionTarget(declaration.Expression, deconstruction, source, sourceType, state, out result);
        var location = target.Syntax.GetLocation();
        if (target is ITupleOperation tuple)
            return LowerDeconstructionTuple(tuple, deconstruction, source, sourceType, state, out result);

        // Every element of a deconstruction has a type, a discard too. A conversion to it is made for a discard as
        // well, because C# calls its operator.
        var value = LowerValueConversion(
            new CudaValueIr(source, sourceType, CudaEffectIr.Read, false, location),
            sourceType,
            target.Type!,
            state.Conversions,
            location);
        if (value is null)
        {
            ReportUnsupported(target.Syntax);
            return false;
        }
        result = value.Code;
        state.Converted |= !string.Equals(value.Code, source, StringComparison.Ordinal);
        if (target is IDiscardOperation)
            return true;
        if (target is ILocalReferenceOperation local && state.Declarations.Contains(local.Local))
        {
            state.Assignments.Add(new CudaVariableDeclarationStatementIr(
                FormatType(local.Type!, false, local.Syntax.GetLocation()),
                GetIdentifierCached(local.Local),
                value,
                false,
                local.Syntax.GetLocation()));
            return true;
        }
        if (state.Targets.TryGetValue(target, out var located))
        {
            state.Assignments.Add(CreateAssignmentStatement(located, value, location));
            return true;
        }
        if (!IsVariable(target))
        {
            ReportUnsupported(target.Syntax);
            return false;
        }
        var place = LowerPlace(target);
        RejectWrite(place, target);
        state.Assignments.AddRange(place.Prefix);
        state.Assignments.Add(CreateAssignmentStatement(place.AccessCode, value, location));
        return true;
    }

    // The value of a property. A getter that returns a reference gives the address of a variable, which is read.
    private CudaExpressionIr LowerPropertyGetter(
        IPropertyReferenceOperation property,
        IMethodSymbol getter,
        CudaCallPlan call)
    {
        var called = LowerPropertyGetterCall(property, getter, call);
        return getter.ReturnsByRef || getter.ReturnsByRefReadonly
            ? called with { Value = called.Value with { Code = $"*({called.Value.Code})" } }
            : called;
    }

    private CudaExpressionIr LowerPropertyGetterCall(
        IPropertyReferenceOperation property,
        IMethodSymbol getter,
        CudaCallPlan call)
    {
        var target = plan.ResolveMethod(getter, function);
        if (property.Instance is null && !target.IsStatic)
            return UnsupportedExpression(property);
        // Through -> a getter that returns a reference never compiled. With p passed correctly it would give the pointer
        // where C# gives the value, so it is refused.
        if ((getter.ReturnsByRef || getter.ReturnsByRefReadonly) &&
            property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
        {
            ReportUnsupported(property.Syntax);
            return InvalidExpression(property.Syntax);
        }
        PrefixBuffer prefix = default;
        string callCode;
        if (property.Arguments.IsEmpty && target.Parameters.Length == 0)
        {
            callCode = target.IsStatic
                ? call.Name + "()"
                : FormatCall(call, LowerInstanceAddress(property.Instance!, ref prefix, getter));
        }
        else
        {
            var offset = target.IsStatic ? 0 : 1;
            var arguments = new string?[target.Parameters.Length + offset];
            if (!target.IsStatic)
                arguments[0] = LowerInstanceAddress(property.Instance!, ref prefix, getter);
            foreach (var argument in OrderArgumentsBySource(property.Arguments))
            {
                if (argument.Parameter is null)
                    continue;
                arguments[argument.Parameter.Ordinal + offset] = LowerCallArgument(
                    argument.Value,
                    target.Parameters[argument.Parameter.Ordinal],
                    ref prefix);
            }
            foreach (ref var argument in arguments.AsSpan())
                argument ??= "csharp2cuda_invalid";
            callCode = FormatCall(call, arguments);
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                callCode,
                property.Type,
                CudaEffectIr.Call,
                false,
                property.Syntax));
    }

    private CudaExpressionIr LowerPropertySetter(
        IPropertyReferenceOperation property,
        IOperation assignedValue,
        IMethodSymbol setter,
        CudaCallPlan call)
    {
        if (property.Instance is null)
            return UnsupportedExpression(property);
        var target = plan.ResolveMethod(setter, function);
        PrefixBuffer prefix = default;
        CudaValueIr value;
        string callCode;
        if (property.Arguments.IsEmpty && target.Parameters.Length == 1)
        {
            var receiver = LowerInstanceAddress(property.Instance, ref prefix);
            value = Materialize(LowerOperation(assignedValue), ref prefix);
            callCode = FormatCall(call, receiver, value.Code);
        }
        else
        {
            var arguments = new string?[target.Parameters.Length + 1];
            arguments[0] = LowerInstanceAddress(property.Instance, ref prefix);
            foreach (var argument in OrderArgumentsBySource(property.Arguments))
            {
                if (argument.Parameter is null)
                    continue;
                arguments[argument.Parameter.Ordinal + 1] = LowerCallArgument(
                    argument.Value,
                    target.Parameters[argument.Parameter.Ordinal],
                    ref prefix);
            }
            value = Materialize(LowerOperation(assignedValue), ref prefix);
            arguments[^1] = value.Code;
            foreach (ref var argument in arguments.AsSpan())
                argument ??= "csharp2cuda_invalid";
            callCode = FormatCall(call, arguments);
        }
        var location = property.Syntax.GetLocation();
        prefix.Add(new CudaExpressionStatementIr(
            ValueExpression(new CudaValueIr(
                callCode,
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Void),
                CudaEffectIr.Call | CudaEffectIr.Write,
                false,
                location)),
            location));
        return new CudaExpressionIr(prefix.ToImmutable(), value);
    }

    private string LowerInstanceAddress(
        IOperation instance,
        ref PrefixBuffer prefix,
        IMethodSymbol? member = null)
    {
        if (member is not null && NeedsCopy(instance, member))
            return LowerCopyAddress(instance, ref prefix);

        // p->Member: Roslyn reports the instance as an implicit operation of the struct type whose only child is the pointer p.
        // The value of p is the address of the struct; the address of p (or of a copy of it) would reach the variable, not the struct.
        if (instance is { Kind: OperationKind.None, IsImplicit: true, ChildOperations.Count: 1 })
        {
            var pointer = GetSingleChildOperation(instance);
            if (pointer.Type is IPointerTypeSymbol)
                return Materialize(LowerOperation(pointer), ref prefix).Code;
        }
        // A member works on the original where C# names a variable, and on a copy of a value. A field of a value
        // that was just built is already in a copy that nothing else reads, so the member works on it there.
        if (!IsVariable(instance) && !IsFieldOfFreshValue(instance))
            return LowerCopyAddress(instance, ref prefix);
        var place = LowerPlace(instance);
        // Behind a pointer to const only a readonly member has a C++ function that can be called, on a const address.
        if (member is not null && IsReadOnlyPlace(instance))
        {
            if (member.IsReadOnly)
                return PinAddress(place with { IsConst = true }, ref prefix);
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                instance.Syntax.GetLocation(),
                instance.Syntax.ToString()));
        }
        // A read-only view and a constant table cannot be changed through a member either.
        else if (member is not null &&
            CudaStorageAnalysis.MayWriteReceiver(instance, member, function) &&
            !plan.OnlyReads(member))
        {
            RejectWrite(place, instance);
        }
        return PinAddress(place, ref prefix);
    }

    private static bool IsFieldOfFreshValue(IOperation operation)
    {
        var holder = operation;
        while (holder is IFieldReferenceOperation { Instance: { Type.IsValueType: true } owner, Field.IsStatic: false })
            holder = owner;
        return holder != operation &&
            holder is IInvocationOperation { TargetMethod: { ReturnsByRef: false, ReturnsByRefReadonly: false } } or
                IPropertyReferenceOperation { Property: { ReturnsByRef: false, ReturnsByRefReadonly: false } } or
                IConditionalOperation { IsRef: false } or
                ISwitchExpressionOperation or
                IObjectCreationOperation;
    }

    // The address of a variable, worked out here and once: what runs later cannot move it.
    private string PinAddress(CudaPlaceIr place, ref PrefixBuffer prefix)
    {
        if (!place.IsAddressPinned)
            return MaterializeAddressCode(place, ref prefix);
        prefix.AddRange(place.Prefix);
        return place.AddressCode;
    }

    private string PinAddress(CudaPlaceIr place, ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (!place.IsAddressPinned)
            return MaterializeAddress(place, prefix).Code;
        if (!place.Prefix.IsEmpty)
            prefix.AddRange(place.Prefix);
        return place.AddressCode;
    }

    private string LowerCopyAddress(
        IOperation instance,
        ref PrefixBuffer prefix)
    {
        var value = Materialize(LowerOperation(instance), ref prefix);
        var name = NewTemporaryName();
        var location = instance.Syntax.GetLocation();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(value.Type!, false, location),
            name,
            value,
            false,
            location));
        return $"&({name})";
    }

    // The place that a ref conditional chooses: a pointer that each branch sets to its own variable.
    private CudaPlaceIr LowerConditionalPlace(IConditionalOperation conditional, IOperation whenFalse)
    {
        var viewMutability = CudaViewMutability.None;
        var location = conditional.Syntax.GetLocation();
        var condition = Materialize(LowerOperation(conditional.Condition), out var conditionPrefix);
        var pointerType = GetPointerType(ResolveType(conditional.Type)!);
        var typeName = FormatType(pointerType, false, location);
        var name = NewTemporaryName();
        var declaration = new CudaVariableDeclarationStatementIr(typeName, name, null, false, location);
        var branchStatement = new CudaIfStatementIr(
            ValueExpression(condition),
            Branch(conditional.WhenTrue),
            Branch(whenFalse),
            location);
        return new CudaPlaceIr(
            AppendPrefix(conditionPrefix, declaration, branchStatement),
            $"*({name})",
            name,
            conditional.Type!,
            CudaEffectIr.None,
            location)
        {
            IsAddressPinned = true,
            ViewMutability = viewMutability
        };

        // Each branch evaluates its own reference, so the other one is not evaluated.
        CudaStatementGroupIr Branch(IOperation operation)
        {
            var place = LowerPlace(operation);
            if (place.ViewMutability == CudaViewMutability.ReadOnly)
                viewMutability = CudaViewMutability.ReadOnly;
            return new CudaStatementGroupIr(
                AppendPrefix(
                    place.Prefix,
                    CreateAssignmentStatement(
                        name,
                        new CudaValueIr($"({typeName})({EscapingAddress(place)})", pointerType, place.Effects, false, location),
                        location)),
                location);
        }
    }

    // No pointer to a misaligned struct is made for a readonly member that cannot tell a copy from the original.
    private bool NeedsCopy(IOperation instance, IMethodSymbol member) =>
        NeedsDefensiveCopy(instance, member) ||
        (member.IsReadOnly || member.ContainingType.IsReadOnly) && IsMisaligned(instance) &&
            CopyKeepsValue(instance, member);

    // C# passes the variable itself, so a write to it while the callee runs, or by a later argument, is seen there.
    private bool CopyKeepsValue(IOperation value, IMethodSymbol callee)
    {
        if (!plan.OnlyReads(callee) || plan.CanReturnAnAddress(callee))
            return false;
        var operand = value.Parent is IArgumentOperation argument ? argument : value;
        return operand.Parent is { } call &&
            !call.ChildOperations.Any(later =>
                later.Syntax.SpanStart > operand.Syntax.SpanStart &&
                (later is IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out } ||
                    OperandOrder.Analyze(later).Writes));
    }

    // C# runs a member that may write on a copy when the variable is readonly, so the original must not change.
    private bool NeedsDefensiveCopy(IOperation instance, IMethodSymbol member) =>
        member is { IsReadOnly: false, IsStatic: false, ContainingType: { IsValueType: true, IsReadOnly: false } } &&
        CudaStorageAnalysis.Classify(instance, function) == CudaStorage.ReadOnlyVariable;

    private bool IsVariable(IOperation operation) =>
        (operation is IFieldReferenceOperation { Field.IsStatic: true } field &&
         plan.TryGetDeviceVariable(field.Field, out _)) ||
        CudaStorageAnalysis.Classify(operation, function) != CudaStorage.Value;

    private CudaExpressionIr LowerCompoundAssignment(ICompoundAssignmentOperation assignment)
    {
        var operatorMethod = assignment.OperatorMethod;
        if (assignment.IsChecked || operatorMethod is { IsStatic: false })
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax);
        }
        if (assignment.Target.Kind == OperationKind.PropertyReference)
        {
            var property = (IPropertyReferenceOperation)assignment.Target;
            if (!IsVariable(property) && !plan.TryGetProperty(property.Property, out _))
                return LowerPropertyCompoundAssignment(property, assignment);
        }

        var place = LowerPlace(assignment.Target);
        RejectWrite(place, assignment.Target);
        PrefixBuffer prefix = default;
        var target = MaterializeTarget(place, ref prefix);
        var current = MaterializeValue(
            new CudaValueIr(
                target,
                assignment.Target.Type,
                CudaEffectIr.Read,
                false,
                assignment.Target.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            },
            ref prefix);
        if (assignment.InConversion.IsUserDefined)
        {
            current = ApplyUserDefinedCompoundConversion(
                current,
                assignment.InConversion,
                ref prefix,
                assignment.Syntax.GetLocation());
        }
        var value = Materialize(LowerOperation(assignment.Value), ref prefix);
        if (operatorMethod is not null)
        {
            if (TryGetUserDefinedCall(operatorMethod, out var compoundTarget, out var compoundCall))
            {
                var operatorResult = MaterializeValue(new CudaValueIr(
                    FormatCall(compoundCall, current.Code, value.Code),
                    compoundTarget.ReturnType,
                    CudaEffectIr.Call,
                    false,
                    assignment.Syntax), ref prefix);
                if (assignment.OutConversion.IsUserDefined)
                {
                    operatorResult = ApplyUserDefinedCompoundConversion(
                        operatorResult,
                        assignment.OutConversion,
                        ref prefix,
                        assignment.Syntax.GetLocation());
                }
                return new CudaExpressionIr(
                    prefix.ToImmutable(),
                    new CudaValueIr(
                        $"({target} = {operatorResult.Code})",
                        assignment.Type,
                        CudaEffectIr.Write,
                        false,
                        assignment.Syntax));
            }
            if (CudaFunctionsMetadata.IsFunctionsBuiltInOperator(operatorMethod) &&
                TryLowerFunctionsBuiltInCompound(assignment, target, current.Code, value.Code, prefix.ToBuilder(), out var functionsCompound))
            {
                return functionsCompound;
            }
        }
        if (!TryPlanCompound(assignment, out var helper))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax);
        }
        var result = helper is not null
            ? $"{helper}({current.Code}, {value.Code})"
            : $"(({current.Code}) {GetBinaryOperator(assignment.OperatorKind)} ({value.Code}))";
        result = ApplyCompoundResultConversion(result, assignment.Target.Type);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = {result})",
                assignment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                assignment.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerIncrement(IIncrementOrDecrementOperation increment)
    {
        var operatorMethod = increment.OperatorMethod;
        if (increment.IsChecked || operatorMethod is { IsStatic: false })
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax);
        }
        if (increment.Target.Kind == OperationKind.PropertyReference)
        {
            var property = (IPropertyReferenceOperation)increment.Target;
            if (!IsVariable(property) && !plan.TryGetProperty(property.Property, out _))
                return LowerPropertyIncrement(property, increment);
        }

        var place = LowerPlace(increment.Target);
        RejectWrite(place, increment.Target);
        PrefixBuffer prefix = default;
        var target = MaterializeTarget(place, ref prefix);
        if (operatorMethod is not null)
        {
            if (TryGetUserDefinedCall(operatorMethod, out var incrementTarget, out var incrementCall))
            {
                var current = MaterializeValue(new CudaValueIr(
                    target,
                    increment.Target.Type,
                    CudaEffectIr.Read,
                    false,
                    increment.Target.Syntax), ref prefix);
                var updated = MaterializeValue(new CudaValueIr(
                    FormatCall(incrementCall, current.Code),
                    incrementTarget.ReturnType,
                    CudaEffectIr.Call,
                    false,
                    increment.Syntax), ref prefix);
                prefix.Add(CreateAssignmentStatement(
                    target,
                    updated,
                    increment.Syntax.GetLocation()));
                return new CudaExpressionIr(
                    prefix.ToImmutable(),
                    increment.IsPostfix ? current : updated);
            }
            if (CudaFunctionsMetadata.IsFunctionsBuiltInOperator(operatorMethod) &&
                TryLowerFunctionsBuiltInIncrement(increment, target, place.HoldsReadOnlyPointer, prefix.ToBuilder(), out var functionsIncrement))
            {
                return functionsIncrement;
            }
        }
        if (!TryPlanIncrement(increment, out var helper))
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax);
        }
        // The helpers take a reference, which claims the type's alignment: a misaligned member goes through a copy.
        if (helper is not null && place.Packed is not null)
            return IncrementThroughCopy(increment, helper, target, ref prefix);
        var code = helper is not null
            ? $"{helper}({target})"
            : increment.IsPostfix
                ? $"({target}){(increment.Kind == OperationKind.Increment ? "++" : "--")}"
                : $"{(increment.Kind == OperationKind.Increment ? "++" : "--")}({target})";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                increment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                increment.Syntax)
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr IncrementThroughCopy(
        IIncrementOrDecrementOperation increment,
        string helper,
        string target,
        ref PrefixBuffer prefix)
    {
        var location = increment.Syntax.GetLocation();
        var copy = MaterializeValue(
            new CudaValueIr(target, increment.Target.Type, CudaEffectIr.Read, false, location),
            ref prefix);
        var result = MaterializeValue(
            new CudaValueIr($"{helper}({copy.Code})", increment.Type, CudaEffectIr.Read | CudaEffectIr.Write, false, location),
            ref prefix);
        prefix.Add(CreateAssignmentStatement(target, copy, location));
        return new CudaExpressionIr(prefix.ToImmutable(), result);
    }

    private CudaExpressionIr LowerPropertyCompoundAssignment(
        IPropertyReferenceOperation property,
        ICompoundAssignmentOperation assignment)
    {
        if (!TryPreparePropertyMutation(
                property,
                out var getterCall,
                out var setterCall,
                out var getterArguments,
                out var setterArguments,
                out var prefix))
        {
            return UnsupportedExpression(assignment);
        }

        var propertyLocation = property.Syntax.GetLocation();
        var current = Materialize(
            ValueExpression(new CudaValueIr(
                FormatCall(getterCall, getterArguments),
                property.Type,
                CudaEffectIr.Call | CudaEffectIr.Read,
                false,
                propertyLocation)),
            ref prefix);
        current = ApplyUserDefinedCompoundConversion(
            current,
            assignment.InConversion,
            ref prefix,
            assignment.Syntax.GetLocation());
        var value = Materialize(LowerOperation(assignment.Value), ref prefix);
        if (TryGetUserDefinedCall(
                assignment.OperatorMethod,
                out var compoundTarget,
                out var compoundCall))
        {
            var assignmentLocation = assignment.Syntax.GetLocation();
            var updated = MaterializeValue(new CudaValueIr(
                FormatCall(compoundCall, current.Code, value.Code),
                compoundTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                assignmentLocation), ref prefix);
            updated = ApplyUserDefinedCompoundConversion(
                updated,
                assignment.OutConversion,
                ref prefix,
                assignmentLocation);
            setterArguments.Add(updated.Code);
            prefix.Add(CreateCallStatement(
                setterCall,
                setterArguments,
                propertyLocation));
            return new CudaExpressionIr(prefix.ToImmutable(), updated);
        }
        if (!TryPlanCompound(assignment, out var helper))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax);
        }
        var resultCode = helper is not null
            ? $"{helper}({current.Code}, {value.Code})"
            : $"(({current.Code}) {GetBinaryOperator(assignment.OperatorKind)} ({value.Code}))";
        resultCode = ApplyCompoundResultConversion(resultCode, assignment.Target.Type);
        var result = MaterializeValue(new CudaValueIr(
            resultCode,
            assignment.Type,
            CudaEffectIr.None,
            false,
            assignment.Syntax), ref prefix);
        setterArguments.Add(result.Code);
        prefix.Add(CreateCallStatement(
            setterCall,
            setterArguments,
            propertyLocation));
        return new CudaExpressionIr(prefix.ToImmutable(), result);
    }

    private CudaExpressionIr LowerPropertyIncrement(
        IPropertyReferenceOperation property,
        IIncrementOrDecrementOperation increment)
    {
        if (!TryPreparePropertyMutation(
                property,
                out var getterCall,
                out var setterCall,
                out var getterArguments,
                out var setterArguments,
                out var prefix))
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax);
        }

        var propertyLocation = property.Syntax.GetLocation();
        var currentName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(property.Type!, false, propertyLocation),
            currentName,
            new CudaValueIr(
                FormatCall(getterCall, getterArguments),
                property.Type,
                CudaEffectIr.Call | CudaEffectIr.Read,
                false,
                propertyLocation),
            false,
            propertyLocation));
        if (TryGetUserDefinedCall(
                increment.OperatorMethod,
                out var incrementTarget,
                out var incrementCall))
        {
            var updated = MaterializeValue(new CudaValueIr(
                FormatCall(incrementCall, currentName),
                incrementTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                increment.Syntax), ref prefix);
            setterArguments.Add(updated.Code);
            prefix.Add(CreateCallStatement(
                setterCall,
                setterArguments,
                propertyLocation));
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                increment.IsPostfix
                    ? ReferenceExpression(
                        currentName,
                        property.Type,
                        increment.Syntax).Value
                    : updated);
        }
        if (!TryPlanIncrement(increment, out var helper))
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax);
        }
        var resultCode = helper is not null
            ? $"{helper}({currentName})"
            : increment.IsPostfix
                ? $"({currentName}){(increment.Kind == OperationKind.Increment ? "++" : "--")}"
                : $"{(increment.Kind == OperationKind.Increment ? "++" : "--")}({currentName})";
        var result = MaterializeValue(new CudaValueIr(
            resultCode,
            increment.Type,
            CudaEffectIr.Read | CudaEffectIr.Write,
            false,
            increment.Syntax), ref prefix);
        setterArguments.Add(currentName);
        prefix.Add(CreateCallStatement(
            setterCall,
            setterArguments,
            propertyLocation));
        return new CudaExpressionIr(prefix.ToImmutable(), result);
    }

    private bool TryGetUserDefinedCall(
        IMethodSymbol? method,
        out IMethodSymbol target,
        out CudaCallPlan call)
    {
        if (method is null)
        {
            target = null!;
            call = null!;
            return false;
        }
        var cache = userDefinedCallCache ??= new Dictionary<IMethodSymbol, UserDefinedCallEntry>(ReferenceEqualityComparer.Instance);
        if (!cache.TryGetValue(method, out var entry))
        {
            var resolved = plan.ResolveMethod(method, function);
            var planned = plan.GetCallPlan(resolved) is { Kind: CudaCallKind.PlannedFunction } found
                ? found
                : null;
            entry = new UserDefinedCallEntry(resolved, planned);
            cache[method] = entry;
        }
        if (entry.Call is null)
        {
            target = null!;
            call = null!;
            return false;
        }
        target = entry.Target;
        call = entry.Call;
        return true;
    }

    private CudaValueIr ApplyUserDefinedCompoundConversion(
        CudaValueIr value,
        CommonConversion conversion,
        ref PrefixBuffer prefix,
        Location location)
    {
        if (!conversion.IsUserDefined ||
            !TryGetUserDefinedCall(
                conversion.MethodSymbol,
                out var conversionTarget,
                out var conversionCall))
        {
            return value;
        }
        var builder = prefix.ToBuilder();
        return MaterializeValue(
            CallConversionOperator(conversionTarget, conversionCall, value, builder, location),
            builder);
    }

    private CudaExpressionIr LowerUserDefinedCall(
        IMethodSymbol target,
        CudaCallPlan call,
        IOperation operand,
        ITypeSymbol? resultType,
        Location location)
    {
        if (target.Parameters.Length != 1)
        {
            ReportUnsupported(operand.Syntax);
            return InvalidExpression(location);
        }
        var parameter = target.Parameters[0];
        if (parameter.RefKind == RefKind.None)
        {
            RejectScopedAtomicRefArgument(operand, parameter);
            RejectReadOnlyArgument(operand, parameter);
            var lowered = Materialize(LowerOperation(operand), out var prefix);
            return FinishUserDefinedCall(target, FormatCall(call, lowered.Code), prefix, resultType, location);
        }
        PrefixBuffer refPrefix = default;
        RejectScopedAtomicRefArgument(operand, parameter);
        var argument = LowerCallArgument(operand, parameter, ref refPrefix);
        return FinishUserDefinedCall(target, FormatCall(call, argument), refPrefix.ToImmutable(), resultType, location);
    }

    private CudaExpressionIr LowerUserDefinedCall(
        IMethodSymbol target,
        CudaCallPlan call,
        IOperation leftOperand,
        IOperation rightOperand,
        ITypeSymbol? resultType,
        Location location)
    {
        if (target.Parameters.Length != 2)
        {
            ReportUnsupported(leftOperand.Syntax);
            return InvalidExpression(location);
        }
        var leftParameter = target.Parameters[0];
        var rightParameter = target.Parameters[1];
        PrefixBuffer prefix = default;
        string leftCode;
        if (leftParameter.RefKind == RefKind.None)
        {
            RejectScopedAtomicRefArgument(leftOperand, leftParameter);
            RejectReadOnlyArgument(leftOperand, leftParameter);
            var leftValue = Materialize(LowerOperation(leftOperand), ref prefix);
            leftValue = PinSingleOperand(leftOperand, leftValue, rightOperand, ref prefix);
            leftCode = leftValue.Code;
        }
        else
        {
            RejectScopedAtomicRefArgument(leftOperand, leftParameter);
            leftCode = LowerCallArgument(leftOperand, leftParameter, ref prefix);
        }
        string rightCode;
        if (rightParameter.RefKind == RefKind.None)
        {
            RejectScopedAtomicRefArgument(rightOperand, rightParameter);
            RejectReadOnlyArgument(rightOperand, rightParameter);
            rightCode = Materialize(LowerOperation(rightOperand), ref prefix).Code;
        }
        else
        {
            RejectScopedAtomicRefArgument(rightOperand, rightParameter);
            rightCode = LowerCallArgument(rightOperand, rightParameter, ref prefix);
        }
        return FinishUserDefinedCall(
            target,
            FormatCall(call, leftCode, rightCode),
            prefix.ToImmutable(),
            resultType,
            location);
    }

    private CudaExpressionIr FinishUserDefinedCall(
        IMethodSymbol target,
        string code,
        ImmutableArray<CudaStatementIr> prefix,
        ITypeSymbol? resultType,
        Location location) => new(
            prefix,
            new CudaValueIr(
                code,
                ResolveType(resultType),
                IsPureCallCached(target) ? CudaEffectIr.None : CudaEffectIr.Call,
                false,
                location));

    private bool TryPreparePropertyMutation(
        IPropertyReferenceOperation property,
        out CudaCallPlan getterCall,
        out CudaCallPlan setterCall,
        out List<string> getterArguments,
        out List<string> setterArguments,
        out PrefixBuffer prefix)
    {
        getterCall = null!;
        setterCall = null!;
        getterArguments = [];
        setterArguments = [];
        prefix = default;
        if (property.Instance is null ||
            property.Property.GetMethod is not { } getter ||
            property.Property.SetMethod is not { } setter)
        {
            return false;
        }

        if (!TryGetUserDefinedCall(getter, out var targetGetter, out var resolvedGetter) ||
            !TryGetUserDefinedCall(setter, out _, out var resolvedSetter))
        {
            return false;
        }

        getterCall = resolvedGetter;
        setterCall = resolvedSetter;
        var receiver = LowerInstanceAddress(property.Instance, ref prefix);
        getterArguments.Add(receiver);
        setterArguments.Add(receiver);
        if (targetGetter.Parameters.Length == 0)
            return true;
        var indexes = new string?[targetGetter.Parameters.Length];
        foreach (var argument in OrderArgumentsBySource(property.Arguments))
        {
            if (argument.Parameter is null)
                continue;
            indexes[argument.Parameter.Ordinal] = LowerCallArgument(
                argument.Value,
                targetGetter.Parameters[argument.Parameter.Ordinal],
                ref prefix);
        }
        foreach (var index in indexes)
        {
            var value = index ?? "csharp2cuda_invalid";
            getterArguments.Add(value);
            setterArguments.Add(value);
        }
        return true;
    }

    private static CudaExpressionStatementIr CreateCallStatement(
        CudaCallPlan call,
        List<string> arguments,
        Location location) => new(
            ValueExpression(new CudaValueIr(
                FormatCall(call, arguments),
                null,
                CudaEffectIr.Call | CudaEffectIr.Write,
                false,
                location)),
            location);

    private CudaExpressionIr LowerConditional(IConditionalOperation conditional)
    {
        var condition = Materialize(LowerOperation(conditional.Condition), out var conditionPrefix);
        if (conditional.Type is null)
        {
            ReportUnsupported(conditional.Syntax);
            return InvalidExpression(conditional.Syntax);
        }
        var location = conditional.Syntax.GetLocation();
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(conditional);
        var declaration = new CudaVariableDeclarationStatementIr(
            FormatType(conditional.Type, overReadOnly, location),
            resultName,
            null,
            false,
            location);
        var whenTrue = CreateConditionalAssignment(
            resultName,
            LowerOperation(conditional.WhenTrue),
            location);
        var whenFalse = CreateConditionalAssignment(
            resultName,
            LowerOperation(conditional.WhenFalse!),
            location);
        var branch = new CudaIfStatementIr(
            ValueExpression(condition),
            whenTrue,
            whenFalse,
            location);
        return new CudaExpressionIr(
            AppendPrefix(conditionPrefix, declaration, branch),
            new CudaValueIr(
                resultName,
                conditional.Type,
                CudaEffectIr.None,
                true,
                location)
            {
                PointsToReadOnly = overReadOnly
            });
    }

    private CudaExpressionIr LowerSwitchExpression(ISwitchExpressionOperation selection)
    {
        if (selection.Type is null)
            return UnsupportedExpression(selection);

        foreach (var arm in selection.Arms)
        {
            if (arm.Guard is not null ||
                arm.Pattern is not (IDiscardPatternOperation or IConstantPatternOperation))
            {
                return LowerPatternSwitchExpression(selection);
            }
        }

        var location = selection.Syntax.GetLocation();
        var value = Materialize(LowerOperation(selection.Value), out var valuePrefix);
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(selection);
        var declaration = new CudaVariableDeclarationStatementIr(
            FormatType(selection.Type, overReadOnly, location),
            resultName,
            null,
            false,
            location);

        var sections = ImmutableArray.CreateBuilder<CudaSwitchSectionIr>(selection.Arms.Length + 1);
        var hasDefault = false;
        foreach (var arm in selection.Arms)
        {
            if (arm.Guard is not null)
            {
                ReportUnsupported(arm.Guard.Syntax);
                continue;
            }

            string? label;
            if (arm.Pattern is IDiscardPatternOperation)
            {
                label = null;
                hasDefault = true;
            }
            else if (arm.Pattern is IConstantPatternOperation constant &&
                constant.Value.ConstantValue.HasValue)
            {
                label = FormatConstant(
                    constant.Value.ConstantValue.Value,
                    constant.Value.Type);
            }
            else
            {
                ReportUnsupported(arm.Pattern.Syntax);
                continue;
            }

            var armValueLocation = arm.Value.Syntax.GetLocation();
            var lowered = LowerOperation(arm.Value);
            var statements = AppendPrefix(
                lowered.Prefix,
                CreateAssignmentStatement(
                    resultName,
                    lowered.Value,
                    armValueLocation),
                new CudaBreakStatementIr(armValueLocation));
            sections.Add(new CudaSwitchSectionIr(
                [label],
                statements,
                arm.Syntax.GetLocation()));
        }

        if (!hasDefault)
        {
            sections.Add(new CudaSwitchSectionIr(
                [null],
                [new CudaTrapStatementIr(location)],
                location));
        }
        var switchStatement = new CudaSwitchStatementIr(
            ValueExpression(value),
            sections.Count == sections.Capacity ? sections.MoveToImmutable() : sections.ToImmutable(),
            location);
        return new CudaExpressionIr(
            AppendPrefix(valuePrefix, declaration, switchStatement),
            new CudaValueIr(
                resultName,
                selection.Type,
                CudaEffectIr.None,
                true,
                location)
            {
                PointsToReadOnly = overReadOnly
            });
    }

    private CudaExpressionIr LowerIsPattern(IIsPatternOperation operation)
    {
        var unwrapped = UnwrapViewReferenceConversion(operation.Value);
        if (plan.IsArrayViewType(unwrapped.Type))
        {
            var negated = operation.Pattern is INegatedPatternOperation
            {
                Pattern: IConstantPatternOperation negConstant
            } && IsNullConstant(negConstant.Value);
            var isNull = operation.Pattern is IConstantPatternOperation constant &&
                IsNullConstant(constant.Value);
            if (isNull || negated)
            {
                var view = Materialize(LowerOperation(unwrapped), out var viewPrefix);
                var code = negated ? $"!(({view.Code}).is_null)" : $"({view.Code}).is_null";
                return new CudaExpressionIr(
                    viewPrefix,
                    new CudaValueIr(
                        code,
                        BoolType,
                        CudaEffectIr.Read,
                        false,
                        operation.Syntax));
            }
        }
        var valueLocation = operation.Value.Syntax.GetLocation();
        var input = LowerOperation(operation.Value);
        var inputName = NewTemporaryName();
        var inputDeclaration = new CudaVariableDeclarationStatementIr(
            FormatType(operation.Value.Type!, false, valueLocation),
            inputName,
            input.Value,
            false,
            valueLocation);
        var inputValue = new CudaValueIr(
            inputName,
            operation.Value.Type,
            CudaEffectIr.Read,
            true,
            valueLocation);
        if (!TryLowerPattern(operation.Pattern, inputValue, out var condition, out var bindings))
            return InvalidExpression(operation.Syntax);
        return new CudaExpressionIr(
            ConcatPrefix(
                AppendPrefix(input.Prefix, inputDeclaration),
                condition.Prefix,
                bindings),
            condition.Value);
    }

    private CudaStatementGroupIr LowerPatternSwitch(
        SwitchStatementSyntax syntax,
        ISwitchOperation operation)
    {
        var location = syntax.GetLocation();
        var expressionLocation = syntax.Expression.GetLocation();
        var breakLabel = NewSwitchBreakLabel();
        var breakLabels = patternSwitchBreakLabels ??= new Dictionary<SyntaxNode, string>(SyntaxNodeReferenceComparer.Instance);
        breakLabels.Add(syntax, breakLabel);
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var input = LowerOperation(operation.Value);
        statements.AddRange(input.Prefix);
        var inputName = NewTemporaryName();
        statements.Add(new CudaVariableDeclarationStatementIr(
            FormatType(operation.Value.Type!, false, expressionLocation),
            inputName,
            input.Value,
            false,
            expressionLocation));
        var boolType = BoolType;
        var matchedName = NewTemporaryName();
        statements.Add(new CudaVariableDeclarationStatementIr(
            "bool",
            matchedName,
            new CudaValueIr("false", boolType, CudaEffectIr.None, true, location),
            false,
            location));
        var inputValue = new CudaValueIr(
            inputName,
            operation.Value.Type,
            CudaEffectIr.Read,
            true,
            expressionLocation);
        ImmutableArray<CudaStatementIr>.Builder? deferredDefaultArms = null;

        for (var sectionIndex = 0; sectionIndex < operation.Cases.Length; sectionIndex++)
        {
            var switchCase = operation.Cases[sectionIndex];
            var sectionSyntax = syntax.Sections[sectionIndex];
            foreach (var clause in switchCase.Clauses)
            {
                if (!TryLowerCaseClause(
                        clause,
                        inputValue,
                        out var condition,
                        out var bindings,
                        out var guard))
                {
                    continue;
                }

                var body = LowerStatementList(sectionSyntax.Statements);
                var arm = CreatePatternArm(
                    matchedName,
                    condition,
                    bindings,
                    guard,
                    body,
                    clause.Syntax.GetLocation());
                if (clause is IDefaultCaseClauseOperation)
                    (deferredDefaultArms ??= ImmutableArray.CreateBuilder<CudaStatementIr>()).Add(arm);
                else
                    statements.Add(arm);
            }
        }
        if (deferredDefaultArms is not null)
            statements.AddRange(deferredDefaultArms);
        breakLabels.Remove(syntax);
        if (HasArmWithConditionPrefix(statements))
        {
            var arms = new CudaBlockStatementIr(statements.ToImmutable(), location);
            statements.Clear();
            statements.Add(arms);
        }
        statements.Add(new CudaLabelStatementIr(breakLabel, location));
        return new CudaStatementGroupIr(FinishBuilder(statements), location);
    }

    private ImmutableArray<CudaStatementIr> LowerStatementList(SyntaxList<StatementSyntax> statements)
    {
        if (statements.Count == 0)
            return [];
        if (statements.Count == 1)
            return [LowerStatement(statements[0])];
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(statements.Count);
        foreach (var statement in statements)
            builder.Add(LowerStatement(statement));
        return builder.MoveToImmutable();
    }

    private static bool HasArmWithConditionPrefix(ImmutableArray<CudaStatementIr>.Builder statements)
    {
        for (var index = 0; index < statements.Count; index++)
        {
            if (statements[index] is CudaIfStatementIr { Condition.Prefix.IsEmpty: false })
                return true;
        }
        return false;
    }

    private CudaStatementIr LowerBreak(BreakStatementSyntax syntax)
    {
        if (patternSwitchBreakLabels is null)
            return new CudaBreakStatementIr(syntax.GetLocation());
        var target = syntax.Ancestors().FirstOrDefault(static ancestor => ancestor is
            SwitchStatementSyntax or ForStatementSyntax or ForEachStatementSyntax or
            WhileStatementSyntax or DoStatementSyntax);
        return target is SwitchStatementSyntax selection &&
            patternSwitchBreakLabels.TryGetValue(selection, out var label)
                ? new CudaGotoStatementIr(label, syntax.GetLocation())
                : new CudaBreakStatementIr(syntax.GetLocation());
    }

    private CudaExpressionIr LowerPatternSwitchExpression(ISwitchExpressionOperation selection)
    {
        var location = selection.Syntax.GetLocation();
        var valueLocation = selection.Value.Syntax.GetLocation();
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var input = LowerOperation(selection.Value);
        prefix.AddRange(input.Prefix);
        var inputName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(selection.Value.Type!, false, valueLocation),
            inputName,
            input.Value,
            false,
            valueLocation));
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(selection);
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(selection.Type!, overReadOnly, location),
            resultName,
            null,
            false,
            location));
        var boolType = BoolType;
        var matchedName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            "bool",
            matchedName,
            new CudaValueIr("false", boolType, CudaEffectIr.None, true, location),
            false,
            location));
        var inputValue = new CudaValueIr(
            inputName,
            selection.Value.Type,
            CudaEffectIr.Read,
            true,
            valueLocation);

        foreach (var arm in selection.Arms)
        {
            if (!TryLowerPattern(arm.Pattern, inputValue, out var condition, out var bindings))
                continue;
            var value = LowerOperation(arm.Value);
            var body = AppendPrefix(
                value.Prefix,
                CreateAssignmentStatement(
                    resultName,
                    value.Value,
                    arm.Value.Syntax.GetLocation()));
            prefix.Add(CreatePatternArm(
                matchedName,
                condition,
                bindings,
                arm.Guard is null ? null : LowerOperation(arm.Guard),
                body,
                arm.Syntax.GetLocation()));
        }
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(new CudaValueIr(
                $"!({matchedName})",
                boolType,
                CudaEffectIr.Read,
                false,
                location)),
            new CudaTrapStatementIr(location),
            null,
            location));
        return new CudaExpressionIr(
            FinishBuilder(prefix),
            new CudaValueIr(
                resultName,
                selection.Type,
                CudaEffectIr.None,
                true,
                location)
            {
                PointsToReadOnly = overReadOnly
            });
    }

    private bool TryLowerCaseClause(
        ICaseClauseOperation clause,
        CudaValueIr input,
        out CudaExpressionIr condition,
        out ImmutableArray<CudaStatementIr> bindings,
        out CudaExpressionIr? guard)
    {
        guard = null;
        if (clause is IDefaultCaseClauseOperation)
        {
            condition = ValueExpression(new CudaValueIr(
                "true",
                BoolType,
                CudaEffectIr.None,
                true,
                clause.Syntax));
            bindings = [];
            return true;
        }
        if (clause is IPatternCaseClauseOperation pattern)
        {
            if (!TryLowerPattern(pattern.Pattern, input, out condition, out bindings))
                return false;
            guard = pattern.Guard is null ? null : LowerOperation(pattern.Guard);
            return true;
        }
        if (clause is ISingleValueCaseClauseOperation single)
        {
            var constant = LowerOperation(single.Value);
            condition = new CudaExpressionIr(
                constant.Prefix,
                new CudaValueIr(
                    ConstantMatch(input.Code, single.Value, constant.Value.Code),
                    BoolType,
                    CudaEffectIr.None,
                    false,
                    clause.Syntax));
            bindings = [];
            return true;
        }
        ReportUnsupported(clause.Syntax);
        condition = InvalidExpression(clause.Syntax);
        bindings = [];
        return false;
    }

    private CudaIfStatementIr CreatePatternArm(
        string matchedName,
        CudaExpressionIr condition,
        ImmutableArray<CudaStatementIr> bindings,
        CudaExpressionIr? guard,
        ImmutableArray<CudaStatementIr> body,
        Location location)
    {
        var boolType = BoolType;
        var selected = PrependPrefix(
            CreateAssignmentStatement(
                matchedName,
                new CudaValueIr("true", boolType, CudaEffectIr.None, true, location),
                location),
            body);
        var armStatements = guard is null
            ? ConcatPrefix(bindings, selected)
            : AppendPrefix(
                bindings,
                new CudaIfStatementIr(
                    guard,
                    new CudaStatementGroupIr(selected, location),
                    null,
                    location));
        return new CudaIfStatementIr(
            condition with
            {
                Value = condition.Value with
                {
                    Code = $"(!({matchedName}) && ({condition.Value.Code}))",
                    IsSimple = false
                }
            },
            new CudaStatementGroupIr(armStatements, location),
            null,
            location);
    }

    private bool TryLowerPattern(
        IPatternOperation pattern,
        CudaValueIr input,
        out CudaExpressionIr condition,
        out ImmutableArray<CudaStatementIr> bindings)
    {
        var boolType = BoolType;
        switch (pattern.Kind)
        {
            case OperationKind.DiscardPattern:
                condition = ValueExpression(new CudaValueIr(
                    "true", boolType, CudaEffectIr.None, true, pattern.Syntax));
                bindings = [];
                return true;
            case OperationKind.ConstantPattern:
                {
                    var constant = (IConstantPatternOperation)pattern;
                    if (plan.IsArrayViewType(input.Type) && IsNullConstant(constant.Value))
                    {
                        condition = ValueExpression(new CudaValueIr(
                            $"({input.Code}).is_null",
                            boolType,
                            CudaEffectIr.Read,
                            false,
                            pattern.Syntax));
                        bindings = [];
                        return true;
                    }
                    var value = LowerOperation(constant.Value);
                    condition = new CudaExpressionIr(
                        value.Prefix,
                        new CudaValueIr(
                            ConstantMatch(input.Code, constant.Value, value.Value.Code),
                            boolType,
                            CudaEffectIr.None,
                            false,
                            pattern.Syntax));
                    bindings = [];
                    return true;
                }
            case OperationKind.RelationalPattern:
                if (TryLowerRelationalPattern((IRelationalPatternOperation)pattern, input, out condition))
                {
                    bindings = [];
                    return true;
                }
                break;
            case OperationKind.BinaryPattern:
                if (TryLowerBinaryPattern((IBinaryPatternOperation)pattern, input, boolType, out condition, out bindings))
                    return true;
                break;
            case OperationKind.NegatedPattern:
                {
                    var negated = (INegatedPatternOperation)pattern;
                    if (TryLowerPattern(negated.Pattern, input, out var inner, out var innerBindings) &&
                        innerBindings.IsEmpty)
                    {
                        condition = inner with
                        {
                            Value = inner.Value with
                            {
                                Code = $"!({inner.Value.Code})",
                                IsSimple = false
                            }
                        };
                        bindings = [];
                        return true;
                    }
                    break;
                }
            case OperationKind.DeclarationPattern:
                {
                    var declaration = (IDeclarationPatternOperation)pattern;
                    if (declaration.Syntax is VarPatternSyntax &&
                        declaration.DeclaredSymbol is ILocalSymbol local)
                    {
                        var declarationLocation = declaration.Syntax.GetLocation();
                        bindings =
                        [
                            new CudaVariableDeclarationStatementIr(
                                FormatType(
                                    local.Type,
                                    false,
                                    declarationLocation),
                                GetIdentifierCached(local),
                                input,
                                false,
                                declarationLocation)
                        ];
                        condition = ValueExpression(new CudaValueIr(
                            "true", boolType, CudaEffectIr.None, true, pattern.Syntax));
                        return true;
                    }
                    break;
                }
        }

        var patternLocation = pattern.Syntax.GetLocation();
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedPattern,
            patternLocation,
            pattern.Syntax.ToString()));
        condition = InvalidExpression(patternLocation);
        bindings = [];
        return false;
    }

    private bool TryLowerBinaryPattern(
        IBinaryPatternOperation binary,
        CudaValueIr input,
        ITypeSymbol boolType,
        out CudaExpressionIr condition,
        out ImmutableArray<CudaStatementIr> bindings)
    {
        if (!TryLowerPattern(binary.LeftPattern, input, out var left, out var leftBindings) ||
            !TryLowerPattern(binary.RightPattern, input, out var right, out var rightBindings) ||
            binary.OperatorKind == BinaryOperatorKind.Or &&
            (!leftBindings.IsEmpty || !rightBindings.IsEmpty))
        {
            condition = null!;
            bindings = [];
            return false;
        }
        var operation = binary.OperatorKind == BinaryOperatorKind.And ? "&&" : "||";
        condition = new CudaExpressionIr(
            ConcatPrefix(left.Prefix, right.Prefix),
            new CudaValueIr(
                $"(({left.Value.Code}) {operation} ({right.Value.Code}))",
                boolType,
                CudaEffectIr.None,
                false,
                binary.Syntax));
        bindings = binary.OperatorKind == BinaryOperatorKind.And
            ? ConcatPrefix(leftBindings, rightBindings)
            : [];
        return true;
    }

    // A constant pattern matches NaN with NaN, which == does not.
    private static string ConstantMatch(string input, IOperation constant, string code) =>
        constant.ConstantValue.Value is float.NaN or double.NaN
            ? $"isnan({input})"
            : $"(({input}) == ({code}))";

    private bool TryLowerRelationalPattern(
        IRelationalPatternOperation relational,
        CudaValueIr input,
        out CudaExpressionIr condition)
    {
        var operation = relational.OperatorKind switch
        {
            BinaryOperatorKind.LessThan => "<",
            BinaryOperatorKind.LessThanOrEqual => "<=",
            BinaryOperatorKind.GreaterThan => ">",
            BinaryOperatorKind.GreaterThanOrEqual => ">=",
            _ => null
        };
        if (operation is null)
        {
            condition = InvalidExpression(relational.Syntax);
            return false;
        }

        var value = LowerOperation(relational.Value);
        condition = new CudaExpressionIr(
            value.Prefix,
            new CudaValueIr(
                $"(({input.Code}) {operation} ({value.Value.Code}))",
                BoolType,
                CudaEffectIr.None,
                false,
                relational.Syntax));
        return true;
    }

    private static CudaStatementIr CreateConditionalAssignment(
        string target,
        CudaExpressionIr source,
        Location location)
    {
        var assignment = CreateAssignmentStatement(target, source.Value, location);
        return source.Prefix.IsEmpty
            ? assignment
            : new CudaStatementGroupIr(AppendPrefix(source.Prefix, assignment), location);
    }

    private static CudaExpressionStatementIr CreateAssignmentStatement(
        string target,
        CudaValueIr source,
        Location location) => new(
            ValueExpression(source with
            {
                Code = $"{target} = {source.Code}",
                Effects = CudaEffectIr.Write,
                IsSimple = false
            }),
            location);

    private CudaExpressionIr LowerInstance(IInstanceReferenceOperation instance)
    {
        if (instance.ReferenceKind == InstanceReferenceKind.ImplicitReceiver && initializedObject is not null)
            return ReferenceExpression(initializedObject, instance.Type, instance.Syntax);
        if (function.IsConstructor)
        {
            return ReferenceExpression(
                "csharp2cuda_constructed",
                function.Symbol.ContainingType,
                instance.Syntax);
        }
        if (!function.HasInstance)
        {
            ReportUnsupported(instance.Syntax);
            return InvalidExpression(instance.Syntax);
        }
        return ValueExpression(new CudaValueIr(
            "*(csharp2cuda_this)",
            function.Symbol.ContainingType,
            CudaEffectIr.Read,
            true,
            instance.Syntax));
    }

    // Where a variable lies. The target of an assignment to an auto-property is a place too.
    private CudaPlaceIr LowerPlace(IOperation operation)
    {
        var place = LowerPlaceCore(operation);
        var holdsReadOnlyPointer = operation.Type is IPointerTypeSymbol && IsReadOnlyPointerExpression(operation);
        var isConst = operation.Kind switch
        {
            OperationKind.LocalReference =>
                ((ILocalReferenceOperation)operation).Local.RefKind is RefKind.In or RefKind.RefReadOnlyParameter,
            OperationKind.ParameterReference =>
                ((IParameterReferenceOperation)operation).Parameter.RefKind is RefKind.In or RefKind.RefReadOnlyParameter,
            OperationKind.ArrayElementReference => false,
            _ => CudaStorageAnalysis.IsConstInCuda(operation, function) || IsReadOnlyPlace(operation)
        };
        return place.HoldsReadOnlyPointer == holdsReadOnlyPointer && place.IsConst == isConst
            ? place
            : place with
            {
                HoldsReadOnlyPointer = holdsReadOnlyPointer,
                IsConst = isConst
            };
    }

    private CudaPlaceIr LowerPlaceCore(IOperation operation)
    {
        while (operation.Kind == OperationKind.Conversion &&
            ((IConversionOperation)operation).Conversion.IsIdentity)
        {
            operation = ((IConversionOperation)operation).Operand;
        }
        var syntaxKind = operation.Syntax.Kind();
        if (syntaxKind == SyntaxKind.PointerIndirectionExpression)
        {
            var address = Materialize(
                LowerOperation(GetSingleChildOperation(operation)),
                out var prefix);
            return new CudaPlaceIr(
                prefix,
                $"*({address.Code})",
                address.Code,
                operation.Type!,
                CudaEffectIr.Read,
                operation.Syntax);
        }
        switch (operation.Kind)
        {
            case OperationKind.LocalReference:
                return LowerLocalPlace((ILocalReferenceOperation)operation);
            case OperationKind.ParameterReference:
                return LowerParameterPlace((IParameterReferenceOperation)operation);
            case OperationKind.InstanceReference:
                if (TryLowerInstancePlace((IInstanceReferenceOperation)operation, out var instancePlace))
                    return instancePlace;
                break;
            case OperationKind.Parenthesized:
                return LowerPlaceCore(((IParenthesizedOperation)operation).Operand);
            case OperationKind.Invocation:
                if (IsVariable(operation))
                    return LowerReturnedPlace((IInvocationOperation)operation);
                break;
            case OperationKind.Conditional:
                if (operation is IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional)
                    return LowerConditionalPlace(conditional, whenFalse);
                break;
            case OperationKind.SimpleAssignment:
                if (operation is ISimpleAssignmentOperation { IsRef: true, Target: ILocalReferenceOperation target } assignment)
                {
                    var assigned = LowerSimpleAssignment(assignment);
                    var place = LowerPlaceCore(target);
                    return place with
                    {
                        Prefix = AppendPrefix(
                            assigned.Prefix,
                            new CudaExpressionStatementIr(
                                ValueExpression(assigned.Value),
                                assignment.Syntax.GetLocation()))
                    };
                }
                break;
            case OperationKind.FieldReference:
                return LowerFieldPlace((IFieldReferenceOperation)operation);
            case OperationKind.ArrayElementReference:
                return LowerElementPlace((IArrayElementReferenceOperation)operation);
            case OperationKind.ImplicitIndexerReference:
                {
                    var indexer = (IImplicitIndexerReferenceOperation)operation;
                    if (indexer.Argument.Kind != OperationKind.Range && IsVariable(indexer))
                        return LowerImplicitIndexerPlace(indexer);
                    break;
                }
            case OperationKind.InlineArrayAccess:
                return LowerInlineArrayAccessPlace((IInlineArrayAccessOperation)operation);
            case OperationKind.PropertyReference:
                if (TryLowerPropertyPlace((IPropertyReferenceOperation)operation, out var propertyPlace))
                    return propertyPlace;
                break;
            case OperationKind.None:
                if (syntaxKind == SyntaxKind.ElementAccessExpression)
                    return LowerPointerElementPlace(operation);
                break;
        }
        return UnsupportedPlace(operation);
    }

    private bool TryLowerInstancePlace(
        IInstanceReferenceOperation instance,
        [NotNullWhen(true)] out CudaPlaceIr? place)
    {
        if (instance.ReferenceKind == InstanceReferenceKind.ImplicitReceiver && initializedObject is not null)
        {
            place = new CudaPlaceIr(
                [],
                initializedObject,
                $"&({initializedObject})",
                instance.Type!,
                CudaEffectIr.Read,
                instance.Syntax);
            return true;
        }
        if (function.HasInstance)
        {
            place = new CudaPlaceIr(
                [],
                "*(csharp2cuda_this)",
                "csharp2cuda_this",
                function.Symbol.ContainingType,
                CudaEffectIr.Read,
                instance.Syntax);
            return true;
        }
        if (function.IsConstructor)
        {
            place = new CudaPlaceIr(
                [],
                "csharp2cuda_constructed",
                "&(csharp2cuda_constructed)",
                function.Symbol.ContainingType,
                CudaEffectIr.Read,
                instance.Syntax);
            return true;
        }
        place = null;
        return false;
    }

    private CudaPlaceIr UnsupportedPlace(IOperation operation)
    {
        var location = operation.Syntax.GetLocation();
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedSyntax,
            location,
            operation.Syntax.Kind().ToString()));
        return new CudaPlaceIr(
            [],
            "csharp2cuda_invalid",
            "nullptr",
            operation.Type ?? IntType,
            CudaEffectIr.None,
            location);
    }

    // A property is a place when it returns a reference, when it is stored as a field and as an element of a view.
    private bool TryLowerPropertyPlace(IPropertyReferenceOperation property, [NotNullWhen(true)] out CudaPlaceIr? place)
    {
        if (IsVariable(property) &&
            property.Property.GetMethod is { } getter &&
            plan.InvokedAccessor(property, getter, function) is { } resolvedGetter &&
            TryGetUserDefinedCall(resolvedGetter, out _, out var getterCall))
        {
            place = LowerReturnedPlace(property, resolvedGetter, getterCall);
        }
        else if (property.Instance is not null &&
            CudaFunctionsMetadata.TryGetBuiltInPropertyName(property.Property, out var builtInProperty))
        {
            RecordFunctionsTypeHeaders(ResolveType(property.Type));
            place = LowerBuiltInPropertyPlace(property, property.Instance, builtInProperty);
        }
        else if (property.Instance is not null && plan.TryGetProperty(property.Property, out var propertyPlan))
        {
            place = LowerStoredPropertyPlace(property, property.Instance, GetIdentifierCached(propertyPlan.Symbol));
        }
        else if (property.Property.IsIndexer &&
            property.Instance is not null &&
            property.Arguments.Length == 1 &&
            (IsVariable(property) || IsArrayViewIndexer(property)))
        {
            place = LowerIndexerPlace(property);
        }
        else
        {
            place = null;
        }
        return place is not null;
    }

    private CudaPlaceIr LowerBuiltInPropertyPlace(IPropertyReferenceOperation property, IOperation instance, string name)
    {
        ImmutableArray<CudaStatementIr> prefix;
        string access;
        var isConst = property.Property.ReturnsByRefReadonly;
        if (property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
        {
            access = $"({Materialize(LowerOperation(instance), out prefix).Code})->{name}";
        }
        else if (IsVariable(instance))
        {
            var owner = LowerPlace(instance);
            prefix = owner.Prefix;
            access = $"({owner.AccessCode}).{name}";
            isConst |= owner.IsConst;
        }
        else
        {
            access = $"({Materialize(LowerOperation(instance), out prefix).Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix,
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax)
        {
            IsConst = isConst
        };
    }

    private CudaPlaceIr LowerStoredPropertyPlace(IPropertyReferenceOperation property, IOperation instance, string name)
    {
        ImmutableArray<CudaStatementIr> prefix;
        string access;
        CudaPlaceIr? container = null;
        if (property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
        {
            access = $"({Materialize(LowerOperation(instance), out prefix).Code})->{name}";
        }
        else if (IsVariable(instance))
        {
            // A write must reach the variable, so its place is used and not a copy of its value.
            var owner = LowerPlace(instance);
            prefix = owner.Prefix;
            access = $"({owner.AccessCode}).{name}";
            container = owner;
        }
        else
        {
            access = $"({Materialize(LowerOperation(instance), out prefix).Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix,
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax)
        {
            Packed = PackedMember(property, container, name)
        };
    }

    // The variable that a call returns by ref; the call is made once.
    private CudaPlaceIr LowerReturnedPlace(IInvocationOperation invocation)
    {
        var called = LowerInvocation(invocation, preserveReference: true);
        var address = Materialize(
            called with { Value = called.Value with { PointsToReadOnly = invocation.TargetMethod.ReturnsByRefReadonly } },
            out var prefix).Code;
        return new CudaPlaceIr(
            prefix,
            $"*({address})",
            address,
            invocation.Type!,
            CudaEffectIr.Read,
            invocation.Syntax)
        {
            IsAddressPinned = true
        };
    }

    // The variable that a property or indexer returns by ref; the getter is called once.
    private CudaPlaceIr LowerReturnedPlace(
        IPropertyReferenceOperation property,
        IMethodSymbol getter,
        CudaCallPlan call)
    {
        var called = LowerPropertyGetterCall(property, getter, call);
        var pointerType = GetPointerType(ResolveType(property.Type)!);
        var value = called.Value with { Type = pointerType, PointsToReadOnly = getter.ReturnsByRefReadonly };
        var address = Materialize(called with { Value = value }, out var prefix).Code;
        return new CudaPlaceIr(
            prefix,
            $"*({address})",
            address,
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax)
        {
            IsAddressPinned = true
        };
    }

    private static bool IsGridConstantParameter(CudaFunctionPlan function, IParameterSymbol parameter) =>
        function.Kind == CudaFunctionKind.Global && parameter.RefKind == RefKind.In;

    private CudaPlaceIr LowerLocalPlace(ILocalReferenceOperation reference)
    {
        GetLocalPlaceCodes(reference.Local, out var accessCode, out var addressCode);
        return new CudaPlaceIr(
            [],
            accessCode,
            addressCode,
            reference.Type!,
            CudaEffectIr.Read,
            reference.Syntax);
    }

    private CudaPlaceIr LowerParameterPlace(IParameterReferenceOperation reference)
    {
        var parameter = reference.Parameter;
        var entry = GetParameterEntry(parameter, reference.Type);
        string addressCode;
        if (entry.AddressCode is { } cachedAddress)
        {
            addressCode = cachedAddress;
        }
        else
        {
            addressCode = $"&({entry.Code})";
            parameterCache![parameter] = entry with { AddressCode = addressCode };
        }
        return new CudaPlaceIr(
            [],
            entry.Code,
            addressCode,
            reference.Type!,
            CudaEffectIr.Read,
            reference.Syntax)
        {
            IsAddressPinned = entry.IsGridConstant
        };
    }

    private CudaPlaceIr LowerTupleFieldPlace(IFieldReferenceOperation field, string tupleFieldName)
    {
        if (field.Instance is null)
        {
            ReportUnsupported(field.Syntax);
            return new CudaPlaceIr(
                [],
                "csharp2cuda_invalid",
                "nullptr",
                field.Type!,
                CudaEffectIr.None,
                field.Syntax);
        }
        ImmutableArray<CudaStatementIr> tuplePrefix;
        string tupleAccess;
        if (IsVariable(field.Instance))
        {
            var instance = LowerPlace(field.Instance);
            tuplePrefix = instance.Prefix;
            tupleAccess = $"({instance.AccessCode}).{tupleFieldName}";
        }
        else
        {
            var instance = Materialize(LowerOperation(field.Instance), out tuplePrefix);
            tupleAccess = $"({instance.Code}).{tupleFieldName}";
        }
        return new CudaPlaceIr(
            tuplePrefix,
            tupleAccess,
            $"&({tupleAccess})",
            field.Type!,
            CudaEffectIr.Read,
            field.Syntax);
    }

    private CudaPlaceIr LowerFieldPlace(IFieldReferenceOperation field)
    {
        var fieldSymbol = field.Field;
        if (fieldSymbol.ContainingType.IsTupleType && TryGetTupleFieldName(fieldSymbol, out var tupleFieldName))
            return LowerTupleFieldPlace(field, tupleFieldName);
        var fieldInfo = GetInstanceFieldInfo(fieldSymbol);
        string name;
        if (fieldInfo.IsUnsupported)
        {
            ReportUnsupported(field.Syntax);
            name = "csharp2cuda_invalid";
        }
        else
        {
            name = fieldInfo.EmittedName!;
        }
        if (fieldInfo.IsExplicitLayout)
            return LowerExplicitFieldPlace(field);
        var fieldInstance = field.Instance;
        if (fieldInstance is null)
        {
            return new CudaPlaceIr(
                [],
                name,
                $"&({name})",
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax)
            {
                IsAddressPinned = fieldSymbol.IsStatic && plan.TryGetDeviceVariable(fieldSymbol, out _)
            };
        }
        ImmutableArray<CudaStatementIr> prefix;
        string access;
        CudaPlaceIr? container = null;
        if (IsPointerMemberAccess(field))
        {
            var instance = Materialize(LowerOperation(fieldInstance), out prefix);
            access = $"({instance.Code})->{name}";
        }
        else if (IsPointerIndirection(fieldInstance))
        {
            var instance = Materialize(
                LowerOperation(GetSingleChildOperation(fieldInstance)),
                out prefix);
            access = $"({instance.Code})->{name}";
        }
        else if (IsVariable(fieldInstance) || IsFieldOfFreshValue(fieldInstance))
        {
            var instance = LowerPlace(fieldInstance);
            prefix = instance.Prefix;
            access = $"({instance.AccessCode}).{name}";
            // this is a pointer already, so a misaligned member of it needs no other one.
            container = fieldInstance.Kind == OperationKind.InstanceReference ? null : instance;
        }
        else
        {
            var instance = Materialize(LowerOperation(fieldInstance), out prefix);
            access = $"({instance.Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix,
            access,
            $"&({access})",
            field.Type!,
            CudaEffectIr.Read,
            field.Syntax)
        {
            Packed = PackedMember(field, container, name)
        };
    }

    private CudaPackedMember? PackedMember(IOperation member, CudaPlaceIr? container, string name) =>
        IsMisaligned(member) ? new CudaPackedMember(container, name, member.Syntax) : null;

    // PTX needs every access aligned to its size; .NET on x64 does not. Pack alone does not decide: an int that a
    // Pack = 4 struct holds lies where an int must.
    private bool IsMisaligned(IOperation operation) =>
        TryGetMemberAlignment(operation, out var actual, out var needed) && actual < needed;

    private bool TryGetMemberAlignment(IOperation operation, out int actual, out int needed)
    {
        operation = UnwrapIdentityAndParens(operation);
        actual = needed = 0;
        if (TryGetInlineArray(operation, out var array))
            return TryGetElementAlignment(array, out actual, out needed);
        var (member, instance) = operation switch
        {
            IFieldReferenceOperation field => ((ISymbol)field.Field, field.Instance),
            IPropertyReferenceOperation property => (property.Property, property.Instance),
            _ => (null, null)
        };
        if (member is null || instance is null || !TryGetFieldLayout(member, out var layout, out var place))
            return false;

        // A struct that is not itself a member lies as its own layout asks.
        var holder = TryGetMemberAlignment(instance, out var outer, out _) ? outer : layout.Alignment;
        actual = GetPlacedAlignment(holder, place);
        needed = place.TypeAlignment;
        return true;
    }

    private static int GetPlacedAlignment(int holder, CudaFieldLayout place) =>
        place.Offset == 0 ? holder : Math.Min(holder, place.Offset & -place.Offset);

    private bool TryGetFieldLayout(ISymbol member, out CudaStructLayout layout, out CudaFieldLayout field)
    {
        if (fieldLayouts is not null && fieldLayouts.TryGetValue(member, out var cached))
        {
            if (cached is { } cachedHit)
            {
                layout = cachedHit.Layout;
                field = cachedHit.Field;
                return true;
            }
            layout = null!;
            field = null!;
            return false;
        }
        (CudaStructLayout Layout, CudaFieldLayout Field)? resolved = null;
        if (plan.TryGetStruct(member.ContainingType, out var structure) && structure.Layout is { } found)
        {
            CudaFieldLayout? match = null;
            foreach (var item in found.Fields)
            {
                if (SymbolEqualityComparer.Default.Equals(item.Member.Symbol, member))
                {
                    match = item;
                    break;
                }
            }
            resolved = match is null ? null : (found, match);
        }
        (fieldLayouts ??= new(ReferenceEqualityComparer.Instance))[member] = resolved;
        if (resolved is { } hit)
        {
            layout = hit.Layout;
            field = hit.Field;
            return true;
        }
        layout = null!;
        field = null!;
        return false;
    }

    // The elements lie one size apart from where the array starts, whichever the index is.
    private bool TryGetElementAlignment(IFieldReferenceOperation array, out int actual, out int needed)
    {
        if (!TryGetMemberAlignment(array, out actual, out needed) ||
            !TryGetFieldLayout(array.Field, out _, out var field))
        {
            return false;
        }
        var stride = field.Size / field.Member.InlineArrayLength;
        actual = Math.Min(actual, stride & -stride);
        return true;
    }

    // The inline array whose element the operation is, for an operation that is one.
    private bool TryGetInlineArray(IOperation element, out IFieldReferenceOperation array)
    {
        array = null!;
        if (!IsPointerElement(element))
            return false;
        var target = element.ChildOperations.Count == 2
            ? GetFirstChildOperation(element)
            : element.Syntax is ElementAccessExpressionSyntax syntax
                ? GetOperation(syntax.Expression)
                : null;
        if (target is not IFieldReferenceOperation reference || !IsInlineArrayMember(reference))
            return false;
        array = reference;
        return true;
    }

    // An element of a misaligned inline array is named through the array, so no pointer to it or to the array is made.
    private CudaPlaceIr LowerMisalignedElementPlace(IOperation element, IFieldReferenceOperation array)
    {
        PrefixBuffer prefix = default;
        IOperation? indexOperation;
        if (element.ChildOperations.Count == 2)
        {
            GetTwoChildOperations(element, out _, out var secondChild);
            indexOperation = secondChild;
        }
        else
        {
            indexOperation = element.Syntax is ElementAccessExpressionSyntax elementSyntax
                ? GetOperation(elementSyntax.ArgumentList.Arguments[0].Expression)
                : null;
        }
        string holderAccess;
        CudaPlaceIr? packedContainer = null;
        if (indexOperation is not null &&
            OperandOrder.CanChange(OperandOrder.Analyze(array), OperandOrder.Analyze(indexOperation)) &&
            TryBindPackedPointerInlineArray(array, ref prefix, IsReadOnlyPlace(array), out var pinnedAccess))
        {
            holderAccess = pinnedAccess;
        }
        else
        {
            var holder = LowerPlace(array);
            prefix.AddRange(holder.Prefix);
            holderAccess = holder.AccessCode;
            packedContainer = holder;
        }
        var index = Materialize(
            element.ChildOperations.Count == 2
                ? LowerOperation(indexOperation!)
                : LowerExpression(((ElementAccessExpressionSyntax)element.Syntax).ArgumentList.Arguments[0].Expression),
            ref prefix);
        var access = $"({holderAccess})[{index.Code}]";
        var type = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type!;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            type,
            CudaEffectIr.Read,
            element.Syntax)
        {
            Packed = IsMisaligned(element)
                ? new CudaPackedMember(packedContainer, $"[{index.Code}]", element.Syntax) { IsElement = true }
                : null
        };
    }

    private bool TryBindPackedPointerInlineArray(
        IOperation collectionOperation,
        ref PrefixBuffer initializers,
        bool readOnly,
        out string accessPath)
    {
        accessPath = string.Empty;
        var fields = new List<string>();
        var current = UnwrapIdentityAndParens(collectionOperation);
        IOperation? pointerOperation = null;
        while (current is IFieldReferenceOperation field)
        {
            if (field.Instance is null ||
                plan.TryGetExplicitFieldLayout(field.Field, out _, out _) ||
                IsInlineArrayElementField(field.Field) ||
                !plan.TryGetIdentifier(field.Field, out var fieldName))
            {
                return false;
            }
            fields.Add(fieldName);
            if (TryGetPointerBase(field, out var basePointer))
            {
                pointerOperation = basePointer;
                break;
            }
            current = UnwrapIdentityAndParens(field.Instance);
        }
        if (pointerOperation is null ||
            ResolveType(pointerOperation.Type) is not IPointerTypeSymbol pointerType)
        {
            return false;
        }
        var loweredPointer = LowerOperation(pointerOperation);
        initializers.AddRange(loweredPointer.Prefix);
        var pointerIsConst = readOnly || loweredPointer.Value.PointsToReadOnly;
        var pointeeTypeName = FormatType(
            pointerType.PointedAtType,
            false,
            pointerOperation.Syntax);
        var temp = DeclareTemporary(
            pointerIsConst ? $"const {pointeeTypeName}*" : $"{pointeeTypeName}*",
            loweredPointer.Value with { PointsToReadOnly = pointerIsConst },
            ref initializers);
        var path = $"({temp.Code})->{fields[^1]}";
        for (var index = fields.Count - 2; index >= 0; index--)
            path = $"({path}).{fields[index]}";
        accessPath = path;
        return true;
    }

    private static bool TryGetPointerBase(
        IFieldReferenceOperation field,
        [NotNullWhen(true)] out IOperation? pointerOperation)
    {
        if (field.Instance is not { } instance)
        {
            pointerOperation = null;
            return false;
        }
        if (IsPointerMemberAccess(field))
        {
            if (instance.Type is IPointerTypeSymbol)
            {
                pointerOperation = instance;
            }
            else if (instance.ChildOperations.Count > 0)
            {
                pointerOperation = GetFirstChildOperation(instance);
            }
            else
            {
                pointerOperation = null;
                return false;
            }
            return true;
        }
        if (IsPointerIndirection(instance) && instance.ChildOperations.Count > 0)
        {
            pointerOperation = GetFirstChildOperation(instance);
            return true;
        }
        pointerOperation = null;
        return false;
    }

    private static IOperation UnwrapIdentityAndParens(IOperation operation)
    {
        while (true)
        {
            if (operation.Kind == OperationKind.Conversion &&
                ((IConversionOperation)operation).Conversion.IsIdentity)
            {
                operation = ((IConversionOperation)operation).Operand;
            }
            else if (operation.Kind == OperationKind.Parenthesized)
            {
                operation = ((IParenthesizedOperation)operation).Operand;
            }
            else
            {
                return operation;
            }
        }
    }

    // The one rule for an address that leaves the expression: none may point to a misaligned member.
    private void RefuseMisaligned(CudaPlaceIr place)
    {
        if (place.Packed is { } packed)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.MisalignedAddress,
                packed.Syntax.GetLocation(),
                packed.Syntax.ToString()));
        }
    }

    private string EscapingAddress(CudaPlaceIr place)
    {
        RefuseMisaligned(place);
        return place.AddressCode;
    }

    private static bool TryGetTupleFieldName(IFieldSymbol field, out string name)
    {
        name = string.Empty;
        if (!field.ContainingType.IsTupleType)
            return false;
        var canonicalName = field.CorrespondingTupleField?.Name ?? field.Name;
        if (!canonicalName.StartsWith("Item", StringComparison.Ordinal) ||
            !int.TryParse(
                canonicalName.AsSpan("Item".Length),
                NumberStyles.None,
                CultureInfo.InvariantCulture,
                out var index) ||
            index is < 1 or > 7)
        {
            return false;
        }
        name = $"item{index}";
        return true;
    }

    private CudaPlaceIr LowerExplicitFieldPlace(IFieldReferenceOperation field)
    {
        if (field.Instance is null ||
            !plan.TryGetExplicitFieldLayout(field.Field, out var structure, out var layout) ||
            !plan.TryGetField(field.Field, out var fieldPlan))
        {
            ReportUnsupported(field.Syntax);
            return new CudaPlaceIr(
                [],
                "csharp2cuda_invalid",
                "nullptr",
                field.Type!,
                CudaEffectIr.None,
                field.Syntax);
        }

        if (CudaEmissionPlan.IsUnionStruct(structure))
        {
            ImmutableArray<CudaStatementIr> unionPrefix;
            var name = GetIdentifierCached(field.Field);
            string access;
            if (field.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
            {
                access = $"({Materialize(LowerOperation(field.Instance), out unionPrefix).Code})->{name}";
            }
            else if (IsVariable(field.Instance))
            {
                var owner = LowerPlace(field.Instance);
                unionPrefix = owner.Prefix;
                access = $"({owner.AccessCode}).{name}";
            }
            else
            {
                access = $"({Materialize(LowerOperation(field.Instance), out unionPrefix).Code}).{name}";
            }
            return new CudaPlaceIr(
                unionPrefix,
                access,
                $"&({access})",
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax);
        }

        // Explicit layout is read and written through a typed pointer, so a misaligned field has no translation.
        if (IsMisaligned(field))
            ReportUnsupported(field.Syntax);

        PrefixBuffer prefix = default;
        var instanceAddress = LowerInstanceAddress(field.Instance, ref prefix);
        var byteAddress =
            $"((unsigned char*)({instanceAddress}) + {layout.Offset.ToString(CultureInfo.InvariantCulture)})";
        if (fieldPlan.InlineArrayLength > 0)
        {
            var pointerType = FormatType(fieldPlan.ElementType, false, field.Syntax) + "*";
            var address = $"(({pointerType})({byteAddress}))";
            return new CudaPlaceIr(
                prefix.ToImmutable(),
                address,
                address,
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax);
        }

        var typeName = FormatType(field.Type!, false, field.Syntax);
        var typedAddress = $"(({typeName}*)({byteAddress}))";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            $"*({typedAddress})",
            typedAddress,
            field.Type!,
            CudaEffectIr.Read,
            field.Syntax);
    }

    private CudaPlaceIr LowerElementPlace(IArrayElementReferenceOperation element)
    {
        if (element.Indices.Length != 1)
        {
            ReportUnsupported(element.Syntax);
            return new CudaPlaceIr(
                [],
                "csharp2cuda_invalid",
                "nullptr",
                element.Type!,
                CudaEffectIr.None,
                element.Syntax);
        }
        var indexOperation = element.Indices[0];
        CudaConstantArrayPlan? constantArray = null;
        CudaExpressionIr targetExpression;
        if (hasConstantArrays &&
            indexOperation.Kind != OperationKind.Range &&
            element.ArrayReference.Kind == OperationKind.FieldReference &&
            ((IFieldReferenceOperation)element.ArrayReference).Field is { IsStatic: true } staticField &&
            plan.TryGetConstantArray(staticField, out var foundConstant))
        {
            constantArray = foundConstant;
            targetExpression = ReferenceExpression(
                foundConstant.EmittedName,
                staticField.Type,
                element.ArrayReference.Syntax,
                CudaViewMutability.ReadOnly);
        }
        else
        {
            targetExpression = LowerOperation(element.ArrayReference);
        }
        PrefixBuffer prefix = default;
        prefix.AddRange(targetExpression.Prefix);
        var target = targetExpression.Value;
        if (target.Type is IPointerTypeSymbol)
            target = MaterializeValue(target, ref prefix);
        var index = constantArray is not null
            ? LowerConstantArrayIndex(indexOperation, constantArray, target, ref prefix)
            : LowerIndexArgument(indexOperation, target, ref prefix);
        var access = $"({target.Code})[{index.Code}]";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            element.Type!,
            CudaEffectIr.Read,
            element.Syntax)
        {
            ViewMutability = target.ViewMutability
        };
    }

    private CudaPlaceIr LowerImplicitIndexerPlace(IImplicitIndexerReferenceOperation indexer)
    {
        PrefixBuffer prefix = default;
        var target = Materialize(LowerOperation(indexer.Instance), ref prefix);
        if (!plan.IsArrayViewType(indexer.Instance.Type))
            ReportUnsupported(indexer.Syntax);
        var argument = LowerIndexArgument(indexer.Argument, target, ref prefix);
        var access = $"({target.Code})[{argument.Code}]";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            indexer.Type!,
            CudaEffectIr.Read,
            indexer.Syntax)
        {
            ViewMutability = target.ViewMutability
        };
    }

    private CudaPlaceIr LowerInlineArrayAccessPlace(IInlineArrayAccessOperation access)
    {
        if (plan.IsSpanType(access.Type, out _))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InlineArraySpanConversion,
                access.Syntax.GetLocation(),
                access.Syntax.ToString()));
            return InvalidInlineArrayPlace(access);
        }
        if (!plan.TryGetInlineArray(
                ResolveType(access.Instance.Type),
                out var element,
                out var length))
        {
            ReportUnsupported(access.Syntax);
            return InvalidInlineArrayPlace(access);
        }

        PrefixBuffer prefix = default;
        string instanceCode;
        if (IsVariable(access.Instance))
        {
            if (IsMisaligned(access.Instance) &&
                OperandOrder.CanChange(
                    OperandOrder.Analyze(access.Instance),
                    OperandOrder.Analyze(access.Argument)) &&
                TryBindPackedPointerInlineArray(
                    access.Instance,
                    ref prefix,
                    IsReadOnlyPlace(access.Instance),
                    out var pinnedAccess))
            {
                instanceCode = pinnedAccess;
            }
            else
            {
                var instance = LowerPlace(access.Instance);
                prefix.AddRange(instance.Prefix);
                instanceCode = instance.AccessCode;
            }
        }
        else
        {
            instanceCode = Materialize(LowerOperation(access.Instance), ref prefix).Code;
        }
        var lengthCode = length.ToString(CultureInfo.InvariantCulture);
        var indexCode = LowerInlineArrayIndex(access.Argument, lengthCode, ref prefix);
        var elementAccess =
            $"({instanceCode}).{GetIdentifierCached(element.Symbol)}" +
            $"[csharp2cuda_inline_index({indexCode}, {lengthCode})]";
        plan.UsesInlineArrayIndex = true;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            elementAccess,
            $"&({elementAccess})",
            access.Type!,
            CudaEffectIr.Read | CudaEffectIr.Trap,
            access.Syntax);
    }

    private static CudaPlaceIr InvalidInlineArrayPlace(IInlineArrayAccessOperation access) => new(
        [],
        "csharp2cuda_invalid",
        "nullptr",
        access.Type!,
        CudaEffectIr.None,
        access.Syntax);

    private string LowerInlineArrayIndex(
        IOperation argument,
        string lengthCode,
        ref PrefixBuffer prefix)
    {
        while (argument is IConversionOperation conversion && plan.IsIndexType(conversion.Type))
            argument = conversion.Operand;
        if (argument is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEnd)
        {
            var value = Materialize(LowerOperation(fromEnd.Operand), ref prefix);
            return $"csharp2cuda_index_from_end({lengthCode}, {value.Code})";
        }
        return Materialize(LowerOperation(argument), ref prefix).Code;
    }

    private CudaPlaceIr LowerIndexerPlace(IPropertyReferenceOperation property)
    {
        var target = Materialize(LowerOperation(property.Instance!), out var targetPrefix);
        var index = Materialize(LowerOperation(property.Arguments[0].Value), out var indexPrefix);
        var access = $"({target.Code})[{index.Code}]";
        return new CudaPlaceIr(
            ConcatPrefix(targetPrefix, indexPrefix),
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax)
        {
            ViewMutability = target.ViewMutability
        };
    }

    private bool IsArrayViewIndexer(IPropertyReferenceOperation property) =>
        property.Property.IsIndexer &&
        property.Instance is not null &&
        property.Arguments.Length == 1 &&
        plan.IsArrayViewType(property.Instance.Type);

    private CudaPlaceIr LowerPointerElementPlace(IOperation element)
    {
        CudaExpressionIr targetExpression;
        CudaExpressionIr indexExpression;
        if (TryGetTwoChildOperations(element, out var targetOperation, out var indexOperation))
        {
            if (targetOperation is IFieldReferenceOperation array &&
                IsInlineArrayMember(array) &&
                IsMisaligned(array))
            {
                return LowerMisalignedElementPlace(element, array);
            }
            targetExpression = LowerOperation(targetOperation);
            indexExpression = LowerOperation(indexOperation);
        }
        else if (TryGetInlineArray(element, out var fallbackArray) && IsMisaligned(fallbackArray))
        {
            return LowerMisalignedElementPlace(element, fallbackArray);
        }
        else if (element.Syntax is ElementAccessExpressionSyntax syntax &&
            syntax.ArgumentList.Arguments.Count == 1)
        {
            targetExpression = LowerExpression(syntax.Expression);
            indexExpression = LowerExpression(syntax.ArgumentList.Arguments[0].Expression);
        }
        else
        {
            ReportUnsupported(element.Syntax);
            return new CudaPlaceIr(
                [],
                "csharp2cuda_invalid",
                "nullptr",
                IntType,
                CudaEffectIr.None,
                element.Syntax);
        }
        var target = Materialize(targetExpression, out var targetPrefix);
        var index = Materialize(indexExpression, out var indexPrefix);
        var access = $"({target.Code})[{index.Code}]";
        var elementType = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type ?? IntType;
        return new CudaPlaceIr(
            ConcatPrefix(targetPrefix, indexPrefix),
            access,
            $"&({access})",
            elementType,
            CudaEffectIr.Read,
            element.Syntax);
    }

    private static ImmutableArray<CudaStatementIr> ConcatPrefix(
        ImmutableArray<CudaStatementIr> first,
        ImmutableArray<CudaStatementIr> second)
    {
        if (first.IsEmpty)
            return second;
        if (second.IsEmpty)
            return first;
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(first.Length + second.Length);
        builder.AddRange(first);
        builder.AddRange(second);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> ConcatPrefix(
        ImmutableArray<CudaStatementIr> first,
        ImmutableArray<CudaStatementIr> second,
        ImmutableArray<CudaStatementIr> third)
    {
        if (first.IsEmpty)
            return ConcatPrefix(second, third);
        if (second.IsEmpty)
            return ConcatPrefix(first, third);
        if (third.IsEmpty)
            return ConcatPrefix(first, second);
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(first.Length + second.Length + third.Length);
        builder.AddRange(first);
        builder.AddRange(second);
        builder.AddRange(third);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> AppendPrefix(
        ImmutableArray<CudaStatementIr> prefix,
        CudaStatementIr statement)
    {
        if (prefix.IsEmpty)
            return [statement];
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(prefix.Length + 1);
        builder.AddRange(prefix);
        builder.Add(statement);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> AppendPrefix(
        ImmutableArray<CudaStatementIr> prefix,
        CudaStatementIr firstStatement,
        CudaStatementIr secondStatement)
    {
        if (prefix.IsEmpty)
            return [firstStatement, secondStatement];
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(prefix.Length + 2);
        builder.AddRange(prefix);
        builder.Add(firstStatement);
        builder.Add(secondStatement);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> ConcatPrefixAndAppend(
        ImmutableArray<CudaStatementIr> first,
        ImmutableArray<CudaStatementIr> second,
        CudaStatementIr statement)
    {
        if (first.IsEmpty)
            return AppendPrefix(second, statement);
        if (second.IsEmpty)
            return AppendPrefix(first, statement);
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(first.Length + second.Length + 1);
        builder.AddRange(first);
        builder.AddRange(second);
        builder.Add(statement);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> PrependPrefix(
        CudaStatementIr statement,
        ImmutableArray<CudaStatementIr> tail)
    {
        if (tail.IsEmpty)
            return [statement];
        var builder = ImmutableArray.CreateBuilder<CudaStatementIr>(tail.Length + 1);
        builder.Add(statement);
        builder.AddRange(tail);
        return builder.MoveToImmutable();
    }

    private static ImmutableArray<CudaStatementIr> FinishBuilder(ImmutableArray<CudaStatementIr>.Builder builder) =>
        builder.Count == builder.Capacity ? builder.MoveToImmutable() : builder.ToImmutable();

    private struct PrefixBuffer
    {
        private ImmutableArray<CudaStatementIr> single;
        private ImmutableArray<CudaStatementIr>.Builder? builder;

        public void AddRange(ImmutableArray<CudaStatementIr> statements)
        {
            if (statements.IsEmpty)
                return;
            if (builder is not null)
            {
                builder.AddRange(statements);
                return;
            }
            if (single.IsDefaultOrEmpty)
            {
                single = statements;
                return;
            }
            builder = ImmutableArray.CreateBuilder<CudaStatementIr>(single.Length + statements.Length);
            builder.AddRange(single);
            builder.AddRange(statements);
            single = default;
        }

        public void Add(CudaStatementIr statement)
        {
            if (builder is not null)
            {
                builder.Add(statement);
                return;
            }
            if (single.IsDefaultOrEmpty)
            {
                single = [statement];
                return;
            }
            builder = ImmutableArray.CreateBuilder<CudaStatementIr>(single.Length + 1);
            builder.AddRange(single);
            builder.Add(statement);
            single = default;
        }

        public ImmutableArray<CudaStatementIr>.Builder ToBuilder()
        {
            if (builder is not null)
                return builder;
            if (single.IsDefaultOrEmpty)
            {
                builder = ImmutableArray.CreateBuilder<CudaStatementIr>();
                return builder;
            }
            builder = ImmutableArray.CreateBuilder<CudaStatementIr>(single.Length);
            builder.AddRange(single);
            single = default;
            return builder;
        }

        public readonly ImmutableArray<CudaStatementIr> ToImmutable()
        {
            if (builder is not null)
                return FinishBuilder(builder);
            return single.IsDefault ? [] : single;
        }
    }

    private CudaValueIr Materialize(
        CudaExpressionIr expression,
        out ImmutableArray<CudaStatementIr> prefix)
    {
        var value = ResolveValueType(expression.Value);
        if (value.Type is null || !NeedsMaterialization(value))
        {
            prefix = expression.Prefix;
            return value;
        }
        var name = NewTemporaryName();
        var declaration = new CudaVariableDeclarationStatementIr(
            TemporaryTypeName(value.Type, value),
            name,
            value,
            false,
            value.Location);
        prefix = AppendPrefix(expression.Prefix, declaration);
        return new CudaValueIr(
            name,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Location)
        {
            ViewMutability = value.ViewMutability,
            PointsToReadOnly = value.PointsToReadOnly
        };
    }

    private CudaValueIr Materialize(
        CudaExpressionIr expression,
        ref PrefixBuffer prefix)
    {
        prefix.AddRange(expression.Prefix);
        return MaterializeValue(expression.Value, ref prefix);
    }

    private CudaValueIr Materialize(
        CudaExpressionIr expression,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (!expression.Prefix.IsEmpty)
            prefix.AddRange(expression.Prefix);
        return MaterializeValue(expression.Value, prefix);
    }

    private CudaValueIr MaterializeValue(
        CudaValueIr value,
        ref PrefixBuffer prefix)
    {
        value = ResolveValueType(value);
        if (value.Type is null || !NeedsMaterialization(value))
            return value;
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, ref prefix);
    }

    private CudaValueIr MaterializeValue(
        CudaValueIr value,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        value = ResolveValueType(value);
        if (value.Type is null || !NeedsMaterialization(value))
            return value;
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, prefix);
    }

    private static bool NeedsMaterialization(CudaValueIr value) =>
        value.Type is not null &&
        value.Type.SpecialType != SpecialType.System_Void &&
        value.Effects != CudaEffectIr.None &&
        !(value.IsSimple && value.Effects == CudaEffectIr.Read);

    private CudaValueIr ResolveValueType(CudaValueIr value)
    {
        if (!hasTypeParameters || value.Type is null)
            return value;
        var resolvedType = ResolveType(value.Type);
        return resolvedType is not null &&
            !ReferenceEquals(resolvedType, value.Type) &&
            !SymbolEqualityComparer.Default.Equals(resolvedType, value.Type)
            ? value with { Type = resolvedType }
            : value;
    }

    private string TemporaryTypeName(ITypeSymbol type, CudaValueIr value) =>
        FormatType(
            type,
            value.ViewMutability == CudaViewMutability.ReadOnly ||
                value.PointsToReadOnly && type is IPointerTypeSymbol,
            value.Location);

    private CudaValueIr DeclareTemporary(
        string typeName,
        CudaValueIr value,
        ref PrefixBuffer prefix)
    {
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            typeName,
            name,
            value,
            false,
            value.Location));
        return new CudaValueIr(
            name,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Location)
        {
            ViewMutability = value.ViewMutability,
            PointsToReadOnly = value.PointsToReadOnly
        };
    }

    private CudaValueIr DeclareTemporary(
        string typeName,
        CudaValueIr value,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            typeName,
            name,
            value,
            false,
            value.Location));
        return new CudaValueIr(
            name,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Location)
        {
            ViewMutability = value.ViewMutability,
            PointsToReadOnly = value.PointsToReadOnly
        };
    }

    private sealed class OperandSlot
    {
        public OperandSlot(IOperation operation, CudaValueIr value)
        {
            Operation = operation;
            Value = value;
        }

        public OperandSlot(IOperation operation, string fixedCode)
        {
            Operation = operation;
            FixedCode = fixedCode;
            Value = new CudaValueIr(fixedCode, null, CudaEffectIr.None, true, Location.None);
        }

        public IOperation Operation { get; }

        public CudaValueIr Value { get; set; }

        public CudaOperandAccess? Access { get; set; }

        public string? FixedCode { get; }

        public string Code => FixedCode ?? Value.Code;
    }

    private CudaOperandOrderAnalysis? operandOrder;

    private CudaOperandOrderAnalysis OperandOrder => operandOrder ??= new(plan, function);

    // C# reads operands from left to right. An operand lowered to a text that is read later (a variable, a pure
    // expression over variables) is copied to a temporary before a later operand that can write what it reads.
    private OperandSlot AddOperand(
        List<OperandSlot> earlier,
        IOperation operation,
        ref PrefixBuffer prefix)
    {
        PinEarlierOperands(earlier, operation, ref prefix);
        var slot = new OperandSlot(operation, Materialize(LowerOperation(operation), ref prefix));
        earlier.Add(slot);
        return slot;
    }

    // Evaluates the arguments in the order written, as C# does, and returns them in the order of the parameters.
    private OperandSlot[] AddArgumentsByParameter(
        ImmutableArray<IArgumentOperation> arguments,
        ref PrefixBuffer prefix,
        bool skipDefaultArguments = false)
    {
        var ordered = OrderArgumentsBySource(arguments, skipDefaultArguments);
        if (ordered.Length == 0)
            return [];
        var earlier = new List<OperandSlot>(ordered.Length);
        var entries = new (int Ordinal, OperandSlot Slot)[ordered.Length];
        for (var index = 0; index < ordered.Length; index++)
        {
            var argument = ordered[index];
            entries[index] = (
                argument.Parameter?.Ordinal ?? int.MaxValue,
                AddOperand(earlier, argument.Value, ref prefix));
        }
        // Stable insertion sort by parameter ordinal, matching Enumerable.OrderBy.
        for (var index = 1; index < entries.Length; index++)
        {
            var current = entries[index];
            var position = index - 1;
            while (position >= 0 && entries[position].Ordinal > current.Ordinal)
            {
                entries[position + 1] = entries[position];
                position--;
            }
            entries[position + 1] = current;
        }
        var slots = new OperandSlot[entries.Length];
        for (var index = 0; index < entries.Length; index++)
            slots[index] = entries[index].Slot;
        return slots;
    }

    private static ImmutableArray<IArgumentOperation> OrderArgumentsBySource(
        ImmutableArray<IArgumentOperation> arguments,
        bool skipDefaultArguments = false)
    {
        if (arguments.IsEmpty)
            return [];
        if (arguments.Length == 1)
        {
            return skipDefaultArguments && arguments[0].ArgumentKind == ArgumentKind.DefaultValue
                ? []
                : arguments;
        }
        if (!skipDefaultArguments && arguments.Length == 2)
        {
            return arguments[0].Syntax.SpanStart <= arguments[1].Syntax.SpanStart
                ? arguments
                : [arguments[1], arguments[0]];
        }
        var nonDefaultCount = 0;
        var inSourceOrder = true;
        var previousStart = int.MinValue;
        foreach (var argument in arguments)
        {
            if (skipDefaultArguments && argument.ArgumentKind == ArgumentKind.DefaultValue)
                continue;
            nonDefaultCount++;
            var start = argument.Syntax.SpanStart;
            if (start < previousStart)
                inSourceOrder = false;
            previousStart = start;
        }
        if (nonDefaultCount == 0)
            return [];
        if (nonDefaultCount == arguments.Length && inSourceOrder)
            return arguments;
        var ordered = new IArgumentOperation[nonDefaultCount];
        if (nonDefaultCount == arguments.Length)
        {
            arguments.CopyTo(ordered);
        }
        else
        {
            var target = 0;
            foreach (var argument in arguments)
            {
                if (argument.ArgumentKind != ArgumentKind.DefaultValue)
                    ordered[target++] = argument;
            }
        }
        if (!inSourceOrder)
            SortArgumentsBySpanStart(ordered);
        return ImmutableCollectionsMarshal.AsImmutableArray(ordered);
    }

    private static void SortArgumentsBySpanStart(IArgumentOperation[] ordered)
    {
        for (var index = 1; index < ordered.Length; index++)
        {
            var current = ordered[index];
            var start = current.Syntax.SpanStart;
            var position = index - 1;
            while (position >= 0 && ordered[position].Syntax.SpanStart > start)
            {
                ordered[position + 1] = ordered[position];
                position--;
            }
            ordered[position + 1] = current;
        }
    }

    private static string?[] FilterTemplateArguments(
        string?[] arguments,
        int argumentOffset,
        ImmutableArray<int> templateOrdinals)
    {
        var kept = 0;
        for (var index = 0; index < arguments.Length; index++)
        {
            if (!templateOrdinals.Contains(index - argumentOffset))
                kept++;
        }
        var result = new string?[kept];
        var target = 0;
        for (var index = 0; index < arguments.Length; index++)
        {
            if (!templateOrdinals.Contains(index - argumentOffset))
                result[target++] = arguments[index];
        }
        return result;
    }

    private OperandSlot AddArgumentOperand(
        List<OperandSlot> earlier,
        IOperation operation,
        IParameterSymbol parameter,
        ref PrefixBuffer prefix)
    {
        PinEarlierOperands(earlier, operation, ref prefix);
        RejectScopedAtomicRefArgument(operation, parameter);
        if (parameter.RefKind == RefKind.None)
            RejectReadOnlyArgument(operation, parameter);
        var slot = parameter.RefKind == RefKind.None
            ? new OperandSlot(operation, Materialize(LowerOperation(operation), ref prefix))
            : new OperandSlot(operation, LowerCallArgument(operation, parameter, ref prefix));
        earlier.Add(slot);
        return slot;
    }

    private bool IsPureCallCached(IMethodSymbol method)
    {
        var cache = pureCallCache ??= new Dictionary<IMethodSymbol, bool>(ReferenceEqualityComparer.Instance);
        if (cache.TryGetValue(method, out var pure))
            return pure;
        pure = plan.IsPureCall(method);
        cache[method] = pure;
        return pure;
    }

    private static bool IsDirectNonWritingLeaf(IOperation operation) => operation.Kind switch
    {
        OperationKind.Literal or
        OperationKind.LocalReference or
        OperationKind.ParameterReference or
        OperationKind.InstanceReference or
        OperationKind.DefaultValue or
        OperationKind.SizeOf or
        OperationKind.TypeOf or
        OperationKind.Discard => true,
        OperationKind.FieldReference => ((IFieldReferenceOperation)operation).Instance is null,
        _ => false
    };

    private bool MayOperationWrite(IOperation operation)
    {
        while (true)
        {
            switch (operation.Kind)
            {
                case OperationKind.Literal:
                case OperationKind.LocalReference:
                case OperationKind.ParameterReference:
                case OperationKind.InstanceReference:
                case OperationKind.DefaultValue:
                case OperationKind.SizeOf:
                case OperationKind.TypeOf:
                case OperationKind.Discard:
                    return false;
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    continue;
                case OperationKind.Argument:
                    operation = ((IArgumentOperation)operation).Value;
                    continue;
                case OperationKind.AddressOf:
                    operation = ((IAddressOfOperation)operation).Reference;
                    continue;
                case OperationKind.Conversion:
                    {
                        var conversion = (IConversionOperation)operation;
                        if (conversion.OperatorMethod is not null ||
                            conversion.Operand.Type is INamedTypeSymbol { IsTupleType: true })
                        {
                            return true;
                        }
                        operation = conversion.Operand;
                        continue;
                    }
                case OperationKind.Unary:
                    {
                        var unary = (IUnaryOperation)operation;
                        if (unary.OperatorMethod is not null)
                            return true;
                        operation = unary.Operand;
                        continue;
                    }
                case OperationKind.FieldReference:
                    {
                        var field = (IFieldReferenceOperation)operation;
                        if (field.Instance is null)
                            return false;
                        operation = field.Instance;
                        continue;
                    }
                case OperationKind.ArrayElementReference:
                    {
                        var element = (IArrayElementReferenceOperation)operation;
                        if (element.Indices.Length == 1 &&
                            IsDirectNonWritingLeaf(element.ArrayReference) &&
                            IsDirectNonWritingLeaf(element.Indices[0]))
                        {
                            return false;
                        }
                        break;
                    }
                case OperationKind.Binary:
                    {
                        var binary = (IBinaryOperation)operation;
                        if (binary.OperatorMethod is null &&
                            IsDirectNonWritingLeaf(binary.LeftOperand) &&
                            IsDirectNonWritingLeaf(binary.RightOperand))
                        {
                            return false;
                        }
                        break;
                    }
                case OperationKind.SimpleAssignment:
                case OperationKind.CompoundAssignment:
                case OperationKind.CoalesceAssignment:
                case OperationKind.DeconstructionAssignment:
                case OperationKind.Increment:
                case OperationKind.Decrement:
                case OperationKind.ObjectCreation:
                case OperationKind.ArrayCreation:
                case OperationKind.PropertyReference:
                    return true;
            }
            var cache = mayWriteCache ??= new Dictionary<IOperation, bool>(ReferenceEqualityComparer.Instance);
            if (cache.TryGetValue(operation, out var cached))
                return cached;
            var result = ComputeMayOperationWrite(operation);
            cache[operation] = result;
            return result;
        }
    }

    private bool ComputeMayOperationWrite(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.Binary:
                {
                    var binary = (IBinaryOperation)operation;
                    return binary.OperatorMethod is not null ||
                        MayOperationWrite(binary.LeftOperand) ||
                        MayOperationWrite(binary.RightOperand);
                }
            case OperationKind.ArrayElementReference:
                {
                    var element = (IArrayElementReferenceOperation)operation;
                    if (MayOperationWrite(element.ArrayReference))
                        return true;
                    foreach (var index in element.Indices)
                    {
                        if (MayOperationWrite(index))
                            return true;
                    }
                    return false;
                }
            default:
                return MayOtherOperationWrite(operation);
        }
    }

    private bool MayOtherOperationWrite(IOperation operation)
    {
        switch (operation.Kind)
        {
            case OperationKind.Invocation:
                return MayInvocationWrite((IInvocationOperation)operation);
            case OperationKind.ImplicitIndexerReference:
                {
                    var indexer = (IImplicitIndexerReferenceOperation)operation;
                    return (indexer.Instance is not null && MayOperationWrite(indexer.Instance)) ||
                        MayOperationWrite(indexer.Argument);
                }
            case OperationKind.InlineArrayAccess:
                {
                    var inlineArray = (IInlineArrayAccessOperation)operation;
                    return MayOperationWrite(inlineArray.Instance) ||
                        MayOperationWrite(inlineArray.Argument);
                }
            case OperationKind.Tuple:
                {
                    foreach (var element in ((ITupleOperation)operation).Elements)
                    {
                        if (MayOperationWrite(element))
                            return true;
                    }
                    return false;
                }
            case OperationKind.Coalesce:
                {
                    var coalesce = (ICoalesceOperation)operation;
                    return MayOperationWrite(coalesce.Value) || MayOperationWrite(coalesce.WhenNull);
                }
            case OperationKind.Conditional:
                {
                    var conditional = (IConditionalOperation)operation;
                    return MayOperationWrite(conditional.Condition) ||
                        MayOperationWrite(conditional.WhenTrue) ||
                        (conditional.WhenFalse is not null && MayOperationWrite(conditional.WhenFalse));
                }
            case OperationKind.None:
                foreach (var child in operation.ChildOperations)
                {
                    if (MayOperationWrite(child))
                        return true;
                }
                return false;
            default:
                return true;
        }
    }

    private bool MayInvocationWrite(IInvocationOperation invocation)
    {
        if (invocation.Instance is not null || !IsPureCallCached(invocation.TargetMethod))
            return true;
        foreach (var argument in invocation.Arguments)
        {
            if (argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out || MayOperationWrite(argument.Value))
                return true;
        }
        return false;
    }

    private ImmutableArray<CudaStatementIr> LowerBinaryOperands(
        IOperation leftOperation,
        IOperation rightOperation,
        out CudaValueIr left,
        out CudaValueIr right)
    {
        var leftExpr = LowerOperation(leftOperation);
        left = Materialize(leftExpr, out var leftPrefix);
        if (MayOperationWrite(rightOperation) && CanBeAffectedByLaterOperand(leftOperation, left))
        {
            var later = OperandOrder.Analyze(rightOperation);
            if (later.Writes && OperandOrder.CanChange(OperandOrder.Analyze(leftOperation), later))
            {
                left = PinValue(
                    left with
                    {
                        PointsToReadOnly = left.PointsToReadOnly || IsReadOnlyPointerExpression(leftOperation)
                    },
                    ref leftPrefix);
            }
        }
        var rightExpr = LowerOperation(rightOperation);
        right = Materialize(rightExpr, out var rightPrefix);
        return ConcatPrefix(leftPrefix, rightPrefix);
    }

    private static bool CanBeAffectedByLaterOperand(IOperation operation, CudaValueIr value) =>
        value.Type is not null &&
        value.Type.SpecialType != SpecialType.System_Void &&
        !(value.IsSimple && value.Effects == CudaEffectIr.None) &&
        !operation.ConstantValue.HasValue;

    private CudaValueIr PinSingleOperand(
        IOperation earlierOperation,
        CudaValueIr earlierValue,
        IOperation next,
        ref PrefixBuffer prefix,
        bool directOnly = false)
    {
        if (!MayOperationWrite(next) || !CanBeAffectedByLaterOperand(earlierOperation, earlierValue))
            return earlierValue;
        var later = OperandOrder.Analyze(next);
        if (!later.Writes || !OperandOrder.CanChange(OperandOrder.Analyze(earlierOperation), later, directOnly))
            return earlierValue;
        return PinValue(
            earlierValue with
            {
                PointsToReadOnly = earlierValue.PointsToReadOnly || IsReadOnlyPointerExpression(earlierOperation)
            },
            ref prefix);
    }

    private void PinEarlierOperands(
        List<OperandSlot> earlier,
        IOperation next,
        ref PrefixBuffer prefix,
        bool directOnly = false)
    {
        if (earlier.Count == 0 || !MayOperationWrite(next))
            return;
        CudaOperandAccess? later = null;
        foreach (ref var slot in CollectionsMarshal.AsSpan(earlier))
        {
            var value = slot.Value;
            if (slot.FixedCode is not null || !CanBeAffectedByLaterOperand(slot.Operation, value))
                continue;
            later ??= OperandOrder.Analyze(next);
            if (!later.Writes)
                return;
            var earlierAccess = slot.Access ??= OperandOrder.Analyze(slot.Operation);
            if (!OperandOrder.CanChange(earlierAccess, later, directOnly))
                continue;
            slot.Value = PinValue(
                value with
                {
                    PointsToReadOnly = value.PointsToReadOnly || IsReadOnlyPointerExpression(slot.Operation)
                },
                ref prefix);
        }
    }

    private void PinEarlierOperands(
        List<OperandSlot> earlier,
        IOperation next,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        bool directOnly = false)
    {
        if (earlier.Count == 0 || !MayOperationWrite(next))
            return;
        CudaOperandAccess? later = null;
        foreach (ref var slot in CollectionsMarshal.AsSpan(earlier))
        {
            var value = slot.Value;
            if (slot.FixedCode is not null || !CanBeAffectedByLaterOperand(slot.Operation, value))
                continue;
            later ??= OperandOrder.Analyze(next);
            if (!later.Writes)
                return;
            var earlierAccess = slot.Access ??= OperandOrder.Analyze(slot.Operation);
            if (!OperandOrder.CanChange(earlierAccess, later, directOnly))
                continue;
            slot.Value = PinValue(
                value with
                {
                    PointsToReadOnly = value.PointsToReadOnly || IsReadOnlyPointerExpression(slot.Operation)
                },
                prefix);
        }
    }

    private CudaValueIr PinValue(
        CudaValueIr value,
        ref ImmutableArray<CudaStatementIr> prefix)
    {
        var type = ResolveType(value.Type) ?? value.Type;
        if (type is null)
            return value;
        value = value with { Type = type };
        var name = NewTemporaryName();
        prefix = AppendPrefix(
            prefix,
            new CudaVariableDeclarationStatementIr(
                TemporaryTypeName(type, value),
                name,
                value,
                false,
                value.Location));
        return new CudaValueIr(
            name,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Location)
        {
            ViewMutability = value.ViewMutability,
            PointsToReadOnly = value.PointsToReadOnly
        };
    }

    private CudaValueIr PinValue(
        CudaValueIr value,
        ref PrefixBuffer prefix)
    {
        var type = ResolveType(value.Type) ?? value.Type;
        if (type is null)
            return value;
        value = value with { Type = type };
        return DeclareTemporary(TemporaryTypeName(type, value), value, ref prefix);
    }

    private CudaValueIr PinValue(
        CudaValueIr value,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var type = ResolveType(value.Type) ?? value.Type;
        if (type is null)
            return value;
        value = value with { Type = type };
        return DeclareTemporary(TemporaryTypeName(type, value), value, prefix);
    }

    private CudaValueIr MaterializeForReuse(
        CudaValueIr value,
        ref PrefixBuffer prefix)
    {
        value = ResolveValueType(value);
        if (value.Type is null ||
            value.Type.SpecialType == SpecialType.System_Void ||
            value.IsSimple)
        {
            return value;
        }
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, ref prefix);
    }

    // What an assignment in this expression writes. A misaligned member is named as a member, never through a pointer.
    private string MaterializeTarget(
        CudaPlaceIr place,
        ref PrefixBuffer prefix)
    {
        if (place.Packed is not { } packed)
            return MaterializeAddressTarget(place, ref prefix, dereference: true);
        prefix.AddRange(place.Prefix);
        return PinnedPath(place, packed, ref prefix);
    }

    private string MaterializeTarget(
        CudaPlaceIr place,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (place.Packed is not { } packed)
            return $"*({MaterializeAddress(place, prefix).Code})";
        if (!place.Prefix.IsEmpty)
            prefix.AddRange(place.Prefix);
        return PinnedPath(place, packed, prefix);
    }

    private string MaterializeAddressCode(
        CudaPlaceIr place,
        ref PrefixBuffer prefix) =>
        MaterializeAddressTarget(place, ref prefix, dereference: false);

    private string MaterializeAddressTarget(
        CudaPlaceIr place,
        ref PrefixBuffer prefix,
        bool dereference)
    {
        RefuseMisaligned(place);
        prefix.AddRange(place.Prefix);
        if (!place.HoldsReadOnlyPointer && !place.IsConst && place.Effects == CudaEffectIr.None)
            return dereference ? $"*({place.AddressCode})" : place.AddressCode;

        var location = place.Location;
        string typeName;
        if (place.HoldsReadOnlyPointer)
        {
            // A variable declared as a pointer to const keeps that type behind its address: const T**, not T**.
            var pointee = FormatType(place.Type, true, location);
            typeName = place.IsConst ? $"{pointee} const*" : $"{pointee}*";
        }
        else if (place.IsConst)
        {
            var elementType = FormatType(place.Type, false, location);
            typeName = place.Type is IPointerTypeSymbol
                ? $"{elementType} const*"
                : $"const {elementType}*";
        }
        else if (TryFormatPrimitivePointerType(place.Type, false) is { } primitivePointerType)
        {
            typeName = primitivePointerType;
        }
        else
        {
            var pointerType = GetPointerType(ResolveType(place.Type) ?? place.Type);
            typeName = FormatType(pointerType, false, location);
        }

        var index = temporaryIndex++;
        var name = TempNameAt(index);
        prefix.Add(new CudaVariableDeclarationStatementIr(
            typeName,
            name,
            new CudaValueIr(place.AddressCode, null, place.Effects, false, location),
            false,
            location));
        return dereference ? DerefTempNameAt(index) : name;
    }

    private CudaValueIr MaterializeAddress(
        CudaPlaceIr place,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        RefuseMisaligned(place);
        if (!place.Prefix.IsEmpty)
            prefix.AddRange(place.Prefix);
        var pointerType = GetPointerType(place.Type);
        var value = new CudaValueIr(
            place.AddressCode,
            pointerType,
            place.Effects,
            false,
            place.Location);
        // A variable declared as a pointer to const keeps that type behind its address: const T**, not T**.
        if (place.HoldsReadOnlyPointer)
        {
            var pointee = FormatType(place.Type, true, place.Location);
            return DeclareTemporary(place.IsConst ? $"{pointee} const*" : $"{pointee}*", value, prefix);
        }
        if (place.IsConst)
        {
            var elementType = FormatType(place.Type, false, place.Location);
            var constPointerType = place.Type is IPointerTypeSymbol
                ? $"{elementType} const*"
                : $"const {elementType}*";
            return DeclareTemporary(constPointerType, value, prefix);
        }
        return MaterializeValue(value, prefix);
    }

    // Only the nearest holder that is as aligned as its type says is pinned in a pointer; from it the member path is
    // written as member access, so no pointer claims more alignment than its place has. The place's prefix, its
    // holders' included, is already in the list.
    private string PinnedPath(
        CudaPlaceIr place,
        CudaPackedMember packed,
        ref PrefixBuffer prefix)
    {
        if (packed.Container is not { } container)
            return place.AccessCode;
        if (container.Packed is { } outer)
            return $"({PinnedPath(container, outer, ref prefix)}){(packed.IsElement ? string.Empty : ".")}{packed.Name}";
        return $"({MaterializeAddressCode(container with { Prefix = [] }, ref prefix)})->{packed.Name}";
    }

    private string PinnedPath(
        CudaPlaceIr place,
        CudaPackedMember packed,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (packed.Container is not { } container)
            return place.AccessCode;
        if (container.Packed is { } outer)
            return $"({PinnedPath(container, outer, prefix)}){(packed.IsElement ? string.Empty : ".")}{packed.Name}";
        return $"({MaterializeAddress(container with { Prefix = [] }, prefix).Code})->{packed.Name}";
    }

    private static CudaExpressionIr ValueExpression(CudaValueIr value) => new([], value);

    private static CudaExpressionIr ReferenceExpression(
        string name,
        ITypeSymbol? type,
        Location location,
        CudaViewMutability viewMutability = CudaViewMutability.None,
        bool pointsToReadOnly = false) => ValueExpression(
            new CudaValueIr(
                name,
                type,
                CudaEffectIr.Read,
                true,
                location)
            {
                PointsToReadOnly = pointsToReadOnly,
                ViewMutability = viewMutability
            });

    private static CudaExpressionIr ReferenceExpression(
        string name,
        ITypeSymbol? type,
        SyntaxNode locationSyntax,
        CudaViewMutability viewMutability = CudaViewMutability.None,
        bool pointsToReadOnly = false) => ValueExpression(
            new CudaValueIr(
                name,
                type,
                CudaEffectIr.Read,
                true,
                locationSyntax)
            {
                PointsToReadOnly = pointsToReadOnly,
                ViewMutability = viewMutability
            });

    private CudaViewMutability GetViewMutability(ISymbol symbol, ITypeSymbol? type)
    {
        if (type is null || type.SpecialType != SpecialType.None || type is IPointerTypeSymbol || !plan.IsArrayViewType(type))
            return CudaViewMutability.None;
        if (viewMutabilities.Count > 0 && viewMutabilities.TryGetValue(symbol, out var mutability))
            return mutability;
        if (hasCaptures && function.TryGetCapture(symbol, out var capture))
        {
            return capture.IsWritableView
                ? CudaViewMutability.Writable
                : CudaViewMutability.ReadOnly;
        }
        if (symbol is IParameterSymbol parameter)
        {
            return plan.IsViewParameterWritable(parameter)
                ? CudaViewMutability.Writable
                : CudaViewMutability.ReadOnly;
        }
        return plan.IsSpanType(type, out var readOnly) && readOnly
            ? CudaViewMutability.ReadOnly
            : CudaViewMutability.Writable;
    }

    // The array [CudaParameter] a place is stored in, if any. Only the storage receiver is followed, never index or
    // condition operands.
    private IFieldSymbol? FindParameterArrayField(IOperation target) => !hasParameters ? null : target.Kind switch
    {
        OperationKind.Parenthesized => FindParameterArrayField(((IParenthesizedOperation)target).Operand),
        OperationKind.Conversion when ((IConversionOperation)target).Conversion.IsIdentity =>
            FindParameterArrayField(((IConversionOperation)target).Operand),
        OperationKind.FieldReference => FindParameterArrayFieldFromField((IFieldReferenceOperation)target),
        OperationKind.ArrayElementReference => FindParameterArrayField(((IArrayElementReferenceOperation)target).ArrayReference),
        OperationKind.ImplicitIndexerReference when ((IImplicitIndexerReferenceOperation)target).Instance is { } instance =>
            FindParameterArrayField(instance),
        OperationKind.InlineArrayAccess => FindParameterArrayField(((IInlineArrayAccessOperation)target).Instance),
        OperationKind.PropertyReference when ((IPropertyReferenceOperation)target).Instance is { } instance =>
            FindParameterArrayField(instance),
        OperationKind.SimpleAssignment when ((ISimpleAssignmentOperation)target).IsRef =>
            FindParameterArrayField(((ISimpleAssignmentOperation)target).Target),
        OperationKind.Conditional when target is IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional =>
            FindParameterArrayField(conditional.WhenTrue) ?? FindParameterArrayField(whenFalse),
        _ => null
    };

    private IFieldSymbol? FindParameterArrayFieldFromField(IFieldReferenceOperation field)
    {
        if (field.Field.IsStatic && plan.TryGetParameter(field.Field, out var arrayParameter) && arrayParameter.IsArray)
            return arrayParameter.Symbol;
        return field.Instance is { } instance ? FindParameterArrayField(instance) : null;
    }

    private void RejectWrite(CudaPlaceIr place, IOperation target)
    {
        var targetKind = target.Kind;
        if (targetKind == OperationKind.LocalReference)
        {
            var local = ((ILocalReferenceOperation)target).Local;
            if (local.RefKind == RefKind.RefReadOnly ||
                (hasCaptures && function.TryGetCapture(local, out var localCapture) && localCapture.IsReadOnly))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.InvalidReferenceEscape,
                    target.Syntax.GetLocation(),
                    target.Syntax.ToString()));
                return;
            }
            if (place.ViewMutability == CudaViewMutability.ReadOnly)
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ViewEscape,
                    place.Location,
                    place.AccessCode));
            }
            return;
        }
        if (targetKind == OperationKind.ParameterReference)
        {
            var parameter = ((IParameterReferenceOperation)target).Parameter;
            if (parameter.RefKind == RefKind.In ||
                (hasCaptures && function.TryGetCapture(parameter, out var parameterCapture) && parameterCapture.IsReadOnly))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.InvalidReferenceEscape,
                    target.Syntax.GetLocation(),
                    target.Syntax.ToString()));
                return;
            }
            if (place.ViewMutability == CudaViewMutability.ReadOnly)
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ViewEscape,
                    place.Location,
                    place.AccessCode));
            }
            return;
        }
        if (targetKind == OperationKind.FieldReference)
        {
            var fieldTarget = (IFieldReferenceOperation)target;
            if (hasParameters && fieldTarget.Field.IsStatic && plan.TryGetParameter(fieldTarget.Field, out _))
            {
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.ConstantWrite,
                    target.Syntax.GetLocation(),
                    fieldTarget.Field.Name));
                return;
            }
        }

        if (FindConstantMemoryField(target) is { } constantMemoryField)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                target.Syntax.GetLocation(),
                constantMemoryField.Name));
            return;
        }
        if (FindParameterArrayField(target) is { } arrayParameter)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ConstantWrite,
                target.Syntax.GetLocation(),
                arrayParameter.Name));
            return;
        }

        if (targetKind == OperationKind.FieldReference &&
            GetInstanceFieldInfo(((IFieldReferenceOperation)target).Field).IsInlineArray)
        {
            ReportUnsupported(target.Syntax);
            return;
        }

        if (place.ViewMutability != CudaViewMutability.ReadOnly && (!place.IsConst || !IsReadOnlyPlace(target)))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ViewEscape,
            place.Location,
            place.AccessCode));
    }

    private static IConversionOperation? FindContextualConversionOperation(
        IOperation? root,
        ExpressionSyntax expression)
    {
        if (root is null || expression is StackAllocArrayCreationExpressionSyntax)
            return null;
        if (root is IConversionOperation operation &&
            !operation.Conversion.IsIdentity &&
            operation.Operand is not (IObjectCreationOperation or IDefaultValueOperation) &&
            operation.Syntax.RawKind == expression.RawKind &&
            operation.Syntax.SyntaxTree == expression.SyntaxTree &&
            operation.Syntax.Span == expression.Span)
        {
            return operation;
        }
        foreach (var child in root.ChildOperations)
        {
            if (FindContextualConversionOperation(child, expression) is { } found)
                return found;
        }
        return null;
    }

    private CudaEmptyStatementIr UnsupportedStatement(StatementSyntax syntax)
    {
        ReportUnsupported(syntax);
        return new CudaEmptyStatementIr(syntax.GetLocation());
    }

    private CudaExpressionIr UnsupportedExpression(IOperation operation)
    {
        var location = operation.Syntax.GetLocation();
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedSyntax,
            location,
            operation.Syntax.Kind().ToString()));
        return InvalidExpression(location);
    }

    private CudaExpressionIr ManagedAllocationExpression(IOperation operation)
    {
        var location = operation.Syntax.GetLocation();
        if (operation.Kind == OperationKind.DelegateCreation)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ClosureEscape,
                location,
                operation.Syntax.ToString()));
            return InvalidExpression(location);
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ManagedAllocation,
            location,
            operation.Syntax.Kind().ToString()));
        return InvalidExpression(location);
    }

    private CudaExpressionIr InvalidExpression(Location location) => ValueExpression(
        new CudaValueIr(
            "csharp2cuda_invalid",
            IntType,
            CudaEffectIr.None,
            true,
            location));

    private CudaExpressionIr InvalidExpression(SyntaxNode locationSyntax) => ValueExpression(
        new CudaValueIr(
            "csharp2cuda_invalid",
            IntType,
            CudaEffectIr.None,
            true,
            locationSyntax));

    private void ReportUnsupported(SyntaxNode syntax) => diagnostics.Add(Diagnostic.Create(
        CudaDiagnostics.UnsupportedSyntax,
        syntax.GetLocation(),
        syntax.Kind().ToString()));

    private void ReportArgList(SyntaxNode syntax) => diagnostics.Add(Diagnostic.Create(
        CudaDiagnostics.UnsupportedSyntax,
        syntax.GetLocation(),
        "__arglist"));

    private static string TempNameAt(int index) =>
        (uint)index < (uint)TempNames.Length
            ? TempNames[index]
            : string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_temp_{index}");

    private static string DerefTempNameAt(int index) =>
        (uint)index < (uint)DerefTempNames.Length
            ? DerefTempNames[index]
            : string.Create(CultureInfo.InvariantCulture, $"*(csharp2cuda_temp_{index})");

    private string NewTemporaryName() => TempNameAt(temporaryIndex++);

    private string NewForContinueLabel()
    {
        var index = labelIndex++;
        return (uint)index < (uint)ForContinueLabels.Length
            ? ForContinueLabels[index]
            : string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_for_continue_{index}");
    }

    private string NewDoContinueLabel()
    {
        var index = labelIndex++;
        return (uint)index < (uint)DoContinueLabels.Length
            ? DoContinueLabels[index]
            : string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_do_continue_{index}");
    }

    private string NewSwitchCaseLabel()
    {
        var index = labelIndex++;
        return (uint)index < (uint)SwitchCaseLabels.Length
            ? SwitchCaseLabels[index]
            : string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_switch_case_{index}");
    }

    private string NewSwitchBreakLabel()
    {
        var index = labelIndex++;
        return (uint)index < (uint)SwitchBreakLabels.Length
            ? SwitchBreakLabels[index]
            : string.Create(CultureInfo.InvariantCulture, $"csharp2cuda_switch_break_{index}");
    }

    private bool TryPlanBinary(IBinaryOperation operation, out string? helper)
    {
        helper = null;
        if (operation.OperatorMethod is { } operatorMethod &&
            !plan.IsBuiltInNumericInterfaceOperator(operatorMethod, function))
        {
            return false;
        }

        var kind = operation.OperatorKind;
        var rawLeftType = operation.LeftOperand.Type;
        var rawRightType = operation.RightOperand.Type;
        var rawResultType = operation.Type;
        if (rawLeftType is { SpecialType: not SpecialType.None } &&
            rawRightType is { SpecialType: not SpecialType.None } &&
            rawResultType is { SpecialType: not SpecialType.None })
        {
            var leftSpecial = rawLeftType.SpecialType;
            var rightSpecial = rawRightType.SpecialType;
            var resultSpecial = rawResultType.SpecialType;
            if (kind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals or
                BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
                BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual)
            {
                return leftSpecial == rightSpecial &&
                    (IsArithmetic(leftSpecial) || leftSpecial == SpecialType.System_Boolean);
            }
            if (kind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr)
            {
                return resultSpecial == SpecialType.System_Boolean &&
                    leftSpecial == SpecialType.System_Boolean &&
                    rightSpecial == SpecialType.System_Boolean;
            }
            return TryPlanBinaryArithmetic(resultSpecial, kind, out helper);
        }

        var leftType = ResolveType(rawLeftType);
        var rightType = ResolveType(rawRightType);
        if (leftType is IPointerTypeSymbol || rightType is IPointerTypeSymbol)
            return TryPlanPointerBinary(operation, leftType, rightType, out helper);

        var result = EffectiveType(rawResultType);
        var left = EffectiveType(leftType);
        var right = EffectiveType(rightType);
        if (kind is BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr)
        {
            return result == SpecialType.System_Boolean &&
                left == SpecialType.System_Boolean &&
                right == SpecialType.System_Boolean;
        }

        if (kind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals or
            BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
            BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual)
        {
            return left == right &&
                (IsArithmetic(left) || left == SpecialType.System_Boolean);
        }

        return TryPlanBinaryArithmetic(result, kind, out helper);
    }

    private static bool TryPlanBinaryArithmetic(
        SpecialType result,
        BinaryOperatorKind kind,
        out string? helper)
    {
        helper = GetBinaryHelper(result, kind);
        if (helper is not null)
            return true;
        if (result == SpecialType.System_Boolean)
            return kind is BinaryOperatorKind.And or BinaryOperatorKind.Or or BinaryOperatorKind.ExclusiveOr;
        if (result is SpecialType.System_UInt32 or SpecialType.System_UInt64)
        {
            return kind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract or
                BinaryOperatorKind.Multiply or BinaryOperatorKind.And or
                BinaryOperatorKind.Or or BinaryOperatorKind.ExclusiveOr;
        }
        return false;
    }

    private static string? GetBinaryHelper(SpecialType type, BinaryOperatorKind kind) => type switch
    {
        SpecialType.System_Int32 => GetInt32BinaryHelper(kind),
        SpecialType.System_Int64 => GetInt64BinaryHelper(kind),
        SpecialType.System_UInt32 => GetUInt32BinaryHelper(kind),
        SpecialType.System_UInt64 => GetUInt64BinaryHelper(kind),
        SpecialType.System_Single => GetSingleBinaryHelper(kind),
        SpecialType.System_Double => GetDoubleBinaryHelper(kind),
        _ => null
    };

    private static string? GetInt32BinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "csharp2cuda_i32_add",
        BinaryOperatorKind.Subtract => "csharp2cuda_i32_sub",
        BinaryOperatorKind.Multiply => "csharp2cuda_i32_mul",
        BinaryOperatorKind.Divide => "csharp2cuda_i32_div",
        BinaryOperatorKind.Remainder => "csharp2cuda_i32_rem",
        BinaryOperatorKind.And => "csharp2cuda_i32_and",
        BinaryOperatorKind.Or => "csharp2cuda_i32_or",
        BinaryOperatorKind.ExclusiveOr => "csharp2cuda_i32_xor",
        BinaryOperatorKind.LeftShift => "csharp2cuda_i32_shl",
        BinaryOperatorKind.RightShift => "csharp2cuda_i32_shr",
        BinaryOperatorKind.UnsignedRightShift => "csharp2cuda_i32_ushr",
        _ => null
    };

    private static string? GetInt64BinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "csharp2cuda_i64_add",
        BinaryOperatorKind.Subtract => "csharp2cuda_i64_sub",
        BinaryOperatorKind.Multiply => "csharp2cuda_i64_mul",
        BinaryOperatorKind.Divide => "csharp2cuda_i64_div",
        BinaryOperatorKind.Remainder => "csharp2cuda_i64_rem",
        BinaryOperatorKind.And => "csharp2cuda_i64_and",
        BinaryOperatorKind.Or => "csharp2cuda_i64_or",
        BinaryOperatorKind.ExclusiveOr => "csharp2cuda_i64_xor",
        BinaryOperatorKind.LeftShift => "csharp2cuda_i64_shl",
        BinaryOperatorKind.RightShift => "csharp2cuda_i64_shr",
        BinaryOperatorKind.UnsignedRightShift => "csharp2cuda_i64_ushr",
        _ => null
    };

    private static string? GetUInt32BinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Divide => "csharp2cuda_u32_div",
        BinaryOperatorKind.Remainder => "csharp2cuda_u32_rem",
        BinaryOperatorKind.LeftShift => "csharp2cuda_u32_shl",
        BinaryOperatorKind.RightShift => "csharp2cuda_u32_shr",
        BinaryOperatorKind.UnsignedRightShift => "csharp2cuda_u32_shr",
        _ => null
    };

    private static string? GetUInt64BinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Divide => "csharp2cuda_u64_div",
        BinaryOperatorKind.Remainder => "csharp2cuda_u64_rem",
        BinaryOperatorKind.LeftShift => "csharp2cuda_u64_shl",
        BinaryOperatorKind.RightShift => "csharp2cuda_u64_shr",
        BinaryOperatorKind.UnsignedRightShift => "csharp2cuda_u64_shr",
        _ => null
    };

    private static string? GetSingleBinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "__fadd_rn",
        BinaryOperatorKind.Subtract => "__fsub_rn",
        BinaryOperatorKind.Multiply => "__fmul_rn",
        BinaryOperatorKind.Divide => "__fdiv_rn",
        BinaryOperatorKind.Remainder => "fmodf",
        _ => null
    };

    private static string? GetDoubleBinaryHelper(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "__dadd_rn",
        BinaryOperatorKind.Subtract => "__dsub_rn",
        BinaryOperatorKind.Multiply => "__dmul_rn",
        BinaryOperatorKind.Divide => "__ddiv_rn",
        BinaryOperatorKind.Remainder => "fmod",
        _ => null
    };

    private bool TryPlanPointerBinary(
        IBinaryOperation operation,
        ITypeSymbol? leftType,
        ITypeSymbol? rightType,
        out string? helper)
    {
        helper = null;
        var left = EffectiveType(leftType);
        var right = EffectiveType(rightType);
        if (operation.OperatorKind == BinaryOperatorKind.Add &&
            ResolveType(operation.Type) is IPointerTypeSymbol &&
            (leftType is IPointerTypeSymbol && IsPointerOffset(right) ||
             rightType is IPointerTypeSymbol && IsPointerOffset(left)))
        {
            helper = leftType is IPointerTypeSymbol
                ? "csharp2cuda_pointer_add"
                : "csharp2cuda_pointer_add_reverse";
            return true;
        }
        if (operation.OperatorKind == BinaryOperatorKind.Subtract &&
            ResolveType(operation.Type) is IPointerTypeSymbol &&
            leftType is IPointerTypeSymbol &&
            IsPointerOffset(right))
        {
            helper = "csharp2cuda_pointer_sub";
            return true;
        }
        if (operation.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals)
        {
            return (leftType is IPointerTypeSymbol || leftType is null) &&
                (rightType is IPointerTypeSymbol || rightType is null);
        }
        // Both languages order two addresses of one array alike; null has no order in C++.
        if (operation.OperatorKind is BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
                BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual &&
            leftType is IPointerTypeSymbol &&
            rightType is IPointerTypeSymbol)
        {
            plan.RequirePointerComparison();
            return true;
        }
        return false;
    }

    private bool TryPlanUnary(IUnaryOperation operation, out string? helper)
    {
        helper = null;
        if (operation.OperatorMethod is not null &&
            !plan.IsBuiltInNumericInterfaceOperator(operation.OperatorMethod, function))
            return false;
        var type = EffectiveType(operation.Type);
        helper = operation.OperatorKind switch
        {
            UnaryOperatorKind.Minus when type == SpecialType.System_Int32 =>
                "csharp2cuda_i32_neg",
            UnaryOperatorKind.Minus when type == SpecialType.System_Int64 =>
                "csharp2cuda_i64_neg",
            UnaryOperatorKind.BitwiseNegation when type == SpecialType.System_Int32 =>
                "csharp2cuda_i32_not",
            UnaryOperatorKind.BitwiseNegation when type == SpecialType.System_Int64 =>
                "csharp2cuda_i64_not",
            _ => null
        };
        return helper is not null || operation.OperatorKind switch
        {
            UnaryOperatorKind.Plus => IsArithmetic(type),
            UnaryOperatorKind.Minus => type is SpecialType.System_Single or SpecialType.System_Double or
                SpecialType.System_UInt32 or SpecialType.System_UInt64,
            UnaryOperatorKind.Not => type == SpecialType.System_Boolean,
            UnaryOperatorKind.BitwiseNegation => type is SpecialType.System_UInt32 or
                SpecialType.System_UInt64,
            _ => false
        };
    }

    private bool TryPlanCompound(
        ICompoundAssignmentOperation operation,
        out string? helper)
    {
        helper = null;
        if (operation.OperatorMethod is not null &&
            !plan.IsBuiltInNumericInterfaceOperator(operation.OperatorMethod, function))
        {
            return false;
        }
        var kind = operation.OperatorKind;
        var targetType = ResolveType(operation.Target.Type);
        if (targetType is IPointerTypeSymbol)
        {
            helper = kind switch
            {
                BinaryOperatorKind.Add => "csharp2cuda_pointer_add",
                BinaryOperatorKind.Subtract => "csharp2cuda_pointer_sub",
                _ => null
            };
            return helper is not null && IsPointerOffset(EffectiveType(operation.Value.Type));
        }
        var type = EffectiveType(targetType);
        // C++ works these out as int; the assignment makes the bool again.
        if (type == SpecialType.System_Boolean)
            return kind is BinaryOperatorKind.And or BinaryOperatorKind.Or or BinaryOperatorKind.ExclusiveOr;
        if (type is SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char)
        {
            if (GetInt32BinaryHelper(kind) is not { } narrowHelper)
                return false;
            var valueType = EffectiveType(operation.Value.Type);
            if (valueType is not (SpecialType.System_SByte or SpecialType.System_Byte or
                SpecialType.System_Int16 or SpecialType.System_UInt16 or
                SpecialType.System_Char or SpecialType.System_Int32))
            {
                return false;
            }
            helper = narrowHelper;
            return true;
        }
        return TryPlanBinaryArithmetic(type, kind, out helper);
    }

    // C# adds these four types to a pointer; narrower ones arrive converted to int.
    private static bool IsPointerOffset(SpecialType type) =>
        type is SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64;

    private string ApplyCompoundResultConversion(string code, ITypeSymbol? targetType)
    {
        return EffectiveType(targetType) switch
        {
            SpecialType.System_SByte => $"csharp2cuda_i8_from_bits({code})",
            SpecialType.System_Int16 => $"csharp2cuda_i16_from_bits({code})",
            SpecialType.System_Byte => $"((unsigned char)({code}))",
            SpecialType.System_UInt16 or SpecialType.System_Char =>
                $"((unsigned short)({code}))",
            _ => code
        };
    }

    private bool TryPlanIncrement(
        IIncrementOrDecrementOperation operation,
        out string? helper)
    {
        var isIncrement = operation.Kind == OperationKind.Increment;
        var isPostfix = operation.IsPostfix;
        var targetType = ResolveType(operation.Target.Type);
        if (targetType is IPointerTypeSymbol)
        {
            helper = (isIncrement, isPostfix) switch
            {
                (true, true) => "csharp2cuda_pointer_post_increment",
                (true, false) => "csharp2cuda_pointer_pre_increment",
                (false, true) => "csharp2cuda_pointer_post_decrement",
                (false, false) => "csharp2cuda_pointer_pre_decrement"
            };
            return true;
        }
        var type = EffectiveType(targetType);
        helper = GetSignedIncrementHelper(type, isIncrement, isPostfix);
        return helper is not null || type is SpecialType.System_Byte or
            SpecialType.System_UInt16 or SpecialType.System_Char or
            SpecialType.System_UInt32 or
            SpecialType.System_UInt64 or SpecialType.System_Single or
            SpecialType.System_Double;
    }

    private static string? GetSignedIncrementHelper(SpecialType type, bool isIncrement, bool isPostfix) =>
        (type, isIncrement, isPostfix) switch
        {
            (SpecialType.System_SByte, true, true) => "csharp2cuda_i8_post_increment",
            (SpecialType.System_SByte, true, false) => "csharp2cuda_i8_pre_increment",
            (SpecialType.System_SByte, false, true) => "csharp2cuda_i8_post_decrement",
            (SpecialType.System_SByte, false, false) => "csharp2cuda_i8_pre_decrement",
            (SpecialType.System_Int16, true, true) => "csharp2cuda_i16_post_increment",
            (SpecialType.System_Int16, true, false) => "csharp2cuda_i16_pre_increment",
            (SpecialType.System_Int16, false, true) => "csharp2cuda_i16_post_decrement",
            (SpecialType.System_Int16, false, false) => "csharp2cuda_i16_pre_decrement",
            (SpecialType.System_Int32, true, true) => "csharp2cuda_i32_post_increment",
            (SpecialType.System_Int32, true, false) => "csharp2cuda_i32_pre_increment",
            (SpecialType.System_Int32, false, true) => "csharp2cuda_i32_post_decrement",
            (SpecialType.System_Int32, false, false) => "csharp2cuda_i32_pre_decrement",
            (SpecialType.System_Int64, true, true) => "csharp2cuda_i64_post_increment",
            (SpecialType.System_Int64, true, false) => "csharp2cuda_i64_pre_increment",
            (SpecialType.System_Int64, false, true) => "csharp2cuda_i64_post_decrement",
            (SpecialType.System_Int64, false, false) => "csharp2cuda_i64_pre_decrement",
            _ => null
        };

    private bool TryPlanConversion(IConversionOperation operation, out string? helper)
    {
        var sourceType = ResolveType(operation.Operand.Type);
        var targetType = ResolveType(operation.Type);
        if (targetType is null)
        {
            helper = null;
            return false;
        }
        if (sourceType is null)
        {
            helper = null;
            return targetType is IPointerTypeSymbol;
        }
        return TryPlanConversion(sourceType, targetType, out helper);
    }

    private bool TryPlanConversion(
        ITypeSymbol sourceType,
        ITypeSymbol targetType,
        out string? helper)
    {
        helper = null;
        sourceType = ResolveType(sourceType)!;
        targetType = ResolveType(targetType)!;
        var source = EffectiveType(sourceType);
        var target = EffectiveType(targetType);
        var supported = IsArithmetic(source) && IsArithmetic(target) ||
            sourceType is IPointerTypeSymbol && targetType is IPointerTypeSymbol ||
            sourceType is IPointerTypeSymbol &&
                target is SpecialType.System_Int64 or SpecialType.System_UInt64 ||
            targetType is IPointerTypeSymbol &&
                source is SpecialType.System_Int64 or SpecialType.System_UInt64;
        if (!supported)
            return false;
        if (source is SpecialType.System_Single or SpecialType.System_Double &&
            IsIntegral(target))
        {
            helper = GetArithmeticConversionHelper(source, target);
            return helper is not null;
        }
        helper = GetArithmeticConversionHelper(source, target);
        return true;
    }

    private static string? GetArithmeticConversionHelper(SpecialType source, SpecialType target)
    {
        if (source is SpecialType.System_Single or SpecialType.System_Double && IsIntegral(target))
        {
            return target switch
            {
                SpecialType.System_SByte => "csharp2cuda_f64_to_i8",
                SpecialType.System_Byte => "csharp2cuda_f64_to_u8",
                SpecialType.System_Int16 => "csharp2cuda_f64_to_i16",
                SpecialType.System_UInt16 or SpecialType.System_Char => "csharp2cuda_f64_to_u16",
                SpecialType.System_Int32 => "csharp2cuda_f64_to_i32",
                SpecialType.System_UInt32 => "csharp2cuda_f64_to_u32",
                SpecialType.System_Int64 => "csharp2cuda_f64_to_i64",
                SpecialType.System_UInt64 => "csharp2cuda_f64_to_u64",
                _ => null
            };
        }
        if (target == SpecialType.System_SByte && source != target)
            return "csharp2cuda_i8_from_bits";
        if (target == SpecialType.System_Int16 && source != target)
            return "csharp2cuda_i16_from_bits";
        if (target == SpecialType.System_Int32 &&
            source is SpecialType.System_UInt32 or SpecialType.System_Int64 or SpecialType.System_UInt64)
        {
            return "csharp2cuda_i32_from_bits";
        }
        if (target == SpecialType.System_Int64 && source == SpecialType.System_UInt64)
            return "csharp2cuda_i64_from_bits";
        return null;
    }

    private SpecialType EffectiveType(ITypeSymbol? type)
    {
        if (type is null)
            return SpecialType.None;
        var special = type.SpecialType;
        if (special != SpecialType.None)
            return special;
        type = ResolveType(type);
        return type is INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration
            ? enumeration.EnumUnderlyingType?.SpecialType ?? SpecialType.None
            : type?.SpecialType ?? SpecialType.None;
    }

    private ITypeSymbol? GetViewElementType(ITypeSymbol? type) => type switch
    {
        IArrayTypeSymbol { Rank: 1 } array => array.ElementType,
        INamedTypeSymbol named when plan.IsSpanType(named, out _) => named.TypeArguments[0],
        _ => null
    };

    private static bool IsArithmetic(SpecialType type) => type is
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64 or
        SpecialType.System_Single or SpecialType.System_Double;

    private static bool IsIntegral(SpecialType type) => type is
        SpecialType.System_SByte or SpecialType.System_Byte or
        SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char or
        SpecialType.System_Int32 or SpecialType.System_UInt32 or
        SpecialType.System_Int64 or SpecialType.System_UInt64;

    private static string GetBinaryOperator(BinaryOperatorKind kind) => kind switch
    {
        BinaryOperatorKind.Add => "+",
        BinaryOperatorKind.Subtract => "-",
        BinaryOperatorKind.Multiply => "*",
        BinaryOperatorKind.Divide => "/",
        BinaryOperatorKind.Remainder => "%",
        BinaryOperatorKind.LeftShift => "<<",
        BinaryOperatorKind.RightShift => ">>",
        BinaryOperatorKind.UnsignedRightShift => ">>",
        BinaryOperatorKind.And => "&",
        BinaryOperatorKind.Or => "|",
        BinaryOperatorKind.ExclusiveOr => "^",
        BinaryOperatorKind.Equals => "==",
        BinaryOperatorKind.NotEquals => "!=",
        BinaryOperatorKind.LessThan => "<",
        BinaryOperatorKind.LessThanOrEqual => "<=",
        BinaryOperatorKind.GreaterThan => ">",
        BinaryOperatorKind.GreaterThanOrEqual => ">=",
        _ => throw new InvalidOperationException($"Unknown binary operator '{kind}'.")
    };

    private static string GetUnaryOperator(UnaryOperatorKind kind) => kind switch
    {
        UnaryOperatorKind.Plus => "+",
        UnaryOperatorKind.Minus => "-",
        UnaryOperatorKind.Not => "!",
        UnaryOperatorKind.BitwiseNegation => "~",
        _ => throw new InvalidOperationException($"Unknown unary operator '{kind}'.")
    };

    internal static string FormatConstant(object? value, ITypeSymbol? type)
    {
        if (value is null)
            return "nullptr";
        return value switch
        {
            int number => FormatInt32Literal(number),
            double number => FormatFloating(number),
            float number => FormatFloating(number),
            bool boolean => boolean ? "true" : "false",
            uint number => number <= 32u
                ? SmallUIntStrings[(int)number]
                : string.Create(CultureInfo.InvariantCulture, $"{number}u"),
            long number => FormatInt64Literal(number),
            ulong number => number <= 32ul
                ? SmallULongStrings[(int)number]
                : string.Create(CultureInfo.InvariantCulture, $"{number}ull"),
            byte number => number <= 64
                ? SmallIntStrings[number + 1]
                : number.ToString(CultureInfo.InvariantCulture),
            sbyte number => number is >= -1 and <= 64
                ? SmallIntStrings[number + 1]
                : number.ToString(CultureInfo.InvariantCulture),
            short number => number is >= -1 and <= 64
                ? SmallIntStrings[number + 1]
                : number.ToString(CultureInfo.InvariantCulture),
            ushort number => number <= 64
                ? SmallIntStrings[number + 1]
                : number.ToString(CultureInfo.InvariantCulture),
            char character => character <= 64
                ? SmallIntStrings[character + 1]
                : ((ushort)character).ToString(CultureInfo.InvariantCulture),
            _ when type is { TypeKind: TypeKind.Enum } => Convert.ToInt64(value, CultureInfo.InvariantCulture)
                .ToString(CultureInfo.InvariantCulture),
            _ => throw new InvalidOperationException(
                $"Constant type '{value.GetType().FullName}' does not have a CUDA format.")
        };
    }

    private static string FormatInt32Literal(int number)
    {
        if (number is >= -1 and <= 64)
            return SmallIntStrings[number + 1];
        return number == int.MinValue
            ? "(-2147483647 - 1)"
            : number.ToString(CultureInfo.InvariantCulture);
    }

    private static string FormatInt64Literal(long number)
    {
        if (number is >= -1L and <= 32L)
            return SmallLongStrings[(int)number + 1];
        return number == long.MinValue
            ? "(-9223372036854775807LL - 1LL)"
            : string.Create(CultureInfo.InvariantCulture, $"{number}LL");
    }

    private static string? TryFormatCommonSingle(uint bits) => bits switch
    {
        0x00000000u => "0.0f",
        0x80000000u => "__int_as_float(csharp2cuda_i32_from_bits(0x80000000u))",
        0x3F800000u => "1.0f",
        0xBF800000u => "-1.0f",
        0x40000000u => "2.0f",
        0xC0000000u => "-2.0f",
        0x3F000000u => "0.5f",
        0xBF000000u => "-0.5f",
        0x40400000u => "3.0f",
        0x40800000u => "4.0f",
        0x3E800000u => "0.25f",
        0x41200000u => "10.0f",
        0x7F800000u => "__int_as_float(csharp2cuda_i32_from_bits(0x7f800000u))",
        0xFF800000u => "__int_as_float(csharp2cuda_i32_from_bits(0xff800000u))",
        0x7FC00000u => "__int_as_float(csharp2cuda_i32_from_bits(0x7fc00000u))",
        0xFFC00000u => "__int_as_float(csharp2cuda_i32_from_bits(0xffc00000u))",
        _ => null
    };

    private static string? TryFormatCommonDouble(ulong bits) => bits switch
    {
        0x0000000000000000ul => "0.0",
        0x8000000000000000ul => "__longlong_as_double(csharp2cuda_i64_from_bits(0x8000000000000000ull))",
        0x3FF0000000000000ul => "1.0",
        0xBFF0000000000000ul => "-1.0",
        0x4000000000000000ul => "2.0",
        0xC000000000000000ul => "-2.0",
        0x3FE0000000000000ul => "0.5",
        0xBFE0000000000000ul => "-0.5",
        0x4008000000000000ul => "3.0",
        0x4010000000000000ul => "4.0",
        0x3FD0000000000000ul => "0.25",
        0x4024000000000000ul => "10.0",
        0x7FF0000000000000ul => "__longlong_as_double(csharp2cuda_i64_from_bits(0x7ff0000000000000ull))",
        0xFFF0000000000000ul => "__longlong_as_double(csharp2cuda_i64_from_bits(0xfff0000000000000ull))",
        0x7FF8000000000000ul => "__longlong_as_double(csharp2cuda_i64_from_bits(0x7ff8000000000000ull))",
        0xFFF8000000000000ul => "__longlong_as_double(csharp2cuda_i64_from_bits(0xfff8000000000000ull))",
        _ => null
    };

    private static bool HasDecimalOrExponent(ReadOnlySpan<char> span)
    {
        foreach (ref readonly var ch in span)
        {
            if (ch is '.' or 'E' or 'e')
                return true;
        }
        return false;
    }

    private static string FormatFloating(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        if (TryFormatCommonSingle(bits) is { } cached)
            return cached;
        if (!float.IsFinite(value))
            return string.Create(CultureInfo.InvariantCulture, $"__int_as_float(csharp2cuda_i32_from_bits(0x{bits:x8}u))");
        Span<char> buffer = stackalloc char[64];
        if (value.TryFormat(buffer, out var written, "R", CultureInfo.InvariantCulture))
        {
            if (!HasDecimalOrExponent(buffer[..written]))
            {
                buffer[written++] = '.';
                buffer[written++] = '0';
            }
            buffer[written++] = 'f';
            return new string(buffer[..written]);
        }
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) &&
            !text.Contains('E', StringComparison.Ordinal) &&
            !text.Contains('e', StringComparison.Ordinal))
        {
            text += ".0";
        }
        return text + "f";
    }

    private static string FormatFloating(double value)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        if (TryFormatCommonDouble(bits) is { } cached)
            return cached;
        if (!double.IsFinite(value))
        {
            return string.Create(CultureInfo.InvariantCulture, $"__longlong_as_double(csharp2cuda_i64_from_bits(0x{bits:x16}ull))");
        }
        Span<char> buffer = stackalloc char[64];
        if (value.TryFormat(buffer, out var written, "R", CultureInfo.InvariantCulture))
        {
            if (!HasDecimalOrExponent(buffer[..written]))
            {
                buffer[written++] = '.';
                buffer[written++] = '0';
            }
            return new string(buffer[..written]);
        }
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) &&
            !text.Contains('E', StringComparison.Ordinal) &&
            !text.Contains('e', StringComparison.Ordinal))
        {
            text += ".0";
        }
        return text;
    }

    private static bool IsPointerIndirection(IOperation operation) =>
        CudaStorageAnalysis.IsPointerIndirection(operation);

    // True when the emitted C++ type of the expression is a pointer to const: a [CudaReadOnly] pointer
    // parameter, a local declared so, arithmetic on one, and a pointer loaded through one.
    // A pointer cast emits a cast to the plain type, so it ends the search.
    private bool IsReadOnlyPointerExpression(IOperation operation, bool throughCasts = false)
    {
        if (operation.Type is not IPointerTypeSymbol)
            return false;
        while (true)
        {
            var kind = operation.Kind;
            if (kind == OperationKind.Parenthesized)
            {
                operation = ((IParenthesizedOperation)operation).Operand;
            }
            else if (kind == OperationKind.Conversion)
            {
                var conversion = (IConversionOperation)operation;
                if (conversion.Conversion.IsIdentity ||
                    (throughCasts && conversion.Type is IPointerTypeSymbol && conversion.Operand.Type is IPointerTypeSymbol))
                {
                    operation = conversion.Operand;
                }
                else
                {
                    break;
                }
            }
            else
            {
                break;
            }
        }
        if (operation.Type is not IPointerTypeSymbol)
            return false;
        switch (operation.Kind)
        {
            case OperationKind.AddressOf:
                return IsReadOnlyPlace(((IAddressOfOperation)operation).Reference, throughCasts);
            case OperationKind.ParameterReference:
                {
                    var parameterReference = (IParameterReferenceOperation)operation;
                    return GetParameterEntry(parameterReference.Parameter, parameterReference.Type).PointsToReadOnly;
                }
            case OperationKind.LocalReference:
                return readOnlyPointerLocals is not null &&
                    readOnlyPointerLocals.Contains(((ILocalReferenceOperation)operation).Local);
            case OperationKind.FieldReference:
                {
                    var inlineField = (IFieldReferenceOperation)operation;
                    return IsInlineArrayBufferField(inlineField.Field) &&
                        (inlineField.Instance is null || !IsCastToMutableInlineArray(inlineField, inlineField.Instance)) &&
                        (IsReadOnlyPlace(inlineField, throughCasts) ||
                         CudaStorageAnalysis.IsConstInCuda(inlineField, function));
                }
            case OperationKind.Binary:
                {
                    var binary = (IBinaryOperation)operation;
                    return binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract &&
                        (IsReadOnlyPointerExpression(binary.LeftOperand, throughCasts) ||
                         IsReadOnlyPointerExpression(binary.RightOperand, throughCasts));
                }
            case OperationKind.Increment or OperationKind.Decrement:
                return IsReadOnlyPointerExpression(((IIncrementOrDecrementOperation)operation).Target, throughCasts);
            case OperationKind.SimpleAssignment or OperationKind.CompoundAssignment or
                OperationKind.CoalesceAssignment or OperationKind.DeconstructionAssignment:
                return IsReadOnlyPointerExpression(((IAssignmentOperation)operation).Target, throughCasts);
            case OperationKind.SwitchExpression:
                foreach (var arm in ((ISwitchExpressionOperation)operation).Arms)
                {
                    if (IsReadOnlyPointerExpression(arm.Value, throughCasts))
                        return true;
                }
                return false;
            case OperationKind.Conditional:
                return operation is IConditionalOperation { WhenFalse: { } whenFalse } conditional &&
                    (IsReadOnlyPointerExpression(conditional.WhenTrue, throughCasts) ||
                     IsReadOnlyPointerExpression(whenFalse, throughCasts));
            case OperationKind.None:
                if (operation.Syntax.Kind() is SyntaxKind.PointerIndirectionExpression or SyntaxKind.ElementAccessExpression)
                    return IsReadOnlyPointerExpression(GetFirstChildOperation(operation), throughCasts);
                return false;
            default:
                return IsPointerIndirection(operation) &&
                    IsReadOnlyPointerExpression(GetFirstChildOperation(operation), throughCasts);
        }
    }

    // True for an element, a target or a member of a target of a pointer to const.
    private bool IsReadOnlyPlace(IOperation operation, bool throughCasts = false)
    {
        if (operation.Syntax.IsKind(SyntaxKind.PointerIndirectionExpression))
            return IsReadOnlyPointerExpression(GetFirstChildOperation(operation), throughCasts);
        return operation.Kind switch
        {
            OperationKind.None when operation.Syntax.IsKind(SyntaxKind.ElementAccessExpression) =>
                IsReadOnlyPointerExpression(GetFirstChildOperation(operation), throughCasts),
            OperationKind.InlineArrayAccess =>
                IsReadOnlyPlace(((IInlineArrayAccessOperation)operation).Instance, throughCasts),
            OperationKind.FieldReference => IsReadOnlyFieldPlace((IFieldReferenceOperation)operation, throughCasts),
            _ => false
        };
    }

    private bool IsReadOnlyFieldPlace(IFieldReferenceOperation field, bool throughCasts)
    {
        if (field.Instance is not { } instance)
            return false;
        if (IsPointerMemberAccess(field))
        {
            return IsReadOnlyPointerExpression(
                instance.Type is IPointerTypeSymbol ? instance : GetFirstChildOperation(instance),
                throughCasts);
        }
        return IsReadOnlyPlace(instance, throughCasts);
    }

    // C++ cannot give a pointer to const to a place that holds a plain pointer.
    private void RejectDroppedConst(ITypeSymbol? type, IOperation value, bool destinationIsReadOnly)
    {
        if (type is not IPointerTypeSymbol || destinationIsReadOnly || !IsReadOnlyPointerExpression(value))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ViewEscape,
            value.Syntax.GetLocation(),
            value.Syntax.ToString()));
    }

    private bool IsCastToMutableInlineArray(IFieldReferenceOperation field, IOperation fieldInstance) =>
        IsInlineArrayMember(field) && !(field.Parent is { } parent && IsPointerElement(parent)) &&
        !IsReadOnlyPlace(field) &&
        CudaStorageAnalysis.IsConstInCuda(fieldInstance, function);

    private bool IsInlineArrayBufferField(IFieldSymbol field) =>
        plan.IsInlineArrayBufferField(field);

    private bool IsInlineArrayElementField(IFieldSymbol field) =>
        plan.TryGetField(field, out var fieldPlan) && fieldPlan.IsInlineArrayElementField;

    private static bool IsPointerMemberAccess(IFieldReferenceOperation field) =>
        CudaStorageAnalysis.IsPointerMember(field);

    private static bool IsPointerElement(IOperation operation) =>
        CudaStorageAnalysis.IsPointerElement(operation);

    private ITypeSymbol? ResolveType(ITypeSymbol? type)
    {
        if (type is null || !hasTypeParameters)
            return type;
        if (IsNonGenericSpecialType(type.SpecialType) ||
            type is INamedTypeSymbol { IsGenericType: false })
        {
            return type;
        }
        if (resolvedTypes is not null && resolvedTypes.TryGetValue(type, out var cached))
            return cached;
        var resolved = plan.SubstituteType(type, function);
        resolvedTypes ??= new Dictionary<ITypeSymbol, ITypeSymbol>(ReferenceEqualityComparer.Instance);
        resolvedTypes[type] = resolved;
        return resolved;
    }

    private static bool IsNonGenericSpecialType(SpecialType specialType) => specialType is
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
        SpecialType.System_String or
        SpecialType.System_IntPtr or
        SpecialType.System_UIntPtr;

    private static string? TryFormatPrimitiveSpecialType(SpecialType specialType) => specialType switch
    {
        SpecialType.System_Void => "void",
        SpecialType.System_Boolean => "bool",
        SpecialType.System_SByte => "signed char",
        SpecialType.System_Byte => "unsigned char",
        SpecialType.System_Int16 => "short",
        SpecialType.System_UInt16 => "unsigned short",
        SpecialType.System_Char => "unsigned short",
        SpecialType.System_Int32 => "int",
        SpecialType.System_UInt32 => "unsigned int",
        SpecialType.System_Int64 => "long long",
        SpecialType.System_UInt64 => "unsigned long long",
        SpecialType.System_Single => "float",
        SpecialType.System_Double => "double",
        _ => null
    };

    private static string? TryFormatPrimitivePointerSpecialType(SpecialType specialType) => specialType switch
    {
        SpecialType.System_Void => "void*",
        SpecialType.System_Boolean => "bool*",
        SpecialType.System_SByte => "signed char*",
        SpecialType.System_Byte => "unsigned char*",
        SpecialType.System_Int16 => "short*",
        SpecialType.System_UInt16 => "unsigned short*",
        SpecialType.System_Char => "unsigned short*",
        SpecialType.System_Int32 => "int*",
        SpecialType.System_UInt32 => "unsigned int*",
        SpecialType.System_Int64 => "long long*",
        SpecialType.System_UInt64 => "unsigned long long*",
        SpecialType.System_Single => "float*",
        SpecialType.System_Double => "double*",
        _ => null
    };

    private static string? TryFormatReadOnlyPrimitivePointerSpecialType(SpecialType specialType) => specialType switch
    {
        SpecialType.System_Void => "const void*",
        SpecialType.System_Boolean => "const bool*",
        SpecialType.System_SByte => "const signed char*",
        SpecialType.System_Byte => "const unsigned char*",
        SpecialType.System_Int16 => "const short*",
        SpecialType.System_UInt16 => "const unsigned short*",
        SpecialType.System_Char => "const unsigned short*",
        SpecialType.System_Int32 => "const int*",
        SpecialType.System_UInt32 => "const unsigned int*",
        SpecialType.System_Int64 => "const long long*",
        SpecialType.System_UInt64 => "const unsigned long long*",
        SpecialType.System_Single => "const float*",
        SpecialType.System_Double => "const double*",
        _ => null
    };

    private static string? TryFormatNativeIntegerType(ITypeSymbol type) => type.SpecialType switch
    {
        SpecialType.System_IntPtr when type.IsNativeIntegerType => "ptrdiff_t",
        SpecialType.System_UIntPtr when type.IsNativeIntegerType => "size_t",
        _ => null
    };

    private static string? TryFormatPrimitivePointerType(ITypeSymbol pointed, bool deepReadOnly)
    {
        var specialType = pointed.SpecialType;
        var pointerName = deepReadOnly
            ? TryFormatReadOnlyPrimitivePointerSpecialType(specialType)
            : TryFormatPrimitivePointerSpecialType(specialType);
        if (pointerName is not null)
            return pointerName;
        if (specialType == SpecialType.System_IntPtr && pointed.IsNativeIntegerType)
            return deepReadOnly ? "const ptrdiff_t*" : "ptrdiff_t*";
        if (specialType == SpecialType.System_UIntPtr && pointed.IsNativeIntegerType)
            return deepReadOnly ? "const size_t*" : "size_t*";
        return null;
    }

    private string FormatType(ITypeSymbol type, bool deepReadOnly, Location location) =>
        FormatTypeCore(type, deepReadOnly, location, locationSyntax: null);

    private string FormatType(ITypeSymbol type, bool deepReadOnly, SyntaxNode locationSyntax) =>
        FormatTypeCore(type, deepReadOnly, location: null, locationSyntax);

    private string FormatTypeCore(
        ITypeSymbol type,
        bool deepReadOnly,
        Location? location,
        SyntaxNode? locationSyntax)
    {
        if (TryFormatPrimitiveSpecialType(type.SpecialType) is { } directPrimitive)
            return directPrimitive;
        if (TryFormatNativeIntegerType(type) is { } directNativeInteger)
            return directNativeInteger;
        var resolved = ResolveType(type)!;
        if (!ReferenceEquals(resolved, type))
        {
            if (TryFormatPrimitiveSpecialType(resolved.SpecialType) is { } primitive)
                return primitive;
            if (TryFormatNativeIntegerType(resolved) is { } resolvedNativeInteger)
                return resolvedNativeInteger;
        }
        if (resolved is IPointerTypeSymbol { PointedAtType.SpecialType: not SpecialType.None } pointer &&
            TryFormatPrimitivePointerType(pointer.PointedAtType, deepReadOnly) is { } pointerName)
        {
            return pointerName;
        }
        if (deepReadOnly)
        {
            if (formattedReadOnlyTypes is not null &&
                formattedReadOnlyTypes.TryGetValue(resolved, out var cachedReadOnly))
            {
                return cachedReadOnly;
            }
            var formattedReadOnly = plan.FormatType(
                resolved,
                true,
                location ?? locationSyntax?.GetLocation() ?? Location.None);
            if (IsCacheableTypeName(formattedReadOnly))
            {
                formattedReadOnlyTypes ??= new Dictionary<ITypeSymbol, string>(ReferenceEqualityComparer.Instance);
                formattedReadOnlyTypes[resolved] = formattedReadOnly;
            }
            return formattedReadOnly;
        }
        if (formattedTypes is not null && formattedTypes.TryGetValue(resolved, out var cached))
            return cached;
        var formatted = plan.FormatType(
            resolved,
            false,
            location ?? locationSyntax?.GetLocation() ?? Location.None);
        if (IsCacheableTypeName(formatted))
        {
            formattedTypes ??= new Dictionary<ITypeSymbol, string>(ReferenceEqualityComparer.Instance);
            formattedTypes[resolved] = formatted;
        }
        return formatted;
    }

    private static bool IsCacheableTypeName(string formatted) =>
        !formatted.Contains("csharp2cuda_unsupported_type", StringComparison.Ordinal) &&
        !formatted.Contains("csharp2cuda_invalid", StringComparison.Ordinal);
}
