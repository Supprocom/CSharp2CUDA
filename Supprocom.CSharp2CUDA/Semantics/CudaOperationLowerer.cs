using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Supprocom.CSharp2CUDA.Emission;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaOperationLowerer(
    CudaEmissionPlan plan,
    CudaFunctionPlan function,
    ImmutableArray<Diagnostic>.Builder diagnostics)
{
    private readonly SemanticModel semanticModel = function.Model;
    private readonly Dictionary<ISymbol, CudaViewMutability> viewMutabilities =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<SwitchStatementSyntax, string> patternSwitchBreakLabels = [];
    private readonly Dictionary<GotoStatementSyntax, string> switchGotoLabels = [];
    private readonly bool hasUserGoto = function.Syntax.Body is { } body &&
        body.DescendantNodes(static node => node is not LocalFunctionStatementSyntax)
            .OfType<GotoStatementSyntax>()
            .Any(static branch => branch.IsKind(SyntaxKind.GotoStatement));
    // Pointer locals declared as pointers to const.
    private readonly HashSet<ILocalSymbol> readOnlyPointerLocals = new(SymbolEqualityComparer.Default);
    // The variable that the members of the object initializer being lowered belong to.
    private string? initializedObject;
    private const string ConstructedName = "csharp2cuda_constructed";
    private int temporaryIndex;
    private int labelIndex;
    // The rows of the arrays that have more than one, declared at the start of the function.
    private readonly List<CudaStatementIr> rows = [];
    // The names of the collections that the enclosing foreach loops go through.
    private readonly Dictionary<ForEachStatementSyntax, string> collectionNames = [];
    private readonly Dictionary<ITypeSymbol, ITypeSymbol> resolvedTypes =
        new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ITypeSymbol, string> formattedTypes =
        new(SymbolEqualityComparer.Default);
    private Dictionary<ITypeSymbol, string>? formattedReadOnlyTypes;
    private readonly Dictionary<ISymbol, (CudaStructLayout Layout, CudaFieldLayout Field)?> fieldLayouts =
        new(SymbolEqualityComparer.Default);

    public CudaFunctionBodyIr? Lower()
    {
        if (function.Asm is { } asm)
            return LowerAsmBody(asm);
        if (function.HasAsmAttribute)
            return null;
        var body = LowerFunctionBody();
        return body is null || (rows.Count == 0 && functionsSharedDeclarations.Count == 0)
            ? body
            : new CudaFunctionBodyIr(body.Body with
            {
                Statements = [.. rows, .. functionsSharedDeclarations, .. body.Body.Statements]
            });
    }

    private CudaFunctionBodyIr? LowerFunctionBody()
    {
        if (function.Syntax.Node is RecordDeclarationSyntax record)
            return LowerRecordConstructor(record);

        if (function.IsConstructor)
            return LowerDeclaredConstructor();

        if (function.Syntax.Body is not null)
            return new CudaFunctionBodyIr(LowerBlock(function.Syntax.Body));

        if (function.Syntax.ExpressionBodyExpression is { } expression)
        {
            var contextualConversion = FindContextualConversionOperation(
                semanticModel.GetOperation(function.Syntax.Node) ??
                    (function.Syntax.ExpressionBody is { } arrow ? semanticModel.GetOperation(arrow) : null),
                expression);
            CudaStatementIr statement = function.Symbol.ReturnsVoid
                ? new CudaExpressionStatementIr(
                    LowerExpression(expression),
                    expression.GetLocation())
                : new CudaReturnStatementIr(
                    function.Symbol.ReturnsByRef || function.Symbol.ReturnsByRefReadonly
                        ? LowerReferenceExpression(expression)
                        : contextualConversion is null
                            ? LowerExpression(expression)
                            : LowerOperation(contextualConversion),
                    expression.GetLocation());
            return new CudaFunctionBodyIr(new CudaBlockStatementIr(
                [statement],
                function.Syntax.GetLocation()));
        }

        ReportUnsupported(function.Syntax.Node);
        return null;
    }

    // A declared constructor starts from zero, or from what this(...) constructs, then runs the initializers of its
    // record and its body.
    private CudaFunctionBodyIr LowerDeclaredConstructor()
    {
        var location = function.Syntax.Identifier.GetLocation();
        var type = function.Symbol.ContainingType;
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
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
            AddRecordInitializers(record, statements);
        if (function.Syntax.Body is { } body)
            statements.AddRange(LowerBlock(body).Statements);
        else if (function.Syntax.ExpressionBodyExpression is { } expression)
        {
            statements.Add(new CudaExpressionStatementIr(LowerExpression(expression), expression.GetLocation()));
        }
        statements.Add(new CudaReturnStatementIr(ReferenceExpression(ConstructedName, type, location), location));
        return new CudaFunctionBodyIr(new CudaBlockStatementIr(statements.ToImmutable(), function.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerThisConstructor(ConstructorInitializerSyntax syntax)
    {
        var operation = semanticModel.GetOperation(syntax);
        if (operation is IExpressionStatementOperation statement)
            operation = statement.Operation;
        if (operation is not IInvocationOperation { TargetMethod: { } constructor } invocation)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }
        var structure = function.Symbol.ContainingType;
        if (constructor.IsImplicitlyDeclared && invocation.Arguments.IsEmpty)
            return ValueExpression(new CudaValueIr("{}", structure, CudaEffectIr.None, true, syntax.GetLocation()));
        if (CudaEmissionPlan.IsGeneratedRecordMember(constructor) &&
            !CudaEmissionPlan.HasRecordInitializers(constructor) &&
            plan.TryGetStruct(structure, out var recordPlan))
        {
            return LowerPositionalRecordCreation(invocation.Arguments, syntax, structure, constructor, recordPlan);
        }
        var target = plan.ResolveMethod(constructor, function);
        return plan.GetCallPlan(target) is { Kind: CudaCallKind.PlannedFunction } call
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = LowerConstructorArguments(creationArguments, target, prefix);
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(call.Format(arguments), structure, CudaEffectIr.Call, false, syntax.GetLocation()));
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
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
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
                $"({constructed}).{plan.GetIdentifier(components[index])}",
                new CudaValueIr(
                    parameter.RefKind == RefKind.None ? plan.GetIdentifier(parameter) : $"*({plan.GetIdentifier(parameter)})",
                    parameter.Type,
                    CudaEffectIr.Read,
                    true,
                    location),
                location));
        }
        AddRecordInitializers(record, statements);
        statements.Add(new CudaReturnStatementIr(ReferenceExpression(constructed, type, location), location));
        return new CudaFunctionBodyIr(new CudaBlockStatementIr(statements.ToImmutable(), record.GetLocation()));
    }

    private void AddRecordInitializers(
        TypeDeclarationSyntax record,
        ImmutableArray<CudaStatementIr>.Builder statements)
    {
        foreach (var (member, clause) in CudaFunctionSource.GetInstanceInitializers(record))
        {
            var symbol = semanticModel.GetDeclaredSymbol(member);
            var value = semanticModel.GetOperation(clause) switch
            {
                IFieldInitializerOperation field => field.Value,
                IPropertyInitializerOperation property => property.Value,
                _ => null
            };
            if (symbol is null || value is null)
            {
                ReportUnsupported(member);
                continue;
            }
            var lowered = LowerOperation(value);
            statements.AddRange(lowered.Prefix);
            statements.Add(CreateAssignmentStatement(
                $"({ConstructedName}).{plan.GetIdentifier(symbol)}",
                lowered.Value,
                clause.GetLocation()));
        }
    }

    // True when the member is the property that C# generates from a parameter of the record.
    private static bool IsGeneratedComponent(CudaStructPlan structure, ISymbol component) =>
        structure.Properties.Any(property =>
            property.Declaration is ParameterSyntax &&
            string.Equals(property.Symbol.Name, component.Name, StringComparison.Ordinal));

    private CudaBlockStatementIr LowerBlock(BlockSyntax syntax) =>
        new(ScopeAroundLabels(LowerStatements(syntax.Statements)), syntax.GetLocation());

    // A user goto in C++ may not jump past a temporary introduced for a lowered statement in the same block.
    private ImmutableArray<CudaStatementIr> ScopeAroundLabels(ImmutableArray<CudaStatementIr> statements)
    {
        if (!hasUserGoto || !statements.Any(ContainsDirectLabel))
            return statements;
        var result = ImmutableArray.CreateBuilder<CudaStatementIr>(statements.Length);
        foreach (var statement in statements)
            AddScopedAroundLabels(statement, result);
        return result.ToImmutable();
    }

    private static bool ContainsDirectLabel(CudaStatementIr statement) => statement switch
    {
        CudaLabelStatementIr => true,
        CudaStatementGroupIr group => group.Statements.Any(ContainsDirectLabel),
        _ => false
    };

    private static bool IsUserDeclaration(CudaStatementIr statement) => statement switch
    {
        CudaVariableDeclarationStatementIr or CudaFixedArrayDeclarationStatementIr or
            CudaStorageDeclarationStatementIr => true,
        CudaStatementGroupIr group => group.Statements.Any(IsUserDeclaration),
        _ => false
    };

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

    private CudaStatementIr LowerStatement(StatementSyntax syntax) => syntax switch
    {
        BlockSyntax block => LowerBlock(block),
        LocalDeclarationStatementSyntax declaration => LowerLocalDeclaration(declaration),
        ExpressionStatementSyntax expression => new CudaExpressionStatementIr(
            LowerExpression(expression.Expression),
            expression.GetLocation()),
        IfStatementSyntax conditional => new CudaIfStatementIr(
            LowerCondition(conditional, conditional.Condition),
            LowerStatement(conditional.Statement),
            conditional.Else is null ? null : LowerStatement(conditional.Else.Statement),
            conditional.GetLocation()),
        WhileStatementSyntax loop => new CudaWhileStatementIr(
            LowerCondition(loop, loop.Condition),
            LowerStatement(loop.Statement),
            loop.GetLocation()),
        DoStatementSyntax loop => new CudaDoWhileStatementIr(
            ScopeForContinue(LowerStatement(loop.Statement), loop, loop.Statement),
            LowerCondition(loop, loop.Condition),
            $"csharp2cuda_do_continue_{labelIndex++}",
            loop.GetLocation()),
        ForStatementSyntax loop => LowerFor(loop),
        ForEachStatementSyntax loop => LowerForEach(loop),
        SwitchStatementSyntax selection => LowerSwitch(selection),
        LabeledStatementSyntax labeled => LowerLabeledStatement(labeled),
        GotoStatementSyntax branch => LowerGotoStatement(branch),
        ReturnStatementSyntax returned => LowerReturn(returned),
        BreakStatementSyntax statement => LowerBreak(statement),
        ContinueStatementSyntax statement => new CudaContinueStatementIr(statement.GetLocation()),
        LocalFunctionStatementSyntax statement => new CudaEmptyStatementIr(
            statement.GetLocation()),
        EmptyStatementSyntax statement => new CudaEmptyStatementIr(statement.GetLocation()),
        _ => UnsupportedStatement(syntax)
    };

    private CudaReturnStatementIr LowerReturn(ReturnStatementSyntax syntax)
    {
        if (syntax.Expression is null)
        {
            // A constructor's function returns the value it constructs.
            return new CudaReturnStatementIr(
                function.IsConstructor
                    ? ReferenceExpression(ConstructedName, function.Symbol.ContainingType, syntax.GetLocation())
                    : null,
                syntax.GetLocation());
        }
        var returned = semanticModel.GetOperation(syntax) is IReturnOperation operation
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

    private CudaStatementIr LowerLocalDeclaration(LocalDeclarationStatementSyntax syntax)
    {
        if (plan.TryGetStorageDeclaration(syntax, out var storage))
        {
            return new CudaStorageDeclarationStatementIr(
                FormatType(storage.ElementType, false, syntax.Declaration.Type.GetLocation()),
                plan.GetIdentifier(storage.Symbol),
                storage.Kind,
                storage.Length,
                storage.Alignment,
                syntax.GetLocation());
        }

        if (plan.TryGetFixedLocalArray(syntax, out var fixedArray))
            return LowerFixedArray(syntax, fixedArray);

        if (TryLowerRuntimeStackAllocDeclaration(syntax, out var runtimeStackAlloc))
            return runtimeStackAlloc;

        return LowerVariableDeclaration(
            syntax.Declaration,
            syntax.Modifiers,
            syntax.GetLocation());
    }

    // .NET zeroes locals. A pointer to one, or the elements of a buffer in it, can be read before every part is
    // assigned, so those start as zero here too.
    private bool IsReadableWithoutAssignment(ILocalSymbol local, VariableDeclaratorSyntax variable)
    {
        if (HasBuffer(local.Type))
            return true;
        var member = variable.Ancestors().First(static node =>
            node is MemberDeclarationSyntax or LocalFunctionStatementSyntax);
        return member.DescendantNodes()
            .OfType<PrefixUnaryExpressionSyntax>()
            .Where(static address => address.IsKind(SyntaxKind.AddressOfExpression))
            .Any(address => address.Operand.DescendantNodesAndSelf()
                .OfType<IdentifierNameSyntax>()
                .Any(name => SymbolEqualityComparer.Default.Equals(semanticModel.GetSymbolInfo(name).Symbol, local)));

        static bool HasBuffer(ITypeSymbol type) =>
            type is INamedTypeSymbol { IsValueType: true, SpecialType: SpecialType.None } structure &&
            (structure.GetAttributes().Any(static attribute => string.Equals(attribute.AttributeClass?.Name, "InlineArrayAttribute", StringComparison.Ordinal)) ||
                structure.GetMembers().OfType<IFieldSymbol>().Any(field =>
                    !field.IsStatic && (field.IsFixedSizeBuffer || HasBuffer(field.Type))));
    }

    private CudaStatementGroupIr LowerVariableDeclaration(
        VariableDeclarationSyntax declaration,
        SyntaxTokenList modifiers,
        Location location)
    {
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        foreach (var variable in declaration.Variables)
        {
            if (semanticModel.GetDeclaredSymbol(variable) is not ILocalSymbol local)
                continue;
            if (local.RefKind != RefKind.None)
            {
                if (variable.Initializer is null)
                {
                    ReportUnsupported(variable);
                    continue;
                }
                var reference = LowerReferenceExpression(variable.Initializer.Value);
                statements.AddRange(reference.Prefix);
                var refDeepReadOnly = local.Type is IPointerTypeSymbol && reference.Value.HoldsReadOnlyPointer;
                var typeName = FormatType(
                    local.Type,
                    refDeepReadOnly,
                    declaration.Type.GetLocation());
                if (refDeepReadOnly)
                    readOnlyPointerLocals.Add(local);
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
                    plan.GetIdentifier(local),
                    reference.Value,
                    false,
                    variable.GetLocation()));
                continue;
            }
            CudaExpressionIr? initializer = null;
            if (variable.Initializer is not null)
            {
                var contextualConversion = FindContextualConversionOperation(
                    semanticModel.GetOperation(variable),
                    variable.Initializer.Value);
                initializer = contextualConversion is null
                    ? LowerExpression(variable.Initializer.Value)
                    : LowerOperation(contextualConversion);
            }
            else if (IsReadableWithoutAssignment(local, variable))
            {
                initializer = ValueExpression(new CudaValueIr(
                    "{}",
                    local.Type,
                    CudaEffectIr.None,
                    true,
                    variable.GetLocation()));
            }
            else if (local.Type is IPointerTypeSymbol && plan.IsArrayHolder(local))
            {
                initializer = ValueExpression(new CudaValueIr(
                    "{}",
                    local.Type,
                    CudaEffectIr.None,
                    true,
                    variable.GetLocation()));
            }
            if (initializer is not null)
                statements.AddRange(initializer.Prefix);
            var viewMutability = initializer?.Value.ViewMutability ?? CudaViewMutability.None;
            if (viewMutability != CudaViewMutability.None)
                viewMutabilities[local] = viewMutability;

            var deepReadOnly = variable.Initializer?.Value is InvocationExpressionSyntax invocation &&
                semanticModel.GetSymbolInfo(invocation).Symbol is IMethodSymbol method &&
                GetCallPlan(method)?.Kind == CudaCallKind.Unwrap;
            var readOnlyPointer = local.Type is IPointerTypeSymbol &&
                (deepReadOnly ||
                 viewMutability == CudaViewMutability.ReadOnly ||
                 initializer?.Value.PointsToReadOnly == true ||
                 variable.Initializer?.Value is { } initializerSyntax &&
                 semanticModel.GetOperation(initializerSyntax) is { } initializerOperation &&
                 IsReadOnlyPointerExpression(initializerOperation));
            if (readOnlyPointer)
                readOnlyPointerLocals.Add(local);
            var localTypeName = TryGetFunctionsLocalTypeName(
                local,
                variable.Initializer?.Value,
                declaration.Type.GetLocation()) ??
                FormatType(
                    local.Type,
                    deepReadOnly || viewMutability == CudaViewMutability.ReadOnly || readOnlyPointer,
                    declaration.Type.GetLocation());
            statements.Add(new CudaVariableDeclarationStatementIr(
                localTypeName,
                plan.GetIdentifier(local),
                initializer?.Value,
                modifiers.Any(SyntaxKind.ConstKeyword),
                variable.GetLocation()));
        }
        return new CudaStatementGroupIr(statements.ToImmutable(), location);
    }

    private CudaStatementGroupIr LowerFixedArray(
        LocalDeclarationStatementSyntax syntax,
        CudaFixedLocalArrayPlan fixedArray)
    {
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        if (fixedArray.Length == 0)
        {
            var elementName = FormatType(
                fixedArray.ElementType,
                false,
                syntax.Declaration.Type.GetLocation());
            var viewName = fixedArray.IsReadOnly
                ? "csharp2cuda_readonly_array_view"
                : "csharp2cuda_array_view";
            var mutability = fixedArray.IsReadOnly
                ? CudaViewMutability.ReadOnly
                : CudaViewMutability.Writable;
            viewMutabilities[fixedArray.Symbol] = mutability;
            statements.Add(new CudaVariableDeclarationStatementIr(
                $"{viewName}<{elementName}>",
                plan.GetIdentifier(fixedArray.Symbol),
                new CudaValueIr(
                    $"{viewName}<{elementName}>(nullptr, 0, false)",
                    fixedArray.Symbol.Type,
                    CudaEffectIr.None,
                    false,
                    syntax.GetLocation())
                {
                    ViewMutability = mutability
                },
                false,
                syntax.GetLocation()));
            return new CudaStatementGroupIr(statements.ToImmutable(), syntax.GetLocation());
        }
        var initializers = ImmutableArray.CreateBuilder<CudaValueIr>();
        var declarationOperation = semanticModel.GetOperation(
            syntax.Declaration.Variables[0]);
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
                    if (!semanticModel.GetConstantValue(fixedArray.Initializers[index]).HasValue)
                        initializers[index] = PinValue(initializers[index], statements);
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
        var elementTypeName = FormatType(fixedArray.ElementType, false, syntax.Declaration.Type.GetLocation());
        var creation = CudaEmissionPlan.WithoutParentheses(syntax.Declaration.Variables[0].Initializer!.Value);
        if (plan.TryGetLoopRows(creation, out var holders))
        {
            LowerArrayRow(fixedArray, elementTypeName, holders, initializers, syntax.GetLocation(), statements);
            return new CudaStatementGroupIr(statements.ToImmutable(), syntax.GetLocation());
        }
        statements.Add(new CudaFixedArrayDeclarationStatementIr(
            elementTypeName,
            NewTemporaryName() + "_storage",
            fixedArray.Length,
            fixedArray.IsReadOnly,
            initializers.ToImmutable(),
            syntax.GetLocation())
        {
            BindingKind = bindingKind,
            BindingName = plan.GetIdentifier(fixedArray.Symbol),
            ZeroInitialize = fixedArray.ZeroInitialize
        });
        return new CudaStatementGroupIr(statements.ToImmutable(), syntax.GetLocation());
    }

    // Takes a row that no variable points into, fills it as C# fills a new array, and binds the variable to it.
    // Each row has one unused element after the array, so that the end of one row is not the start of the next.
    private void LowerArrayRow(
        CudaFixedLocalArrayPlan array,
        string elementTypeName,
        ImmutableArray<CudaArrayHolder> holders,
        ImmutableArray<CudaValueIr>.Builder initializers,
        Location location,
        ImmutableArray<CudaStatementIr>.Builder statements)
    {
        var intType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        var name = NewTemporaryName();
        var table = name + "_rows";
        var row = name + "_row";
        var storage = name + "_storage";
        rows.Add(new CudaVariableDeclarationStatementIr(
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
            var taken = string.Join(" || ", holders.Select(holder =>
                $"csharp2cuda_points_into({HeldAddress(holder)}, {table}[{row}])"));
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
                $"csharp2cuda_for_continue_{labelIndex++}",
                location));
        }

        var bound = plan.GetIdentifier(array.Symbol);
        var view = array.IsReadOnly ? "csharp2cuda_readonly_array_view" : "csharp2cuda_array_view";
        statements.Add(array.IsPointer
            ? Declare(elementTypeName + "*", bound, storage)
            : Declare($"{view}<{elementTypeName}>", $"{bound}({storage}, {length}, false)", null));
    }

    private string HeldAddress(CudaArrayHolder holder)
    {
        if (holder.Variable is not { } symbol)
            return collectionNames[holder.Collection!] + ".data";
        var (type, refKind) = symbol is ILocalSymbol local
            ? (local.Type, local.RefKind)
            : (((IParameterSymbol)symbol).Type, RefKind.None);
        var name = plan.GetIdentifier(symbol);
        return refKind != RefKind.None || type is IPointerTypeSymbol ? name : name + ".data";
    }

    private CudaForStatementIr LowerFor(ForStatementSyntax syntax)
    {
        var initializers = ImmutableArray.CreateBuilder<CudaStatementIr>();
        if (syntax.Declaration is not null)
            initializers.Add(LowerVariableDeclaration(
                syntax.Declaration,
                default,
                syntax.Declaration.GetLocation()));
        foreach (var initializer in syntax.Initializers)
        {
            initializers.Add(new CudaExpressionStatementIr(
                LowerExpression(initializer),
                initializer.GetLocation()));
        }

        var incrementors = syntax.Incrementors
            .Select(LowerExpression)
            .ToImmutableArray();
        return new CudaForStatementIr(
            initializers.ToImmutable(),
            syntax.Condition is null ? null : LowerCondition(syntax, syntax.Condition),
            incrementors,
            ScopeForContinue(LowerStatement(syntax.Statement), syntax, syntax.Statement),
            $"csharp2cuda_for_continue_{labelIndex++}",
            syntax.GetLocation());
    }

    // continue is a goto to a label after the body, which C++ does not allow past a declaration of the same block.
    private static CudaStatementIr ScopeForContinue(CudaStatementIr body, StatementSyntax loop, StatementSyntax statement)
    {
        var continues = loop.DescendantNodes(node => node == loop || node is not
                (ForStatementSyntax or ForEachStatementSyntax or WhileStatementSyntax or DoStatementSyntax or
                    LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax))
            .OfType<ContinueStatementSyntax>()
            .Any();
        return continues && body is not CudaBlockStatementIr
            ? new CudaBlockStatementIr([body], statement.GetLocation())
            : body;
    }

    // A jump over these statements would cross a declaration.
    private static bool DeclaresInItsScope(CudaStatementIr statement) => statement switch
    {
        CudaStatementGroupIr group => group.Statements.Any(DeclaresInItsScope),
        CudaVariableDeclarationStatementIr or CudaFixedArrayDeclarationStatementIr => true,
        CudaExpressionStatementIr expression => !expression.Expression.Prefix.IsEmpty,
        CudaIfStatementIr conditional => !conditional.Condition.Prefix.IsEmpty,
        CudaReturnStatementIr returned => returned.Expression is { Prefix.IsEmpty: false },
        CudaSwitchStatementIr selection => !selection.Value.Prefix.IsEmpty,
        _ => false
    };

    private CudaStatementGroupIr LowerLabeledStatement(LabeledStatementSyntax syntax)
    {
        if (semanticModel.GetDeclaredSymbol(syntax) is not ILabelSymbol label)
            return new CudaStatementGroupIr([UnsupportedStatement(syntax)], syntax.GetLocation());
        var target = new CudaLabelStatementIr(
            plan.GetIdentifier(label),
            syntax.Identifier.GetLocation());
        return new CudaStatementGroupIr(
            [target, LowerStatement(syntax.Statement)],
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

    private CudaStatementIr LowerGotoStatement(GotoStatementSyntax syntax)
    {
        if (syntax.IsKind(SyntaxKind.GotoStatement))
        {
            if (syntax.Expression is null ||
                semanticModel.GetSymbolInfo(syntax.Expression).Symbol is not ILabelSymbol label ||
                JumpsBackwardAcrossLocalStorage(label, syntax))
            {
                return UnsupportedStatement(syntax);
            }
            return new CudaGotoStatementIr(plan.GetIdentifier(label), syntax.GetLocation());
        }
        if ((syntax.IsKind(SyntaxKind.GotoCaseStatement) || syntax.IsKind(SyntaxKind.GotoDefaultStatement)) &&
            switchGotoLabels.TryGetValue(syntax, out var targetLabel))
        {
            return new CudaGotoStatementIr(targetLabel, syntax.GetLocation());
        }
        return UnsupportedStatement(syntax);
    }

    private Dictionary<SwitchSectionSyntax, string> RegisterSwitchGotoTargets(SwitchStatementSyntax syntax)
    {
        var sectionLabels = new Dictionary<SwitchSectionSyntax, string>();
        var gotos = syntax.DescendantNodes(node => node == syntax || node is not
                (SwitchStatementSyntax or LocalFunctionStatementSyntax or AnonymousFunctionExpressionSyntax))
            .OfType<GotoStatementSyntax>()
            .Where(static branch => branch.IsKind(SyntaxKind.GotoCaseStatement) || branch.IsKind(SyntaxKind.GotoDefaultStatement));
        foreach (var branch in gotos)
        {
            SwitchSectionSyntax? targetSection = null;
            if (branch.IsKind(SyntaxKind.GotoDefaultStatement))
            {
                targetSection = syntax.Sections.FirstOrDefault(static section =>
                    section.Labels.Any(static label => label is DefaultSwitchLabelSyntax));
            }
            else if (branch.Expression is not null)
            {
                var targetConstant = semanticModel.GetConstantValue(branch.Expression);
                if (targetConstant.HasValue)
                {
                    targetSection = syntax.Sections.FirstOrDefault(section =>
                        section.Labels.OfType<CaseSwitchLabelSyntax>().Any(label =>
                        {
                            var labelConstant = semanticModel.GetConstantValue(label.Value);
                            return labelConstant.HasValue && Equals(labelConstant.Value, targetConstant.Value);
                        }));
                }
            }
            if (targetSection is null)
                continue;
            if (!sectionLabels.TryGetValue(targetSection, out var sectionLabel))
            {
                sectionLabel = $"csharp2cuda_switch_case_{labelIndex++}";
                sectionLabels[targetSection] = sectionLabel;
            }
            switchGotoLabels[branch] = sectionLabel;
        }
        return sectionLabels;
    }

    // C# gives all sections of a switch one scope, C++ does not allow a case label after a declaration in it.
    private ImmutableArray<CudaStatementIr> LowerSwitchSection(
        SwitchStatementSyntax selection,
        SwitchSectionSyntax section,
        Dictionary<SwitchSectionSyntax, string> sectionLabels)
    {
        var statements = ScopeAroundLabels(LowerStatements(section.Statements));
        if (section != selection.Sections[^1] && statements.Any(DeclaresInItsScope))
        {
            var locals = section.DescendantNodes()
                .OfType<VariableDeclaratorSyntax>()
                .Select(declarator => semanticModel.GetDeclaredSymbol(declarator))
                .OfType<ILocalSymbol>()
                .ToHashSet<ISymbol>(SymbolEqualityComparer.Default);
            var usedElsewhere = selection.Sections
                .Where(other => other != section)
                .SelectMany(static other => other.DescendantNodes().OfType<IdentifierNameSyntax>())
                .Any(name => semanticModel.GetSymbolInfo(name).Symbol is { } symbol && locals.Contains(symbol));
            if (!usedElsewhere)
                statements = [new CudaBlockStatementIr(statements, section.GetLocation())];
        }
        return sectionLabels.TryGetValue(section, out var sectionLabel)
            ? [new CudaLabelStatementIr(sectionLabel, section.GetLocation()), .. statements]
            : statements;
    }

    private CudaForStatementIr LowerForEach(ForEachStatementSyntax syntax)
    {
        var collectionType = semanticModel.GetTypeInfo(syntax.Expression).Type;
        if (semanticModel.GetDeclaredSymbol(syntax) is not ILocalSymbol iteration)
            return InvalidForEach(syntax);
        if (!plan.IsArrayViewType(collectionType))
        {
            return plan.TryGetInlineArray(ResolveType(collectionType), out var element, out var length)
                ? LowerInlineArrayForEach(syntax, iteration, collectionType!, element, length)
                : InvalidForEach(syntax);
        }

        var collection = LowerExpression(syntax.Expression);
        var initializers = ImmutableArray.CreateBuilder<CudaStatementIr>();
        initializers.AddRange(collection.Prefix);
        var collectionName = NewTemporaryName();
        collectionNames[syntax] = collectionName;
        initializers.Add(new CudaVariableDeclarationStatementIr(
            FormatType(
                collection.Value.Type!,
                collection.Value.ViewMutability == CudaViewMutability.ReadOnly,
                syntax.Expression.GetLocation()),
            collectionName,
            collection.Value,
            false,
            syntax.Expression.GetLocation()));
        var indexName = NewTemporaryName();
        var intType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        initializers.Add(new CudaVariableDeclarationStatementIr(
            "int",
            indexName,
            new CudaValueIr("0", intType, CudaEffectIr.None, true, syntax.GetLocation()),
            false,
            syntax.GetLocation()));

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
            syntax.Type.GetLocation());
        if (isReference && isReadOnlyReference)
            iterationTypeName = "const " + iterationTypeName;
        if (isReference)
            iterationTypeName += "*";
        var iterationValueType = isReference
            ? semanticModel.Compilation.CreatePointerTypeSymbol(iteration.Type)
            : iteration.Type;
        var iterationCode = isReference
            ? $"&(({collectionName})[{indexName}])"
            : $"({collectionName})[{indexName}]";
        var iterationDeclaration = new CudaVariableDeclarationStatementIr(
            iterationTypeName,
            plan.GetIdentifier(iteration),
            new CudaValueIr(
                iterationCode,
                iterationValueType,
                CudaEffectIr.Read,
                false,
                syntax.GetLocation()),
            false,
            syntax.GetLocation());
        var loweredBody = LowerStatement(syntax.Statement);
        var body = new CudaStatementGroupIr(
            [iterationDeclaration, loweredBody],
            syntax.Statement.GetLocation());
        var condition = ValueExpression(new CudaValueIr(
            $"({indexName} < {collectionName}.get_length())",
            boolType,
            CudaEffectIr.None,
            false,
            syntax.Expression.GetLocation()));
        var increment = ValueExpression(new CudaValueIr(
            $"++{indexName}",
            intType,
            CudaEffectIr.Write,
            false,
            syntax.GetLocation()));
        return new CudaForStatementIr(
            initializers.ToImmutable(),
            condition,
            [increment],
            ScopeForContinue(body, syntax, syntax.Statement),
            $"csharp2cuda_for_continue_{labelIndex++}",
            syntax.GetLocation());
    }

    private CudaForStatementIr InvalidForEach(ForEachStatementSyntax syntax)
    {
        ReportUnsupported(syntax);
        return new CudaForStatementIr(
            [],
            null,
            [],
            new CudaEmptyStatementIr(syntax.GetLocation()),
            $"csharp2cuda_for_continue_{labelIndex++}",
            syntax.GetLocation());
    }

    private CudaForStatementIr LowerInlineArrayForEach(
        ForEachStatementSyntax syntax,
        ILocalSymbol iteration,
        ITypeSymbol collectionType,
        CudaFieldPlan element,
        int length)
    {
        var initializers = ImmutableArray.CreateBuilder<CudaStatementIr>();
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
            initializers);
        var indexName = NewTemporaryName();
        var intType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        initializers.Add(new CudaVariableDeclarationStatementIr(
            "int",
            indexName,
            new CudaValueIr("0", intType, CudaEffectIr.None, true, syntax.GetLocation()),
            false,
            syntax.GetLocation()));
        var iterationTypeName = FormatType(iteration.Type, false, syntax.Type.GetLocation());
        if (isReference && isReadOnlyReference)
            iterationTypeName = "const " + iterationTypeName;
        if (isReference)
            iterationTypeName += "*";
        var iterationValueType = isReference
            ? semanticModel.Compilation.CreatePointerTypeSymbol(iteration.Type)
            : iteration.Type;
        var elementAccess = $"({accessPrefix}).{plan.GetIdentifier(element.Symbol)}[{indexName}]";
        var iterationCode = isReference ? $"&({elementAccess})" : elementAccess;
        var iterationDeclaration = new CudaVariableDeclarationStatementIr(
            iterationTypeName,
            plan.GetIdentifier(iteration),
            new CudaValueIr(iterationCode, iterationValueType, CudaEffectIr.Read, false, syntax.GetLocation()),
            false,
            syntax.GetLocation());
        var body = new CudaStatementGroupIr(
            [iterationDeclaration, LowerStatement(syntax.Statement)],
            syntax.Statement.GetLocation());
        var condition = ValueExpression(new CudaValueIr(
            $"({indexName} < {length.ToString(CultureInfo.InvariantCulture)})",
            boolType,
            CudaEffectIr.None,
            false,
            syntax.Expression.GetLocation()));
        var increment = ValueExpression(new CudaValueIr(
            $"++{indexName}",
            intType,
            CudaEffectIr.Write,
            false,
            syntax.GetLocation()));
        return new CudaForStatementIr(
            initializers.ToImmutable(),
            condition,
            [increment],
            ScopeForContinue(body, syntax, syntax.Statement),
            $"csharp2cuda_for_continue_{labelIndex++}",
            syntax.GetLocation());
    }

    private string BindInlineArrayCollection(
        ForEachStatementSyntax syntax,
        ILocalSymbol iteration,
        ITypeSymbol collectionType,
        string collectionName,
        bool isReference,
        bool isReadOnlyReference,
        ImmutableArray<CudaStatementIr>.Builder initializers)
    {
        var collectionOperation = semanticModel.GetOperation(syntax.Expression);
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
                TryBindPackedPointerInlineArray(collectionOperation, initializers, true, out var pinnedAccess))
            {
                return pinnedAccess;
            }
            var place = LowerPlace(collectionOperation);
            initializers.AddRange(place.Prefix);
            if (!isReference && place.Packed is { } packed)
                return PinnedPath(place, WithReadOnlyContainer(packed, true), initializers);
            var pointerIsConst = !isReference || isReadOnlyReference || isReadOnlySource;
            var pointerType = (pointerIsConst ? "const " : string.Empty) +
                FormatType(collectionType, false, syntax.Expression.GetLocation()) + "*";
            collectionNames[syntax] = collectionName;
            initializers.Add(new CudaVariableDeclarationStatementIr(
                pointerType,
                collectionName,
                new CudaValueIr(
                    EscapingAddress(place),
                    semanticModel.Compilation.CreatePointerTypeSymbol(collectionType),
                    place.Effects,
                    false,
                    syntax.Expression.GetLocation()),
                false,
                syntax.Expression.GetLocation()));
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
        collectionNames[syntax] = collectionName;
        initializers.Add(new CudaVariableDeclarationStatementIr(
            FormatType(collectionType, false, syntax.Expression.GetLocation()),
            collectionName,
            collection.Value,
            false,
            syntax.Expression.GetLocation()));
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

    private CudaStatementIr LowerSwitch(SwitchStatementSyntax syntax)
    {
        if (syntax.Sections.SelectMany(static section => section.Labels)
            .Any(static label => label is CasePatternSwitchLabelSyntax) &&
            semanticModel.GetOperation(syntax) is ISwitchOperation operation)
        {
            return LowerPatternSwitch(syntax, operation);
        }

        var sectionLabels = RegisterSwitchGotoTargets(syntax);
        var sections = ImmutableArray.CreateBuilder<CudaSwitchSectionIr>();
        foreach (var section in syntax.Sections)
        {
            var labels = ImmutableArray.CreateBuilder<string?>();
            foreach (var label in section.Labels)
            {
                if (label is DefaultSwitchLabelSyntax)
                {
                    labels.Add(null);
                    continue;
                }
                var value = ((CaseSwitchLabelSyntax)label).Value;
                var constant = semanticModel.GetConstantValue(value);
                if (!constant.HasValue || constant.Value is null)
                {
                    ReportUnsupported(value);
                    labels.Add("0");
                    continue;
                }
                labels.Add(FormatConstant(constant.Value, semanticModel.GetTypeInfo(value).ConvertedType));
            }
            sections.Add(new CudaSwitchSectionIr(
                labels.ToImmutable(),
                LowerSwitchSection(syntax, section, sectionLabels),
                section.GetLocation()));
        }
        return new CudaSwitchStatementIr(
            LowerCondition(syntax, syntax.Expression),
            sections.ToImmutable(),
            syntax.GetLocation());
    }

    // GetOperation of the expression alone leaves out a user conversion applied to its value.
    private CudaExpressionIr LowerCondition(StatementSyntax statement, ExpressionSyntax expression)
    {
        var condition = semanticModel.GetOperation(statement) switch
        {
            IConditionalOperation conditional => conditional.Condition,
            IWhileLoopOperation loop => loop.Condition,
            IForLoopOperation loop => loop.Condition,
            ISwitchOperation selection => selection.Value,
            _ => null
        };
        return condition is IConversionOperation { OperatorMethod: not null }
                ? LowerOperation(condition)
                : LowerExpression(expression);
    }

    private CudaExpressionIr LowerExpression(ExpressionSyntax syntax)
    {
        if (syntax is ParenthesizedExpressionSyntax parenthesized)
            return LowerExpression(parenthesized.Expression);

        // unchecked(x) has no operation of its own; its conversions and operators carry the context.
        if (syntax is CheckedExpressionSyntax { RawKind: (int)SyntaxKind.UncheckedExpression } unchecking)
            return LowerExpression(unchecking.Expression);

        if (syntax is StackAllocArrayCreationExpressionSyntax)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }

        if (syntax is PrefixUnaryExpressionSyntax)
        {
            var constant = semanticModel.GetConstantValue(syntax);
            if (constant.HasValue)
            {
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, semanticModel.GetTypeInfo(syntax).Type),
                    semanticModel.GetTypeInfo(syntax).Type,
                    CudaEffectIr.None,
                    true,
                    syntax.GetLocation()));
            }
        }

        var operation = semanticModel.GetOperation(syntax);
        if (operation is null)
        {
            var constant = semanticModel.GetConstantValue(syntax);
            if (constant.HasValue)
            {
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, semanticModel.GetTypeInfo(syntax).Type),
                    semanticModel.GetTypeInfo(syntax).Type,
                    CudaEffectIr.None,
                    true,
                    syntax.GetLocation()));
            }
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }
        return LowerOperation(operation);
    }

    private CudaExpressionIr LowerReferenceExpression(ExpressionSyntax syntax)
    {
        while (syntax is RefExpressionSyntax or ParenthesizedExpressionSyntax)
        {
            syntax = syntax is RefExpressionSyntax reference
                ? reference.Expression
                : ((ParenthesizedExpressionSyntax)syntax).Expression;
        }
        var operation = semanticModel.GetOperation(syntax);
        if (operation is null)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }
        return LowerReferenceOperation(operation);
    }

    private CudaExpressionIr LowerReferenceOperation(IOperation operation)
    {
        if (operation is IInvocationOperation invocation &&
            (invocation.TargetMethod.ReturnsByRef ||
             invocation.TargetMethod.ReturnsByRefReadonly))
        {
            return LowerInvocation(invocation, preserveReference: true);
        }
        if (!IsVariable(operation))
            return UnsupportedExpression(operation);
        var place = LowerPlace(operation);
        var pointerType = semanticModel.Compilation.CreatePointerTypeSymbol(place.Type);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                EscapingAddress(place),
                pointerType,
                place.Effects,
                false,
                operation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerOperation(IOperation operation)
    {
        if (TryLowerUtf8StringLiteral(operation, out var utf8Literal))
            return utf8Literal;
        if (IsPointerIndirection(operation))
            return LowerIndirection(operation);
        if (IsPointerElement(operation))
            return LowerPointerElement(operation);
        return operation switch
        {
            IParenthesizedOperation parenthesized => LowerOperation(parenthesized.Operand),
            ILiteralOperation literal => ValueExpression(new CudaValueIr(
                FormatConstant(literal.ConstantValue.HasValue ? literal.ConstantValue.Value : null, literal.Type),
                literal.Type,
                CudaEffectIr.None,
                true,
                literal.Syntax.GetLocation())),
            IDefaultValueOperation value => LowerDefaultValue(value),
            ILocalReferenceOperation local => LowerLocalReference(local),
            IParameterReferenceOperation parameter => LowerParameterReference(parameter),
            IFieldReferenceOperation field => LowerField(field),
            IPropertyReferenceOperation property => LowerProperty(property),
            IArrayElementReferenceOperation element => LowerElement(element),
            IImplicitIndexerReferenceOperation indexer => LowerImplicitIndexer(indexer),
            IInlineArrayAccessOperation inlineArray => LowerInlineArrayAccess(inlineArray),
            IAddressOfOperation address => LowerAddress(address),
            IInvocationOperation invocation => LowerInvocation(invocation),
            IArrayCreationOperation array => ManagedAllocationExpression(array),
            IObjectCreationOperation creation => LowerObjectCreation(creation),
            IWithOperation with => LowerWith(with),
            IAnonymousObjectCreationOperation anonymous => ManagedAllocationExpression(anonymous),
            IDelegateCreationOperation creation => ManagedAllocationExpression(creation),
            ITupleOperation tuple => LowerTuple(tuple),
            ITupleBinaryOperation tuple => LowerTupleBinary(tuple),
            IConversionOperation conversion => LowerConversion(conversion),
            IBinaryOperation binary => LowerBinary(binary),
            IUnaryOperation unary => LowerUnary(unary),
            ISimpleAssignmentOperation assignment => LowerSimpleAssignment(assignment),
            IDeconstructionAssignmentOperation assignment => LowerDeconstruction(assignment),
            ICompoundAssignmentOperation assignment => LowerCompoundAssignment(assignment),
            IIncrementOrDecrementOperation increment => LowerIncrement(increment),
            IConditionalOperation conditional => LowerConditional(conditional),
            IIsPatternOperation pattern => LowerIsPattern(pattern),
            ISwitchExpressionOperation selection => LowerSwitchExpression(selection),
            IArgumentOperation argument => LowerOperation(argument.Value),
            IInstanceReferenceOperation instance => LowerInstance(instance),
            ISizeOfOperation sizeOf => ValueExpression(new CudaValueIr(
                $"((int)sizeof({FormatType(ResolveType(sizeOf.TypeOperand)!, false, sizeOf.Syntax.GetLocation())}))",
                sizeOf.Type,
                CudaEffectIr.None,
                true,
                sizeOf.Syntax.GetLocation())),
            _ when operation.Kind == OperationKind.None => LowerNoneOperation(operation),
            _ => UnsupportedExpression(operation)
        };
    }

    private CudaExpressionIr LowerDefaultValue(IDefaultValueOperation value)
    {
        if (value.Type is null)
            return UnsupportedExpression(value);
        if (value.Type is IArrayTypeSymbol { Rank: 1 } array)
        {
            plan.RequireArrayViews();
            var element = FormatType(array.ElementType, false, value.Syntax.GetLocation());
            return ValueExpression(new CudaValueIr(
                $"csharp2cuda_array_view<{element}>(nullptr, 0, true)",
                value.Type,
                CudaEffectIr.None,
                false,
                value.Syntax.GetLocation())
            {
                ViewMutability = CudaViewMutability.Writable
            });
        }
        if (value.Type is INamedTypeSymbol view && plan.IsSpanType(view, out var readOnly))
        {
            var element = FormatType(view.TypeArguments[0], false, value.Syntax.GetLocation());
            var viewName = readOnly
                ? "csharp2cuda_readonly_array_view"
                : "csharp2cuda_array_view";
            return ValueExpression(new CudaValueIr(
                $"{viewName}<{element}>(nullptr, 0, false)",
                value.Type,
                CudaEffectIr.None,
                false,
                value.Syntax.GetLocation())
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
            _ => $"{FormatType(value.Type, false, value.Syntax.GetLocation())}{{}}"
        };
        return ValueExpression(new CudaValueIr(
            code,
            value.Type,
            CudaEffectIr.None,
            true,
            value.Syntax.GetLocation()));
    }

    private string FormatFunctionsEnumDefault(INamedTypeSymbol enumeration, string enumCudaName)
    {
        plan.RecordFunctionsTypeHeaders(enumeration);
        return $"{enumCudaName}{{}}";
    }

    private CudaExpressionIr LowerNoneOperation(IOperation operation)
    {
        // A stackalloc that declares a local is planned as that local's array and never gets here. Anywhere else its only
        // child is the element count, which must not stand for the memory.
        if (operation.Syntax is StackAllocArrayCreationExpressionSyntax or ImplicitStackAllocArrayCreationExpressionSyntax)
        {
            ReportUnsupported(operation.Syntax);
            return InvalidExpression(operation.Syntax.GetLocation());
        }

        if (operation.ChildOperations.Count == 1)
            return LowerOperation(operation.ChildOperations.First());

        if (operation.Syntax is ParenthesizedExpressionSyntax parenthesized)
            return LowerExpression(parenthesized.Expression);

        if (operation.Syntax is PrefixUnaryExpressionSyntax unary)
        {
            var constant = semanticModel.GetConstantValue(unary);
            if (constant.HasValue)
            {
                return ValueExpression(new CudaValueIr(
                    FormatConstant(constant.Value, semanticModel.GetTypeInfo(unary).Type),
                    semanticModel.GetTypeInfo(unary).Type,
                    CudaEffectIr.None,
                    true,
                    unary.GetLocation()));
            }
        }

        if (operation.Syntax is IdentifierNameSyntax identifier)
        {
            var symbol = semanticModel.GetSymbolInfo(identifier).Symbol;
            return symbol switch
            {
                ILocalSymbol local => ReferenceExpression(
                    plan.GetIdentifier(local),
                    local.Type,
                    identifier.GetLocation()),
                IParameterSymbol parameter => ReferenceExpression(
                    plan.GetIdentifier(parameter),
                    parameter.Type,
                    identifier.GetLocation()),
                IFieldSymbol field when plan.TryGetIdentifier(field, out var name) => ReferenceExpression(
                    name,
                    field.Type,
                    identifier.GetLocation()),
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
            plan.RecordFunctionsTypeHeaders(fieldType);
            constantCode = $"(({enumCudaType})({constantCode}))";
        }
        return ValueExpression(new CudaValueIr(
            constantCode,
            field.Field.Type,
            CudaEffectIr.None,
            true,
            field.Syntax.GetLocation()));
    }

    private static CudaExpressionIr LowerParameterField(IFieldReferenceOperation field, CudaParameterPlan parameter)
    {
        if (parameter.IsArray)
        {
            return ReferenceExpression(
                parameter.CudaName,
                field.Field.Type,
                field.Syntax.GetLocation(),
                CudaViewMutability.ReadOnly);
        }
        return parameter.BakedLiteral is not null
            ? ValueExpression(new CudaValueIr(
                parameter.BakedLiteral,
                field.Field.Type,
                CudaEffectIr.None,
                true,
                field.Syntax.GetLocation()))
            : ReferenceExpression(
                parameter.CudaName,
                field.Field.Type,
                field.Syntax.GetLocation());
    }

    private CudaExpressionIr LowerField(IFieldReferenceOperation field)
    {
        if (plan.TryGetParameter(field.Field, out var parameter))
            return LowerParameterField(field, parameter);
        if (field.Field.IsStatic && plan.TryGetDeviceVariable(field.Field, out var deviceVariable))
            return ReferenceExpression(deviceVariable.EmittedName, field.Type, field.Syntax.GetLocation());
        if (field.Field.HasConstantValue)
        {
            if (CudaFunctionsMetadata.TryGetConstFieldCudaName(field.Field, out var constFieldName))
            {
                plan.RecordFunctionsTypeHeaders(ResolveType(field.Field.Type));
                return ReferenceExpression(
                    constFieldName,
                    field.Field.Type,
                    field.Syntax.GetLocation());
            }
            if (field.Field.Type.TypeKind != TypeKind.Enum &&
                !field.Field.Locations.Any(static location => location.IsInSource) &&
                !plan.TryGetRuntimeField(field.Field, out _))
            {
                ReportUnsupported(field.Syntax);
                return InvalidExpression(field.Syntax.GetLocation());
            }
            return FormatConstantFieldValue(field);
        }
        if (CudaStorageAnalysis.IsNeverSet(field.Field))
        {
            return ValueExpression(new CudaValueIr(
                FormatType(field.Field.Type, false, field.Syntax.GetLocation()) + "{}",
                field.Field.Type,
                CudaEffectIr.None,
                true,
                field.Syntax.GetLocation()));
        }
        if (plan.TryGetRuntimeField(field.Field, out var runtimeFieldCode) &&
            runtimeFieldCode is not null)
        {
            return ReferenceExpression(
                runtimeFieldCode,
                field.Field.Type,
                field.Syntax.GetLocation());
        }
        if (plan.TryGetConstantArray(field.Field, out var constant))
        {
            // As a value the table is a read-only array with its length; element access indexes the table itself.
            plan.RequireArrayViews();
            return ValueExpression(new CudaValueIr(
                $"csharp2cuda_readonly_array_view<int>({constant.EmittedName}, {constant.Values.Length.ToString(CultureInfo.InvariantCulture)})",
                field.Field.Type,
                CudaEffectIr.None,
                false,
                field.Syntax.GetLocation())
            {
                ViewMutability = CudaViewMutability.ReadOnly
            });
        }
        if (TryGetTupleFieldName(field.Field, out var tupleFieldName))
        {
            if (field.Instance is null)
                return UnsupportedExpression(field);
            var tuplePrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var instance = Materialize(LowerOperation(field.Instance), tuplePrefix);
            return new CudaExpressionIr(
                tuplePrefix.ToImmutable(),
                new CudaValueIr(
                    $"({instance.Code}).{tupleFieldName}",
                    field.Type,
                    CudaEffectIr.Read,
                    false,
                    field.Syntax.GetLocation()));
        }
        if ((!plan.TryGetIdentifier(field.Field, out var name) &&
                !CudaFunctionsMetadata.TryGetVectorFieldName(field.Field, out name)) ||
            IsInlineArrayElementField(field.Field))
        {
            ReportUnsupported(field.Syntax);
            return InvalidExpression(field.Syntax.GetLocation());
        }
        if (plan.TryGetExplicitFieldLayout(field.Field, out _, out _))
        {
            var place = LowerExplicitFieldPlace(field);
            return new CudaExpressionIr(
                place.Prefix,
                new CudaValueIr(
                    place.AccessCode,
                    field.Type,
                    CudaEffectIr.Read,
                    false,
                    field.Syntax.GetLocation()));
        }
        var fieldInstance = field.Instance;
        if (fieldInstance is null)
            return ReferenceExpression(name, field.Type, field.Syntax.GetLocation());

        // The value of an inline array is its address. Only an element access keeps it inside the expression.
        if (IsInlineArrayMember(field) && IsMisaligned(field) &&
            !(field.Parent is { } parent && IsPointerElement(parent)))
        {
            ReportUnsupported(field.Syntax);
        }

        return LowerInstanceField(field, fieldInstance, name);
    }

    private CudaExpressionIr LowerInstanceField(
        IFieldReferenceOperation field,
        IOperation fieldInstance,
        string name)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        string code;
        if (IsPointerMemberAccess(field))
        {
            var instance = Materialize(LowerOperation(fieldInstance), prefix);
            code = $"({instance.Code})->{name}";
        }
        else if (IsPointerIndirection(fieldInstance))
        {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
            var instance = LowerOperation(fieldInstance.ChildOperations.Single());
#pragma warning restore HLQ005
            var saved = Materialize(instance, prefix);
            code = $"({saved.Code})->{name}";
        }
        else if (IsVariable(fieldInstance) || IsFieldOfFreshValue(fieldInstance))
        {
            // The field is read from the original: a copy of the struct would miss what is written before the read.
            var instance = LowerPlace(fieldInstance);
            prefix.AddRange(instance.Prefix);
            code = $"({instance.AccessCode}).{name}";
        }
        else
        {
            var instance = LowerOperation(fieldInstance);
            var saved = Materialize(instance, prefix);
            code = $"({saved.Code}).{name}";
        }
        // C# gives the pointer that is stored; an array of a const struct gives a pointer to const in C++.
        var castToMutable = IsCastToMutableInlineArray(field, fieldInstance);
        if (castToMutable)
        {
            code = $"const_cast<{FormatType(field.Type!, false, field.Syntax.GetLocation())}>({code})";
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                field.Type,
                CudaEffectIr.Read,
                false,
                field.Syntax.GetLocation())
            {
                PointsToReadOnly = IsInlineArrayBufferField(field.Field) &&
                    !castToMutable &&
                    (IsReadOnlyPlace(field) || CudaStorageAnalysis.IsConstInCuda(field, function))
            });
    }

    private CudaExpressionIr LowerParameterReference(IParameterReferenceOperation parameter)
    {
        var captured = function.TryGetCapture(parameter.Parameter, out var capture);
        var name = captured ? capture.EmittedName : plan.GetIdentifier(parameter.Parameter);
        var code = captured
            ? capture.ByReference ? $"*({name})" : name
            : parameter.Parameter.RefKind == RefKind.None || IsGridConstantParameter(function, parameter.Parameter)
                ? name
                : $"*({name})";
        return ReferenceExpression(
            code,
            parameter.Type,
            parameter.Syntax.GetLocation(),
            GetViewMutability(parameter.Parameter, parameter.Type),
            plan.HasAttribute(parameter.Parameter, CudaEmissionPlan.ReadOnlyAttributeName));
    }

    private CudaExpressionIr LowerLocalReference(ILocalReferenceOperation local)
    {
        var captured = function.TryGetCapture(local.Local, out var capture);
        var name = captured ? capture.EmittedName : plan.GetIdentifier(local.Local);
        var indirect = captured
            ? capture.ByReference
            : local.Local.RefKind != RefKind.None;
        return ReferenceExpression(
            indirect ? $"*({name})" : name,
            local.Type,
            local.Syntax.GetLocation(),
            GetViewMutability(local.Local, local.Type),
            readOnlyPointerLocals.Contains(local.Local));
    }

    private CudaExpressionIr LowerProperty(IPropertyReferenceOperation property)
    {
        if (CudaFunctionsMetadata.TryGetBuiltInPropertyName(property.Property, out var builtInProperty))
        {
            plan.RecordFunctionsTypeHeaders(ResolveType(property.Type));
            if (property.Instance is null)
                return ReferenceExpression(builtInProperty, property.Type, property.Syntax.GetLocation());
            var builtInPlace = LowerBuiltInPropertyPlace(property, property.Instance, builtInProperty);
            return new CudaExpressionIr(
                builtInPlace.Prefix,
                new CudaValueIr(
                    builtInPlace.AccessCode,
                    property.Type,
                    builtInPlace.Effects,
                    false,
                    builtInPlace.Location));
        }
        if (property.Instance is not null && CudaFunctionsMetadata.IsCLongValueProperty(property.Property))
        {
            var valuePrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var instance = Materialize(LowerOperation(property.Instance), valuePrefix).Code;
            var castType = FormatType(property.Type!, false, property.Syntax.GetLocation());
            return new CudaExpressionIr(
                valuePrefix.ToImmutable(),
                new CudaValueIr(
                    $"(({castType})({instance}))",
                    property.Type,
                    CudaEffectIr.None,
                    false,
                    property.Syntax.GetLocation()));
        }
        if (property.Syntax is MemberAccessExpressionSyntax member &&
            plan.TryGetDimensionReplacement(member, out var replacement))
        {
            return ReferenceExpression(replacement, property.Type, property.Syntax.GetLocation());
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
                property.Syntax.GetLocation()));
        }
        if (plan.TryGetProperty(property.Property, out var propertyPlan))
        {
            if (property.Instance is null)
                return UnsupportedExpression(property);
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var instance = Materialize(LowerOperation(property.Instance), prefix);
            var name = plan.GetIdentifier(propertyPlan.Symbol);
            var access = property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression) ? "->" : ".";
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    $"({instance.Code}){access}{name}",
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                property.Syntax.GetLocation()));
        }
        if (property.Property.GetMethod is { } getter &&
            plan.InvokedAccessor(property, getter, function) is { } resolvedGetter &&
            plan.GetCallPlan(plan.ResolveMethod(resolvedGetter, function)) is
            { Kind: CudaCallKind.PlannedFunction } getterCall)
        {
            return LowerPropertyGetter(property, resolvedGetter, getterCall);
        }
        if (property.Property.IsIndexer &&
            property.Instance is not null &&
            property.Arguments.Length == 1)
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var target = Materialize(LowerOperation(property.Instance), prefix);
            var index = Materialize(LowerOperation(property.Arguments[0].Value), prefix);
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    $"({target.Code})[{index.Code}]",
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                    property.Syntax.GetLocation()));
        }
        if (property.Instance is not null &&
            (property.Property.Name is "Length" or "IsEmpty") &&
            plan.IsArrayViewType(property.Instance.Type))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var instance = Materialize(LowerOperation(property.Instance), prefix);
            var code = string.Equals(property.Property.Name, "Length"
, StringComparison.Ordinal) ? $"({instance.Code}).get_length()"
                : $"({instance.Code}).is_empty()";
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    code,
                    property.Type,
                    CudaEffectIr.Read,
                    false,
                    property.Syntax.GetLocation()));
        }
        ReportUnsupported(property.Syntax);
        return InvalidExpression(property.Syntax.GetLocation());
    }

    private CudaExpressionIr LowerElement(IArrayElementReferenceOperation element)
    {
        if (element.Indices.Length != 1)
        {
            ReportUnsupported(element.Syntax);
            return InvalidExpression(element.Syntax.GetLocation());
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var targetExpression = element.Indices[0] is not IRangeOperation &&
            TryGetConstantTable(element.ArrayReference, out var table)
                ? table
                : LowerOperation(element.ArrayReference);
        prefix.AddRange(targetExpression.Prefix);
        var target = targetExpression.Value;
        if (target.Type is IPointerTypeSymbol)
            target = MaterializeValue(target, prefix);
        var targetSlot = new OperandSlot(element.ArrayReference, target);
        PinEarlierOperands([targetSlot], element.Indices[0], prefix, directOnly: true);
        target = targetSlot.Value;
        if (element.Indices[0] is IRangeOperation range)
            return LowerRangeAccess(target, range, element.Type!, prefix, element.Syntax.GetLocation());
        var index = element.ArrayReference is IFieldReferenceOperation { Field: var constantField } &&
            plan.TryGetConstantArray(constantField, out var constant)
            ? LowerConstantArrayIndex(element.Indices[0], constant, target, prefix)
            : LowerIndexArgument(element.Indices[0], target, prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                element.Type,
                CudaEffectIr.Read,
                false,
                element.Syntax.GetLocation()));
    }

    private CudaValueIr LowerConstantArrayIndex(
        IOperation argument,
        CudaConstantArrayPlan constant,
        CudaValueIr target,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var length = constant.Values.Length;
        var location = argument.Syntax.GetLocation();
        CudaValueIr index;
        if (argument is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEnd)
        {
            var value = Materialize(LowerOperation(fromEnd.Operand), prefix);
            index = MaterializeValue(
                new CudaValueIr(
                    $"csharp2cuda_index_from_end({length.ToString(CultureInfo.InvariantCulture)}, {value.Code})",
                    semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
                    CudaEffectIr.Trap,
                    false,
                    location),
                prefix);
        }
        else
        {
            index = LowerIndexArgument(argument, target, prefix);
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
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean),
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(LowerOperation(indexer.Instance), prefix);
        // Only an array or a span has a form for ^ and ranges; on another type they call its Length and indexer.
        if (!plan.IsArrayViewType(indexer.Instance.Type))
            ReportUnsupported(indexer.Syntax);
        if (indexer.Argument is IRangeOperation range)
            return LowerRangeAccess(target, range, indexer.Type!, prefix, indexer.Syntax.GetLocation());
        var argument = LowerIndexArgument(indexer.Argument, target, prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{argument.Code}]",
                indexer.Type,
                CudaEffectIr.Read,
                false,
                indexer.Syntax.GetLocation())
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
                access.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerRangeAccess(
        CudaValueIr target,
        IRangeOperation range,
        ITypeSymbol resultType,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        Location location)
    {
        target = MaterializeForReuse(target, prefix);
        CudaValueIr? startOperand = null;
        var startFromEnd = false;
        if (range.LeftOperand is not null)
        {
            startOperand = LowerRangeEndpointOperand(
                range.LeftOperand,
                prefix,
                out startFromEnd);
        }
        CudaValueIr? endOperand = null;
        var endFromEnd = false;
        if (range.RightOperand is not null)
        {
            if (startOperand is not null && range.LeftOperand is not null)
            {
                var startSlot = new OperandSlot(range.LeftOperand, startOperand);
                PinEarlierOperands([startSlot], range.RightOperand, prefix);
                startOperand = startSlot.Value;
            }
            endOperand = LowerRangeEndpointOperand(
                range.RightOperand,
                prefix,
                out endFromEnd);
        }
        var length = MaterializeValue(new CudaValueIr(
            $"({target.Code}).get_length()",
            semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
            CudaEffectIr.Read,
            false,
            range.Syntax.GetLocation()), prefix);
        var start = startOperand is null
            ? new CudaValueIr(
                "0",
                length.Type,
                CudaEffectIr.None,
                true,
                range.Syntax.GetLocation())
            : ResolveRangeEndpoint(startOperand, startFromEnd, length);
        var end = endOperand is null
            ? length
            : ResolveRangeEndpoint(endOperand, endFromEnd, length);
        start = MaterializeForReuse(start, prefix);
        end = MaterializeValue(end, prefix);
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
        ImmutableArray<CudaStatementIr>.Builder prefix,
        out bool fromEnd)
    {
        fromEnd = false;
        if (endpoint is IConversionOperation conversion &&
string.Equals(conversion.Type?.Name, nameof(Index), StringComparison.Ordinal) &&
string.Equals(conversion.Type?.ContainingNamespace?.ToDisplayString(), "System", StringComparison.Ordinal))
        {
            return Materialize(LowerOperation(conversion.Operand), prefix);
        }
        if (endpoint is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEndOperation)
        {
            fromEnd = true;
            return Materialize(LowerOperation(fromEndOperation.Operand), prefix);
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedRangeOperation,
            endpoint.Syntax.GetLocation(),
            endpoint.Syntax.ToString()));
        return new CudaValueIr(
            "csharp2cuda_invalid",
            semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
            CudaEffectIr.None,
            true,
            endpoint.Syntax.GetLocation());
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (argument is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEnd)
        {
            var value = Materialize(LowerOperation(fromEnd.Operand), prefix);
            var length = MaterializeValue(new CudaValueIr(
                $"({target.Code}).get_length()",
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
                CudaEffectIr.Read,
                false,
                argument.Syntax.GetLocation()), prefix);
            return new CudaValueIr(
                $"csharp2cuda_index_from_end({length.Code}, {value.Code})",
                length.Type,
                CudaEffectIr.Trap,
                false,
                argument.Syntax.GetLocation());
        }
        if (argument is IConversionOperation conversion &&
string.Equals(conversion.Type?.Name, nameof(Index), StringComparison.Ordinal) &&
string.Equals(conversion.Type?.ContainingNamespace?.ToDisplayString(), "System", StringComparison.Ordinal))
        {
            return Materialize(LowerOperation(conversion.Operand), prefix);
        }
        return Materialize(LowerOperation(argument), prefix);
    }

    private CudaExpressionIr LowerPointerElement(IOperation element)
    {
        if (TryGetInlineArray(element, out var array) && IsMisaligned(array))
        {
            var place = LowerPlace(element);
            return new CudaExpressionIr(
                place.Prefix,
                new CudaValueIr(
                    place.AccessCode,
                    place.Type,
                    CudaEffectIr.Read,
                    false,
                    element.Syntax.GetLocation())
                {
                    PointsToReadOnly = place.HoldsReadOnlyPointer
                });
        }

        CudaExpressionIr targetExpression;
        CudaExpressionIr indexExpression;
        if (element.ChildOperations.Count == 2)
        {
            targetExpression = LowerOperation(element.ChildOperations.First());
            indexExpression = LowerOperation(element.ChildOperations.Last());
        }
        else if (element.Syntax is ElementAccessExpressionSyntax syntax &&
            syntax.ArgumentList.Arguments.Count == 1)
        {
            return LowerPointerElement(syntax);
        }
        else
        {
            ReportUnsupported(element.Syntax);
            return InvalidExpression(element.Syntax.GetLocation());
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(targetExpression, prefix);
        var index = Materialize(indexExpression, prefix);
        var elementType = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                elementType,
                CudaEffectIr.Read,
                false,
                element.Syntax.GetLocation())
            {
                PointsToReadOnly = IsReadOnlyPointerExpression(element)
            });
    }

    private CudaExpressionIr LowerPointerElement(ElementAccessExpressionSyntax syntax)
    {
        if (syntax.ArgumentList.Arguments.Count != 1)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(LowerExpression(syntax.Expression), prefix);
        var index = Materialize(
            LowerExpression(syntax.ArgumentList.Arguments[0].Expression),
            prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target.Code})[{index.Code}]",
                semanticModel.GetTypeInfo(syntax).Type,
                CudaEffectIr.Read,
                false,
                syntax.GetLocation()));
    }

    private CudaExpressionIr LowerIndirection(IOperation indirection)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        var pointer = Materialize(
            LowerOperation(indirection.ChildOperations.Single()),
            prefix);
#pragma warning restore HLQ005
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"*({pointer.Code})",
                indirection.Type,
                CudaEffectIr.Read,
                false,
                indirection.Syntax.GetLocation())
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
            return InvalidExpression(address.Syntax.GetLocation());
        }
        var place = LowerPlace(address.Reference);
        return new CudaExpressionIr(
            place.Prefix,
            new CudaValueIr(
                EscapingAddress(place),
                address.Type,
                place.Effects,
                false,
                address.Syntax.GetLocation())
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

    private CudaExpressionIr LowerInvocation(
        IInvocationOperation invocation,
        bool preserveReference = false)
    {
        var reducedFrom = invocation.TargetMethod.ReducedFrom;
        var sourceTarget = TryGetDirectAnonymousFunction(invocation.Instance, out var anonymous)
            ? anonymous.Symbol
            : plan.InvokedMethod(invocation, function);
        var targetMethod = plan.ResolveMethod(sourceTarget, function);
        if (IsCudaAnyOrderMethod(targetMethod))
        {
            ReportInvalidUnroll(invocation.Syntax.GetLocation(), InvalidAnyOrderMessage);
            return InvalidExpression(invocation.Syntax.GetLocation());
        }
        if (TryLowerConstevalInvocation(invocation, targetMethod, out var constevalInvocation))
            return constevalInvocation;
        if (TryLowerRecordMemberInvocation(invocation, targetMethod, out var recordInvocation))
            return recordInvocation;
        var call = plan.GetCallPlan(targetMethod);
        if (call is null)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.UnsupportedCall,
                invocation.Syntax.GetLocation(),
                invocation.TargetMethod.ToDisplayString(
                    SymbolDisplayFormat.CSharpErrorMessageFormat)));
            return InvalidExpression(invocation.Syntax.GetLocation());
        }

        ValidateIntrinsicInvocation(invocation, targetMethod, call);

        if (call.Kind is CudaCallKind.Atomic or CudaCallKind.SignedInt64Atomic)
            return LowerAtomic(invocation, call);
        if (CudaFunctionsMetadata.IsFunctionsCallKind(call.Kind))
        {
            if (TryLowerFunctionsLayoutInvocation(invocation, targetMethod, call, out var layoutResult))
                return layoutResult;
            return LowerFunctionsInvocation(invocation, targetMethod, call, preserveReference);
        }
        if (call.Kind == CudaCallKind.DynamicSharedView)
            return LowerDynamicSharedView(invocation);
        if (call.Kind is CudaCallKind.ArrayView or CudaCallKind.ReadOnlyArrayView)
            return LowerArrayView(invocation, call.Kind == CudaCallKind.ReadOnlyArrayView);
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
        if (call.Kind == CudaCallKind.NaN)
        {
            result = ValueExpression(new CudaValueIr(
                "nan(\"\")",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax.GetLocation()));
            return true;
        }
        if (call.Kind is CudaCallKind.BooleanToInteger or
            CudaCallKind.IntegerToBoolean or
            CudaCallKind.SignedToUnsigned or
            CudaCallKind.Unwrap)
        {
            result = LowerConversionIntrinsic(invocation, call.Kind);
            return true;
        }
        if (call.Kind == CudaCallKind.InvalidAtomic)
        {
            var type = invocation.Arguments.FirstOrDefault()?.Value.Type?.ToDisplayString() ??
                targetMethod.TypeArguments.FirstOrDefault()?.ToDisplayString() ?? "unknown";
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidAtomicType,
                invocation.Syntax.GetLocation(),
                type,
                targetMethod.Name));
            result = InvalidExpression(invocation.Syntax.GetLocation());
            return true;
        }
        if (call.Kind is CudaCallKind.Unroll or CudaCallKind.Storage)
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
        bool isReducedExtension,
        bool preserveReference)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var hasTargetFunction = plan.TryGetFunction(targetMethod, out var targetFunction);
        ImmutableArray<int> templateOrdinals = hasTargetFunction
            ? plan.GetTemplateParameterOrdinals(targetFunction)
            : [];
        var templateSuffix = !templateOrdinals.IsEmpty
            ? BuildUserTemplateCallSuffix(invocation, targetMethod, isReducedExtension, templateOrdinals)
            : string.Empty;
        var hasInstance = hasTargetFunction
            ? targetFunction.HasInstance
            : !targetMethod.IsStatic;
        var captureCount = hasTargetFunction ? targetFunction.Captures.Length : 0;
        var arguments = new string?[
            targetMethod.Parameters.Length + (hasInstance ? 1 : 0) + captureCount];
        var argumentOffset = hasInstance ? 1 : 0;
        if (hasInstance)
        {
            if (invocation.Instance is null || IsPointerMethodAccess(invocation))
                return UnsupportedExpression(invocation);
            arguments[0] = LowerInstanceAddress(invocation.Instance, prefix, targetMethod);
        }
        else if (isReducedExtension)
        {
            if (invocation.Instance is null)
                return UnsupportedExpression(invocation);
            arguments[0] = LowerCallArgument(
                invocation.Instance,
                targetMethod.Parameters[0],
                prefix);
        }
        var explicitArguments = OrderArgumentsBySource(invocation.Arguments, skipDefaultArguments: true);
        PopulateInvocationArguments(
            invocation,
            targetMethod,
            isReducedExtension,
            argumentOffset,
            arguments,
            prefix,
            explicitArguments,
            templateOrdinals);
        if (hasTargetFunction)
        {
            for (var index = 0; index < targetFunction.Captures.Length; index++)
            {
                arguments[argumentOffset + targetMethod.Parameters.Length + index] =
                    LowerCaptureArgument(targetFunction.Captures[index], prefix);
            }
        }
        var finalArguments = templateOrdinals.IsEmpty
            ? arguments
            : FilterTemplateArguments(arguments, argumentOffset, templateOrdinals);
        foreach (ref var argument in finalArguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        var effects = plan.IsPureCall(targetMethod)
            ? CudaEffectIr.None
            : CudaEffectIr.Call;
        var callCode = templateSuffix.Length > 0
            ? $"{call.Name}{templateSuffix}({string.Join(", ", finalArguments)})"
            : call.Format(finalArguments);
        var resultType = ResolveType(invocation.Type);
        if (targetMethod.ReturnsByRef || targetMethod.ReturnsByRefReadonly)
        {
            if (preserveReference)
            {
                resultType = semanticModel.Compilation.CreatePointerTypeSymbol(
                    targetMethod.ReturnType);
            }
            else
            {
                callCode = $"*({callCode})";
            }
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                callCode,
                resultType,
                effects,
                false,
                invocation.Syntax.GetLocation())
            {
                PointsToReadOnly = preserveReference && targetMethod.ReturnsByRefReadonly
            });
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        PinEarlierOperands(slotOperands, argument.Value, prefix);
        RejectReadOnlyArgument(argument.Value, targetParameter);
        RejectScopedAtomicRefArgument(argument.Value, targetParameter);
        var lowered = LowerOperation(argument.Value);
        if (plan.IsViewParameterWritable(targetParameter) &&
            lowered.Value.ViewMutability == CudaViewMutability.ReadOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                argument.Syntax.GetLocation(),
                targetParameter.Name));
        }
        var valueSlot = new OperandSlot(argument.Value, Materialize(lowered, prefix));
        slotOperands.Add(valueSlot);
        return valueSlot;
    }

    private void PopulateInvocationArguments(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        bool isReducedExtension,
        int argumentOffset,
        string?[] arguments,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        IArgumentOperation[] explicitArguments,
        ImmutableArray<int> templateOrdinals = default)
    {
        var slots = new List<(OperandSlot Slot, int Index)>();
        var slotOperands = new List<OperandSlot>();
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
                PinEarlierOperands(slotOperands, argument.Value, prefix);
                var paramsSlot = new OperandSlot(
                    argument.Value,
                    LowerExpandedParamsArgument(argument, targetParameter, prefix));
                slotOperands.Add(paramsSlot);
                slots.Add((paramsSlot, argumentOffset + ordinal));
                continue;
            }
            if (targetParameter.RefKind == RefKind.None)
            {
                if (plan.IsArrayViewType(targetParameter.Type) && IsNullConstant(argument.Value))
                {
                    arguments[argumentOffset + ordinal] = CreateNullView(
                        targetParameter,
                        argument.Syntax.GetLocation());
                    continue;
                }
                slots.Add((
                    LowerValueInvocationArgument(argument, targetParameter, slotOperands, prefix),
                    argumentOffset + ordinal));
            }
            else
            {
                slots.Add((
                    AddArgumentOperand(slotOperands, argument.Value, targetParameter, prefix),
                    argumentOffset + ordinal));
            }
        }
        foreach (ref readonly var slotEntry in CollectionsMarshal.AsSpan(slots))
        {
            var (slot, slotIndex) = slotEntry;
            arguments[slotIndex] = slot.Code;
        }
        foreach (var argument in invocation.Arguments.Where(
            static item => item.ArgumentKind == ArgumentKind.DefaultValue))
        {
            if (argument.Parameter is null)
                continue;
            var ordinal = argument.Parameter.Ordinal + (isReducedExtension ? 1 : 0);
            if (!templateOrdinals.IsDefaultOrEmpty && templateOrdinals.Contains(ordinal))
                continue;
            var targetParameter = targetMethod.Parameters[ordinal];
            arguments[argumentOffset + ordinal] = targetParameter.RefKind == RefKind.None
                ? Materialize(LowerOperation(argument.Value), prefix).Code
                : LowerCallArgument(argument.Value, targetParameter, prefix);
        }
    }

    private static bool TryGetDirectAnonymousFunction(
        IOperation? operation,
        out IAnonymousFunctionOperation anonymous)
    {
        while (operation is IConversionOperation conversion)
            operation = conversion.Operand;
        if (operation is IDelegateCreationOperation { Target: IAnonymousFunctionOperation value })
        {
            anonymous = value;
            return true;
        }
        anonymous = null!;
        return false;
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

        var name = plan.GetIdentifier(capture.Symbol);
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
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
        var elementName = FormatType(elementType, false, argument.Syntax.GetLocation());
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

        var initializers = ImmutableArray.CreateBuilder<CudaValueIr>();
        var elementSlots = new List<OperandSlot>();
        foreach (var element in elements)
            AddOperand(elementSlots, element, prefix);
        foreach (ref var elementSlot in CollectionsMarshal.AsSpan(elementSlots))
            initializers.Add(elementSlot.Value);
        var storageName = NewTemporaryName() + "_params";
        prefix.Add(new CudaFixedArrayDeclarationStatementIr(
            elementName,
            storageName,
            elements.Length,
            readOnly,
            initializers.ToImmutable(),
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        RejectScopedAtomicRefArgument(operation, parameter);
        if (parameter.RefKind == RefKind.None)
        {
            RejectReadOnlyArgument(operation, parameter);
            return Materialize(LowerOperation(operation), prefix).Code;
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
            return PinAddress(LowerPlace(operation), prefix);

        if (parameter.RefKind != RefKind.In)
        {
            ReportUnsupported(operation.Syntax);
            return "nullptr";
        }

        var value = Materialize(LowerOperation(operation), prefix);
        return AddressOfCopy(value, parameter.Type, prefix, operation.Syntax.GetLocation());
    }

    private CudaExpressionIr LowerAtomic(IInvocationOperation invocation, CudaCallPlan call)
    {
        // Named arguments may be written in another order: they are evaluated as written and passed by parameter.
        var written = OrderArgumentsBySource(invocation.Arguments);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var slots = new List<OperandSlot>();
        var values = new OperandSlot?[written.Length];
        var address = "nullptr";
        for (var index = 0; index < written.Length; index++)
        {
            var argument = written[index];
            var ordinal = argument.Parameter?.Ordinal ?? index;
            if (ordinal != 0)
            {
                values[ordinal] = AddOperand(slots, argument.Value, prefix);
                continue;
            }
            PinEarlierOperands(slots, argument.Value, prefix);
            var location = LowerPlace(argument.Value);
            RejectWrite(location, argument.Value);
            // The address is that of this point, also when a later argument changes what it is computed from.
            if (HasLaterWrite(written, index + 1))
            {
                address = MaterializeAddress(location, prefix).Code;
            }
            else
            {
                prefix.AddRange(location.Prefix);
                address = EscapingAddress(location);
            }
        }
        if (call.Kind == CudaCallKind.SignedInt64Atomic)
            address = $"(unsigned long long*)({address})";
        var arguments = new List<string>(values.Length) { address };
        foreach (ref readonly var value in values.AsSpan(1))
        {
            arguments.Add(call.Kind == CudaCallKind.SignedInt64Atomic
                ? $"(unsigned long long)({value!.Code})"
                : value!.Code);
        }
        var code = call.Format(arguments);
        if (call.Kind == CudaCallKind.SignedInt64Atomic)
            code = $"csharp2cuda_i64_from_bits({code})";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                invocation.Type,
                CudaEffectIr.Atomic | CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                invocation.Syntax.GetLocation()));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var left = Materialize(LowerOperation(invocation.Instance), prefix);
        var right = Materialize(LowerOperation(invocation.Arguments[0].Value), prefix);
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
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerUnsafeSizeOf(IInvocationOperation invocation, IMethodSymbol targetMethod)
    {
        var type = ResolveType(targetMethod.TypeArguments[0]);
        if (type is null || type.IsReferenceType || plan.IsArrayViewType(type) || !type.IsUnmanagedType)
            return UnsupportedExpression(invocation);
        return ValueExpression(new CudaValueIr(
            $"((int)sizeof({FormatType(type, false, invocation.Syntax.GetLocation())}))",
            invocation.Type,
            CudaEffectIr.None,
            true,
            invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerUnsafeAdd(IInvocationOperation invocation, bool preserveReference)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? source = null;
        CudaValueIr? offset = null;
        foreach (var argument in ordered)
        {
            if (argument.Parameter?.Ordinal == 0)
                source = Materialize(LowerReferenceOperation(argument.Value), prefix);
            else if (argument.Parameter?.Ordinal == 1)
                offset = Materialize(LowerOperation(argument.Value), prefix);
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
                    invocation.Syntax.GetLocation())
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
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerUnsafePointerComparison(IInvocationOperation invocation, bool orderedComparison)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? left = null;
        CudaValueIr? right = null;
        foreach (var argument in ordered)
        {
            var lowered = Materialize(LowerReferenceOperation(argument.Value), prefix);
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
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerUnsafeByteOffset(IInvocationOperation invocation)
    {
        if (invocation.Arguments.Length != 2)
            return UnsupportedExpression(invocation);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var ordered = OrderArgumentsBySource(invocation.Arguments);
        CudaValueIr? origin = null;
        CudaValueIr? target = null;
        foreach (var argument in ordered)
        {
            var lowered = Materialize(LowerReferenceOperation(argument.Value), prefix);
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
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerDynamicSharedView(IInvocationOperation invocation)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = AddArgumentsByParameter(invocation.Arguments, prefix);
        var storage = arguments[0].Value;
        var offset = arguments[1].Value;
        var elementType = plan.ResolveMethod(invocation.TargetMethod, function).TypeArguments[0];
        var pointerType = FormatType(elementType, false, invocation.Syntax.GetLocation()) + "*";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"(({pointerType})({storage.Code}) + ({offset.Code}))",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerArrayView(
        IInvocationOperation invocation,
        bool readOnly)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = AddArgumentsByParameter(invocation.Arguments, prefix);
        var address = arguments[0].Value;
        var length = arguments[1].Value;
        var elementType = plan.ResolveMethod(invocation.TargetMethod, function).TypeArguments[0];
        var elementName = FormatType(
            elementType,
            false,
            invocation.Syntax.GetLocation());
        var viewName = readOnly
            ? "csharp2cuda_readonly_array_view"
            : "csharp2cuda_array_view";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{viewName}<{elementName}>({address.Code}, {length.Code}, ({address.Code} == nullptr))",
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax.GetLocation())
            {
                ViewMutability = readOnly
                    ? CudaViewMutability.ReadOnly
                    : CudaViewMutability.Writable
            });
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
            var typeName = FormatType(structure, false, creation.Syntax.GetLocation());
            if (creation.Initializer is { Initializers.IsEmpty: false } initializer)
                return LowerObjectInitializer(structure, typeName, initializer);
            return ValueExpression(new CudaValueIr(
                $"{typeName}{{}}",
                structure,
                CudaEffectIr.None,
                false,
                creation.Syntax.GetLocation()));
        }

        var target = plan.ResolveMethod(constructor, function);
        if (plan.GetCallPlan(target) is not { Kind: CudaCallKind.PlannedFunction } call)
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

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var spanArguments = AddArgumentsByParameter(creation.Arguments, prefix);
        var address = spanArguments[0].Value;
        var length = spanArguments[1].Value;
        var elementName = FormatType(
            named.TypeArguments[0],
            false,
            creation.Syntax.GetLocation());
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
                creation.Syntax.GetLocation())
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            typeName,
            name,
            new CudaValueIr("{}", structure, CudaEffectIr.None, true, location),
            false,
            location));
        return LowerMemberInitializers(structure, name, initializer, prefix);
    }

    // The initializer after a record's constructor call assigns to the constructed value.
    private CudaExpressionIr LowerInitializedCreation(
        IObjectCreationOperation creation,
        INamedTypeSymbol structure,
        CudaExpressionIr constructed)
    {
        if (creation.Initializer is not { Initializers.IsEmpty: false } initializer)
            return constructed;
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        prefix.AddRange(constructed.Prefix);
        var value = constructed.Value;
        var name = value.IsSimple && value.Effects == CudaEffectIr.None
            ? value.Code
            : DeclareTemporary(FormatType(structure, false, value.Location), value, prefix).Code;
        return LowerMemberInitializers(structure, name, initializer, prefix);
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var operand = LowerOperation(with.Operand);
        prefix.AddRange(operand.Prefix);
        var copy = DeclareTemporary(
            FormatType(structure, false, with.Operand.Syntax.GetLocation()),
            operand.Value,
            prefix);
        return LowerMemberInitializers(structure, copy.Code, initializer, prefix);
    }

    private CudaExpressionIr LowerMemberInitializers(
        INamedTypeSymbol structure,
        string name,
        IObjectOrCollectionInitializerOperation initializer,
        ImmutableArray<CudaStatementIr>.Builder prefix)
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
                LowerNestedInitializer(field, nested.Initializer, prefix);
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var place = LowerPlace(field);
        var target = MaterializeTarget(place, prefix);
        LowerMemberInitializers((INamedTypeSymbol)ResolveType(field.Type)!, target, initializer, prefix);
    }

    private string?[] LowerConstructorArguments(
        ImmutableArray<IArgumentOperation> creationArguments,
        IMethodSymbol target,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var arguments = new string?[target.Parameters.Length];
        var slots = new List<OperandSlot>();
        var ordinals = new List<int>();
        foreach (var argument in creationArguments.OrderBy(static item => item.Syntax.SpanStart))
        {
            // Only a value passed through __arglist has no parameter.
            if (argument.Parameter is null)
            {
                ReportArgList(argument.Syntax);
                continue;
            }
            AddArgumentOperand(slots, argument.Value, target.Parameters[argument.Parameter.Ordinal], prefix);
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
        var recordPrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var recordArguments = new CudaValueIr?[constructor.Parameters.Length];
        var recordSlots = new List<OperandSlot>();
        var recordOrdinals = new List<int>();
        foreach (var argument in creationArguments
                     .OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
                continue;
            AddOperand(recordSlots, argument.Value, recordPrefix);
            recordOrdinals.Add(argument.Parameter.Ordinal);
        }
        for (var slotIndex = 0; slotIndex < recordSlots.Count; slotIndex++)
            recordArguments[recordOrdinals[slotIndex]] = recordSlots[slotIndex].Value;
        var recordType = FormatType(
            structure,
            false,
            syntax.GetLocation());
        var recordName = NewTemporaryName();
        recordPrefix.Add(new CudaVariableDeclarationStatementIr(
            recordType,
            recordName,
            new CudaValueIr(
                "{}",
                structure,
                CudaEffectIr.None,
                true,
                syntax.GetLocation()),
            false,
            syntax.GetLocation()));
        var components = CudaEmissionPlan.GetRecordComponents(structure);
        if (components.Length != recordArguments.Length)
        {
            ReportUnsupported(syntax);
            return InvalidExpression(syntax.GetLocation());
        }
        for (var index = 0; index < recordArguments.Length; index++)
        {
            // The record declares this parameter's member, so the value goes nowhere. It is still evaluated.
            if (!IsGeneratedComponent(recordPlan, components[index]))
            {
                if (recordArguments[index] is { IsSimple: false, Type: { } unusedType } unused)
                    DeclareTemporary(TemporaryTypeName(unusedType, unused), unused, recordPrefix);
                continue;
            }
            var argument = recordArguments[index] ?? new CudaValueIr(
                "csharp2cuda_invalid",
                constructor.Parameters[index].Type,
                CudaEffectIr.None,
                true,
                syntax.GetLocation());
            recordPrefix.Add(CreateAssignmentStatement(
                $"({recordName}).{plan.GetIdentifier(components[index])}",
                argument,
                syntax.GetLocation()));
        }
        return new CudaExpressionIr(
            recordPrefix.ToImmutable(),
            new CudaValueIr(
                recordName,
                structure,
                CudaEffectIr.None,
                true,
                syntax.GetLocation()));
    }

    private CudaExpressionIr LowerSliceView(IInvocationOperation invocation)
    {
        if (invocation.Instance is null)
            return UnsupportedExpression(invocation);

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var instance = Materialize(LowerOperation(invocation.Instance), prefix);
        var argumentSlots = AddArgumentsByParameter(invocation.Arguments, prefix);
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
                invocation.Syntax.GetLocation())
            {
                ViewMutability = instance.ViewMutability
            });
    }

    private CudaExpressionIr LowerAsSpanView(IInvocationOperation invocation)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        CudaValueIr? receiver = null;
        if (invocation.TargetMethod.ReducedFrom is not null)
        {
            if (invocation.Instance is null)
                return UnsupportedExpression(invocation);
            receiver = Materialize(LowerOperation(invocation.Instance), prefix);
        }
        var argumentSlots = AddArgumentsByParameter(invocation.Arguments, prefix, skipDefaultArguments: true);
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
                invocation.Syntax.GetLocation())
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var instance = Materialize(LowerOperation(invocation.Instance), prefix);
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
            arguments[index] = Materialize(LowerOperation(ordered[index].Value), prefix).Code;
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
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerConversionIntrinsic(
        IInvocationOperation invocation,
        CudaCallKind kind)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var argument = Materialize(LowerOperation(invocation.Arguments[0].Value), prefix);
        var code = kind switch
        {
            CudaCallKind.BooleanToInteger => $"(({argument.Code}) ? 1 : 0)",
            CudaCallKind.IntegerToBoolean => $"(({argument.Code}) != 0)",
            CudaCallKind.SignedToUnsigned => $"((unsigned long long)({argument.Code}))",
            CudaCallKind.Unwrap => argument.Code,
            _ => throw new InvalidOperationException($"Unknown conversion intrinsic '{kind}'.")
        };
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                invocation.Type,
                CudaEffectIr.None,
                false,
                invocation.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerConversion(IConversionOperation conversion)
    {
        if (conversion.GetConversion().IsInlineArray)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InlineArraySpanConversion,
                conversion.Syntax.GetLocation(),
                conversion.Operand.Syntax.ToString()));
            return InvalidExpression(conversion.Syntax.GetLocation());
        }
        if (conversion.IsChecked)
        {
            ReportUnsupported(conversion.Syntax);
            return InvalidExpression(conversion.Syntax.GetLocation());
        }
        if (TryLowerFunctionsConversion(conversion, out var functionsConversion))
            return functionsConversion;
        if (TryGetUserDefinedCall(conversion.OperatorMethod, out var conversionTarget, out var conversionCall))
        {
            return LowerUserDefinedCall(
                conversionTarget,
                conversionCall,
                [conversion.Operand],
                conversion.Type,
                conversion.Syntax.GetLocation());
        }
        if (conversion.Type is IArrayTypeSymbol { Rank: 1 } nullArray && IsNullConstant(conversion.Operand))
            return LowerNullArrayConversion(conversion, nullArray);
        var operand = LowerOperation(conversion.Operand);
        // `this = default` wraps the default of the struct in a conversion to the same type that is not an identity one.
        if (conversion.Conversion.IsIdentity ||
            conversion.Operand is IDefaultValueOperation &&
            SymbolEqualityComparer.Default.Equals(conversion.Operand.Type, conversion.Type) ||
            plan.IsCudaInt32Type(conversion.OperatorMethod?.ContainingType))
        {
            return operand with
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

        if (plan.IsArrayViewType(conversion.Operand.Type) &&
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
            var typeName = FormatType(conversion.Type!, false, conversion.Syntax.GetLocation());
            return ValueExpression(new CudaValueIr(
                $"(({typeName})({FormatConstant(conversion.ConstantValue.Value, conversion.Type)}))",
                conversion.Type,
                CudaEffectIr.None,
                false,
                conversion.Syntax.GetLocation()));
        }

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        if (operand.Value.Type?.SpecialType == SpecialType.System_IntPtr &&
            conversion.Type?.SpecialType is SpecialType.System_Int64 or SpecialType.System_UInt64)
        {
            prefix.AddRange(operand.Prefix);
            var castName = conversion.Type.SpecialType == SpecialType.System_Int64
                ? "long long"
                : "unsigned long long";
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    $"(({castName})({operand.Value.Code}))",
                    conversion.Type,
                    operand.Value.Effects,
                    false,
                    conversion.Syntax.GetLocation()));
        }
        var value = Materialize(operand, prefix);
        string code;
        if (conversion.Type is null)
        {
            ReportUnsupported(conversion.Syntax);
            code = value.Code;
        }
        else if (!TryPlanConversion(conversion, out var conversionHelper))
        {
            ReportUnsupported(conversion.Syntax);
            code = value.Code;
        }
        else
        {
            code = ConversionCode(conversionHelper, conversion.Type, value.Code, conversion.Syntax.GetLocation());
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                conversion.Type,
                CudaEffectIr.None,
                false,
                conversion.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerNullArrayConversion(IConversionOperation conversion, IArrayTypeSymbol nullArray)
    {
        plan.RequireArrayViews();
        var element = FormatType(nullArray.ElementType, false, conversion.Syntax.GetLocation());
        return ValueExpression(new CudaValueIr(
            $"csharp2cuda_array_view<{element}>(nullptr, 0, true)",
            conversion.Type,
            CudaEffectIr.None,
            false,
            conversion.Syntax.GetLocation())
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
            return InvalidExpression(conversion.Syntax.GetLocation());
        }

        var targetReadOnly = conversion.Type is INamedTypeSymbol targetView &&
            plan.IsSpanType(targetView, out var readOnly) && readOnly;
        if (!targetReadOnly && operand.Value.ViewMutability == CudaViewMutability.ReadOnly)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ViewEscape,
                conversion.Syntax.GetLocation(),
                conversion.Syntax.ToString()));
            return InvalidExpression(conversion.Syntax.GetLocation());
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
                    conversion.Syntax.GetLocation()),
                sourceTuple.TupleElements[index].Type,
                targetTuple.TupleElements[index].Type,
                prefix,
                conversion.Syntax.GetLocation());
            if (converted is null)
            {
                ReportUnsupported(conversion.Syntax);
                return InvalidExpression(conversion.Syntax.GetLocation());
            }
            convertedElements[index] = MaterializeValue(converted, prefix).Code;
        }

        var targetName = FormatType(targetTuple, false, conversion.Syntax.GetLocation());
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{targetName}{{{string.Join(", ", convertedElements)}}}",
                targetTuple,
                CudaEffectIr.None,
                false,
                conversion.Syntax.GetLocation()));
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
        if (classified.IsIdentity || plan.IsCudaInt32Type(classified.MethodSymbol?.ContainingType))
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
            plan.RecordFunctionsTypeHeaders(resolvedTarget);
            return $"(({FormatType(resolvedTarget, false, location)})({converted}))";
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
        return new CudaValueIr(call.Format([argument]), target.ReturnType, CudaEffectIr.Call, false, location);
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
            return InvalidExpression(binary.Syntax.GetLocation());
        }
        if (binary.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals &&
            TryLowerViewNullComparison(binary, out var viewNullComparison))
        {
            return viewNullComparison;
        }
        if (binary.OperatorMethod is { } recordOperator &&
            CudaEmissionPlan.IsGeneratedRecordMember(recordOperator) &&
            binary.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals)
        {
            return LowerRecordEquality(
                binary.LeftOperand,
                binary.RightOperand,
                binary.OperatorKind == BinaryOperatorKind.NotEquals,
                binary.Type,
                binary.Syntax.GetLocation());
        }
        if (TryLowerFunctionsBuiltInBinary(binary, out var functionsBinary))
            return functionsBinary;
        if (binary.OperatorMethod is { } functionsOperator &&
            CudaFunctionsMetadata.IsFunctionsNamedType(functionsOperator.ContainingType))
        {
            return UnsupportedExpression(binary);
        }
        if (TryGetUserDefinedCall(binary.OperatorMethod, out var binaryTarget, out var binaryCall))
        {
            return LowerUserDefinedCall(
                binaryTarget,
                binaryCall,
                [binary.LeftOperand, binary.RightOperand],
                binary.Type,
                binary.Syntax.GetLocation());
        }
        if (binary.OperatorKind is BinaryOperatorKind.ConditionalAnd or
            BinaryOperatorKind.ConditionalOr)
        {
            return LowerShortCircuit(binary);
        }

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var operands = new List<OperandSlot>();
        var leftSlot = AddOperand(operands, binary.LeftOperand, prefix);
        var rightSlot = AddOperand(operands, binary.RightOperand, prefix);
        var left = leftSlot.Value;
        var right = rightSlot.Value;
        if (!TryPlanBinary(binary, out var helper))
        {
            ReportUnsupported(binary.Syntax);
            return InvalidExpression(binary.Syntax.GetLocation());
        }

        string code;
        if (helper is not null)
            code = $"{helper}({left.Code}, {right.Code})";
        else
        {
            code = $"(({left.Code}) {GetBinaryOperator(binary.OperatorKind)} ({right.Code}))";
        }
        var effects = binary.OperatorKind is BinaryOperatorKind.Divide or
            BinaryOperatorKind.Remainder
            ? CudaEffectIr.Trap
            : CudaEffectIr.None;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                binary.Type,
                effects,
                false,
                binary.Syntax.GetLocation())
            {
                PointsToReadOnly = IsReadOnlyPointerExpression(binary)
            });
    }

    private bool IsInlineArrayMember(IOperation operation)
    {
        while (operation is IConversionOperation { Type: IPointerTypeSymbol } cast)
            operation = cast.Operand;
        return operation is IFieldReferenceOperation reference &&
            plan.TryGetField(reference.Field, out var member) &&
            member.InlineArrayLength > 0;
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var view = Materialize(LowerOperation(viewOperation), prefix);
        var code = $"({view.Code}).is_null";
        if (binary.OperatorKind == BinaryOperatorKind.NotEquals)
            code = $"!({code})";
        result = new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                binary.Type,
                CudaEffectIr.Read,
                false,
                binary.Syntax.GetLocation()));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var left = Materialize(LowerOperation(binary.LeftOperand), prefix);
        var resultName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            "bool",
            resultName,
            null,
            false,
            binary.Syntax.GetLocation()));
        var right = LowerOperation(binary.RightOperand);
        var rightStatements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        rightStatements.AddRange(right.Prefix);
        rightStatements.Add(CreateAssignmentStatement(resultName, right.Value, binary.Syntax.GetLocation()));
        var fallback = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd ? "false" : "true";
        var fallbackStatement = CreateAssignmentStatement(
            resultName,
            new CudaValueIr(
                fallback,
                binary.Type,
                CudaEffectIr.None,
                true,
                binary.Syntax.GetLocation()),
            binary.Syntax.GetLocation());
        var condition = binary.OperatorKind == BinaryOperatorKind.ConditionalAnd
            ? left
            : left with { Code = $"!({left.Code})" };
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(condition),
            new CudaStatementGroupIr(rightStatements.ToImmutable(), binary.Syntax.GetLocation()),
            fallbackStatement,
            binary.Syntax.GetLocation()));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                resultName,
                binary.Type,
                CudaEffectIr.None,
                true,
                binary.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerUnary(IUnaryOperation unary)
    {
        if (unary.IsChecked)
        {
            ReportUnsupported(unary.Syntax);
            return InvalidExpression(unary.Syntax.GetLocation());
        }
        if (TryGetUserDefinedCall(unary.OperatorMethod, out var unaryTarget, out var unaryCall))
        {
            return LowerUserDefinedCall(
                unaryTarget,
                unaryCall,
                [unary.Operand],
                unary.Type,
                unary.Syntax.GetLocation());
        }
        if (TryLowerFunctionsBuiltInUnary(unary, out var functionsUnary))
            return functionsUnary;
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var operand = Materialize(LowerOperation(unary.Operand), prefix);
        if (!TryPlanUnary(unary, out var helper))
        {
            ReportUnsupported(unary.Syntax);
            return InvalidExpression(unary.Syntax.GetLocation());
        }
        string code;
        if (helper is not null)
            code = $"{helper}({operand.Code})";
        else
        {
            code = $"({GetUnaryOperator(unary.OperatorKind)}({operand.Code}))";
        }
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                code,
                unary.Type,
                CudaEffectIr.None,
                false,
                unary.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerSimpleAssignment(ISimpleAssignmentOperation assignment)
    {
        if (assignment.IsRef &&
            assignment.Target is ILocalReferenceOperation { Local.RefKind: not RefKind.None } local)
        {
            var reference = LowerReferenceOperation(assignment.Value);
            var name = plan.GetIdentifier(local.Local);
            return new CudaExpressionIr(
                reference.Prefix,
                new CudaValueIr(
                    $"*({name} = {reference.Value.Code})",
                    assignment.Type,
                    CudaEffectIr.Write,
                    false,
                    assignment.Syntax.GetLocation()));
        }
        if (assignment.Target is IDiscardOperation)
            return LowerOperation(assignment.Value);

        if (assignment.Target is IPropertyReferenceOperation property &&
            !plan.TryGetProperty(property.Property, out _) &&
            property.Property.SetMethod is { } setter &&
            plan.InvokedAccessor(property, setter, function) is { } resolvedSetter &&
            plan.GetCallPlan(plan.ResolveMethod(resolvedSetter, function)) is
            { Kind: CudaCallKind.PlannedFunction } setterCall)
        {
            return LowerPropertySetter(property, assignment.Value, resolvedSetter, setterCall);
        }

        if (CudaFunctionsMetadata.IsAtomicRefType(assignment.Type) ||
            CudaFunctionsMetadata.IsTemplateConstructorType(assignment.Target.Type))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax.GetLocation());
        }
        var place = LowerPlace(assignment.Target);
        RejectWrite(place, assignment.Target);
        RejectDroppedConst(assignment.Type, assignment.Value, IsReadOnlyPointerExpression(assignment.Target));
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = MaterializeTarget(place, prefix);
        var value = Materialize(LowerOperation(assignment.Value), prefix);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = {value.Code})",
                assignment.Type,
                CudaEffectIr.Write,
                false,
                assignment.Syntax.GetLocation())
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerTuple(ITupleOperation tuple)
    {
        if (!CudaEmissionPlan.IsTupleType(tuple.Type))
            return UnsupportedExpression(tuple);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var tupleSlots = new List<OperandSlot>();
        foreach (var element in tuple.Elements)
            AddOperand(tupleSlots, element, prefix);
        var elements = new string[tupleSlots.Count];
        for (var index = 0; index < tupleSlots.Count; index++)
            elements[index] = tupleSlots[index].Value.Code;
        var typeName = FormatType(tuple.Type!, false, tuple.Syntax.GetLocation());
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"{typeName}{{{string.Join(", ", elements)}}}",
                tuple.Type,
                CudaEffectIr.None,
                false,
                tuple.Syntax.GetLocation()));
    }

    private CudaExpressionIr LowerTupleBinary(ITupleBinaryOperation tuple)
    {
        if (tuple.OperatorKind is not (BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals) ||
            tuple.LeftOperand.Type is not INamedTypeSymbol { IsTupleType: true } tupleType)
        {
            return UnsupportedExpression(tuple);
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var left = LowerOperation(tuple.LeftOperand);
        prefix.AddRange(left.Prefix);
        var leftName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(tuple.LeftOperand.Type!, false, tuple.LeftOperand.Syntax.GetLocation()),
            leftName,
            left.Value,
            false,
            tuple.LeftOperand.Syntax.GetLocation()));
        var right = LowerOperation(tuple.RightOperand);
        prefix.AddRange(right.Prefix);
        var rightName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(tuple.RightOperand.Type!, false, tuple.RightOperand.Syntax.GetLocation()),
            rightName,
            right.Value,
            false,
            tuple.RightOperand.Syntax.GetLocation()));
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
            prefix.ToImmutable(),
            new CudaValueIr(
                equality,
                tuple.Type,
                ComparisonEffects(tupleType),
                false,
                tuple.Syntax.GetLocation()));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        // x.Equals(y) reads x when the method runs, after y: an argument that can write is evaluated first.
        CudaValueIr leftValue;
        CudaValueIr rightValue;
        if (receiverByReference && IsVariable(leftOperation) && CanWrite(rightOperation))
        {
            var receiver = LowerPlace(leftOperation);
            prefix.AddRange(receiver.Prefix);
            rightValue = Materialize(LowerOperation(rightOperation), prefix);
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
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(recordType, false, leftOperation.Syntax.GetLocation()),
            leftName,
            leftValue,
            false,
            leftOperation.Syntax.GetLocation()));
        if (rightValue is null)
        {
            var right = LowerOperation(rightOperation);
            prefix.AddRange(right.Prefix);
            rightValue = right.Value;
        }
        var rightName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(recordType, false, rightOperation.Syntax.GetLocation()),
            rightName,
            rightValue,
            false,
            rightOperation.Syntax.GetLocation()));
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
            return plan.GetCallPlan(plan.ResolveMethod(declared, function)) is
            { Kind: CudaCallKind.PlannedFunction } call
                    ? $"{call.Name}(&({left}), {right})"
                    : null;
        }
        var comparisons = new List<string>(record.Fields.Count + record.Properties.Count);
        foreach (var member in record.StorageMembers)
        {
            var name = plan.GetIdentifier(member.Symbol);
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
            prefix.ToImmutable(),
            new CudaValueIr(
                "((void)0)",
                invocation.Type,
                CudaEffectIr.None,
                true,
                invocation.Syntax.GetLocation()));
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
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(assignment.Value.Type!, false, assignment.Value.Syntax.GetLocation()),
            valueName,
            value.Value,
            false,
            assignment.Value.Syntax.GetLocation()));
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
            return InvalidExpression(assignment.Syntax.GetLocation());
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
                assignment.Syntax.GetLocation()));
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
        var calls = components.Any(component => !IsStored(component));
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
                $"({source}).{plan.GetIdentifier(component)}",
                type,
                CudaEffectIr.Read,
                false,
                location);
        }
        return component is IPropertySymbol { ReturnsByRef: false, ReturnsByRefReadonly: false, GetMethod: { } getter } &&
            plan.GetCallPlan(plan.ResolveMethod(getter, function)) is { Kind: CudaCallKind.PlannedFunction } call
                ? new CudaValueIr(call.Format([$"&({source})"]), type, CudaEffectIr.Call, false, location)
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
        plan.GetCallPlan(plan.ResolveMethod(method, function)) is { Kind: CudaCallKind.PlannedFunction };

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
                plan.GetIdentifier(local.Local),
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
            return InvalidExpression(property.Syntax.GetLocation());
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var offset = target.IsStatic ? 0 : 1;
        var arguments = new string?[target.Parameters.Length + offset];
        if (!target.IsStatic)
            arguments[0] = LowerInstanceAddress(property.Instance!, prefix, getter);
        foreach (var argument in property.Arguments.OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
                continue;
            arguments[argument.Parameter.Ordinal + offset] = LowerCallArgument(
                argument.Value,
                target.Parameters[argument.Parameter.Ordinal],
                prefix);
        }
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                call.Format(arguments),
                property.Type,
                CudaEffectIr.Call,
                false,
                property.Syntax.GetLocation()));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = new string?[target.Parameters.Length + 1];
        arguments[0] = LowerInstanceAddress(property.Instance, prefix);
        foreach (var argument in property.Arguments.OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
                continue;
            arguments[argument.Parameter.Ordinal + 1] = LowerCallArgument(
                argument.Value,
                target.Parameters[argument.Parameter.Ordinal],
                prefix);
        }
        var value = Materialize(LowerOperation(assignedValue), prefix);
        arguments[^1] = value.Code;
        foreach (ref var argument in arguments.AsSpan())
            argument ??= "csharp2cuda_invalid";
        prefix.Add(new CudaExpressionStatementIr(
            ValueExpression(new CudaValueIr(
                call.Format(arguments),
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Void),
                CudaEffectIr.Call | CudaEffectIr.Write,
                false,
                property.Syntax.GetLocation())),
            property.Syntax.GetLocation()));
        return new CudaExpressionIr(prefix.ToImmutable(), value);
    }

    private string LowerInstanceAddress(
        IOperation instance,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        IMethodSymbol? member = null)
    {
        if (member is not null && NeedsCopy(instance, member))
            return LowerCopyAddress(instance, prefix);

        // p->Member: Roslyn reports the instance as an implicit operation of the struct type whose only child is the pointer p.
        // The value of p is the address of the struct; the address of p (or of a copy of it) would reach the variable, not the struct.
        if (instance is { Kind: OperationKind.None, IsImplicit: true, ChildOperations.Count: 1 })
        {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
            var pointer = instance.ChildOperations.Single();
#pragma warning restore HLQ005
            if (pointer.Type is IPointerTypeSymbol)
                return Materialize(LowerOperation(pointer), prefix).Code;
        }
        // A member works on the original where C# names a variable, and on a copy of a value. A field of a value
        // that was just built is already in a copy that nothing else reads, so the member works on it there.
        if (!IsVariable(instance) && !IsFieldOfFreshValue(instance))
            return LowerCopyAddress(instance, prefix);
        var place = LowerPlace(instance);
        // Behind a pointer to const only a readonly member has a C++ function that can be called, on a const address.
        if (member is not null && IsReadOnlyPlace(instance))
        {
            if (member.IsReadOnly)
                return PinAddress(place with { IsConst = true }, prefix);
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
        return PinAddress(place, prefix);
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
    private string PinAddress(CudaPlaceIr place, ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (!place.IsAddressPinned)
            return MaterializeAddress(place, prefix).Code;
        prefix.AddRange(place.Prefix);
        return place.AddressCode;
    }

    private string LowerCopyAddress(
        IOperation instance,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var value = Materialize(LowerOperation(instance), prefix);
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(value.Type!, false, instance.Syntax.GetLocation()),
            name,
            value,
            false,
            instance.Syntax.GetLocation()));
        return $"&({name})";
    }

    // The place that a ref conditional chooses: a pointer that each branch sets to its own variable.
    private CudaPlaceIr LowerConditionalPlace(IConditionalOperation conditional, IOperation whenFalse)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var viewMutability = CudaViewMutability.None;
        var location = conditional.Syntax.GetLocation();
        var condition = Materialize(LowerOperation(conditional.Condition), prefix);
        var pointerType = semanticModel.Compilation.CreatePointerTypeSymbol(ResolveType(conditional.Type)!);
        var typeName = FormatType(pointerType, false, location);
        var name = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(typeName, name, null, false, location));
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(condition),
            Branch(conditional.WhenTrue),
            Branch(whenFalse),
            location));
        return new CudaPlaceIr(
            prefix.ToImmutable(),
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
            var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
            statements.AddRange(place.Prefix);
            statements.Add(CreateAssignmentStatement(
                name,
                new CudaValueIr($"({typeName})({EscapingAddress(place)})", pointerType, place.Effects, false, location),
                location));
            return new CudaStatementGroupIr(statements.ToImmutable(), location);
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
        if (assignment.IsChecked || assignment.OperatorMethod is { IsStatic: false })
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax.GetLocation());
        }
        if (assignment.Target is IPropertyReferenceOperation property &&
            !IsVariable(property) &&
            !plan.TryGetProperty(property.Property, out _))
        {
            return LowerPropertyCompoundAssignment(property, assignment);
        }

        var place = LowerPlace(assignment.Target);
        RejectWrite(place, assignment.Target);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = MaterializeTarget(place, prefix);
        var current = MaterializeValue(
            new CudaValueIr(
                target,
                assignment.Target.Type,
                CudaEffectIr.Read,
                false,
                assignment.Target.Syntax.GetLocation())
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            },
            prefix);
        current = ApplyUserDefinedCompoundConversion(
            current,
            assignment.InConversion,
            prefix,
            assignment.Syntax.GetLocation());
        var value = Materialize(LowerOperation(assignment.Value), prefix);
        if (TryGetUserDefinedCall(
                assignment.OperatorMethod,
                out var compoundTarget,
                out var compoundCall))
        {
            var operatorResult = MaterializeValue(new CudaValueIr(
                compoundCall.Format([current.Code, value.Code]),
                compoundTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                assignment.Syntax.GetLocation()), prefix);
            operatorResult = ApplyUserDefinedCompoundConversion(
                operatorResult,
                assignment.OutConversion,
                prefix,
                assignment.Syntax.GetLocation());
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                new CudaValueIr(
                    $"({target} = {operatorResult.Code})",
                    assignment.Type,
                    CudaEffectIr.Write,
                    false,
                    assignment.Syntax.GetLocation()));
        }
        if (TryLowerFunctionsBuiltInCompound(assignment, target, current.Code, value.Code, prefix, out var functionsCompound))
            return functionsCompound;
        if (!TryPlanCompound(assignment, out var helper))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax.GetLocation());
        }
        string result;
        if (helper is not null)
            result = $"{helper}({current.Code}, {value.Code})";
        else
        {
            result = $"(({current.Code}) {GetBinaryOperator(assignment.OperatorKind)} ({value.Code}))";
        }
        result = ApplyCompoundResultConversion(result, assignment.Target.Type);
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                $"({target} = {result})",
                assignment.Type,
                CudaEffectIr.Read | CudaEffectIr.Write,
                false,
                assignment.Syntax.GetLocation())
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr LowerIncrement(IIncrementOrDecrementOperation increment)
    {
        if (increment.IsChecked || increment.OperatorMethod is { IsStatic: false })
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax.GetLocation());
        }
        if (increment.Target is IPropertyReferenceOperation property &&
            !IsVariable(property) &&
            !plan.TryGetProperty(property.Property, out _))
        {
            return LowerPropertyIncrement(property, increment);
        }

        var place = LowerPlace(increment.Target);
        RejectWrite(place, increment.Target);
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = MaterializeTarget(place, prefix);
        if (TryGetUserDefinedCall(
                increment.OperatorMethod,
                out var incrementTarget,
                out var incrementCall))
        {
            var current = MaterializeValue(new CudaValueIr(
                target,
                increment.Target.Type,
                CudaEffectIr.Read,
                false,
                increment.Target.Syntax.GetLocation()), prefix);
            var updated = MaterializeValue(new CudaValueIr(
                incrementCall.Format([current.Code]),
                incrementTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                increment.Syntax.GetLocation()), prefix);
            prefix.Add(CreateAssignmentStatement(
                target,
                updated,
                increment.Syntax.GetLocation()));
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                increment.IsPostfix ? current : updated);
        }
        if (TryLowerFunctionsBuiltInIncrement(increment, target, place.HoldsReadOnlyPointer, prefix, out var functionsIncrement))
            return functionsIncrement;
        if (!TryPlanIncrement(increment, out var helper))
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax.GetLocation());
        }
        // The helpers take a reference, which claims the type's alignment: a misaligned member goes through a copy.
        if (helper is not null && place.Packed is not null)
            return IncrementThroughCopy(increment, helper, target, prefix);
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
                increment.Syntax.GetLocation())
            {
                PointsToReadOnly = place.HoldsReadOnlyPointer
            });
    }

    private CudaExpressionIr IncrementThroughCopy(
        IIncrementOrDecrementOperation increment,
        string helper,
        string target,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var location = increment.Syntax.GetLocation();
        var copy = MaterializeValue(
            new CudaValueIr(target, increment.Target.Type, CudaEffectIr.Read, false, location),
            prefix);
        var result = MaterializeValue(
            new CudaValueIr($"{helper}({copy.Code})", increment.Type, CudaEffectIr.Read | CudaEffectIr.Write, false, location),
            prefix);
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

        var current = Materialize(
            ValueExpression(new CudaValueIr(
                getterCall.Format(getterArguments),
                property.Type,
                CudaEffectIr.Call | CudaEffectIr.Read,
                false,
                property.Syntax.GetLocation())),
            prefix);
        current = ApplyUserDefinedCompoundConversion(
            current,
            assignment.InConversion,
            prefix,
            assignment.Syntax.GetLocation());
        var value = Materialize(LowerOperation(assignment.Value), prefix);
        if (TryGetUserDefinedCall(
                assignment.OperatorMethod,
                out var compoundTarget,
                out var compoundCall))
        {
            var updated = MaterializeValue(new CudaValueIr(
                compoundCall.Format([current.Code, value.Code]),
                compoundTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                assignment.Syntax.GetLocation()), prefix);
            updated = ApplyUserDefinedCompoundConversion(
                updated,
                assignment.OutConversion,
                prefix,
                assignment.Syntax.GetLocation());
            setterArguments.Add(updated.Code);
            prefix.Add(CreateCallStatement(
                setterCall,
                setterArguments,
                property.Syntax.GetLocation()));
            return new CudaExpressionIr(prefix.ToImmutable(), updated);
        }
        if (!TryPlanCompound(assignment, out var helper))
        {
            ReportUnsupported(assignment.Syntax);
            return InvalidExpression(assignment.Syntax.GetLocation());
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
            assignment.Syntax.GetLocation()), prefix);
        setterArguments.Add(result.Code);
        prefix.Add(CreateCallStatement(
            setterCall,
            setterArguments,
            property.Syntax.GetLocation()));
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
            return InvalidExpression(increment.Syntax.GetLocation());
        }

        var currentName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(property.Type!, false, property.Syntax.GetLocation()),
            currentName,
            new CudaValueIr(
                getterCall.Format(getterArguments),
                property.Type,
                CudaEffectIr.Call | CudaEffectIr.Read,
                false,
                property.Syntax.GetLocation()),
            false,
            property.Syntax.GetLocation()));
        if (TryGetUserDefinedCall(
                increment.OperatorMethod,
                out var incrementTarget,
                out var incrementCall))
        {
            var updated = MaterializeValue(new CudaValueIr(
                incrementCall.Format([currentName]),
                incrementTarget.ReturnType,
                CudaEffectIr.Call,
                false,
                increment.Syntax.GetLocation()), prefix);
            setterArguments.Add(updated.Code);
            prefix.Add(CreateCallStatement(
                setterCall,
                setterArguments,
                property.Syntax.GetLocation()));
            return new CudaExpressionIr(
                prefix.ToImmutable(),
                increment.IsPostfix
                    ? ReferenceExpression(
                        currentName,
                        property.Type,
                        increment.Syntax.GetLocation()).Value
                    : updated);
        }
        if (!TryPlanIncrement(increment, out var helper))
        {
            ReportUnsupported(increment.Syntax);
            return InvalidExpression(increment.Syntax.GetLocation());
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
            increment.Syntax.GetLocation()), prefix);
        setterArguments.Add(currentName);
        prefix.Add(CreateCallStatement(
            setterCall,
            setterArguments,
            property.Syntax.GetLocation()));
        return new CudaExpressionIr(prefix.ToImmutable(), result);
    }

    private bool TryGetUserDefinedCall(
        IMethodSymbol? method,
        out IMethodSymbol target,
        out CudaCallPlan call)
    {
        target = null!;
        call = null!;
        if (method is null || plan.IsCudaInt32Type(method.ContainingType))
            return false;
        target = plan.ResolveMethod(method, function);
        if (plan.GetCallPlan(target) is not { Kind: CudaCallKind.PlannedFunction } planned)
            return false;
        call = planned;
        return true;
    }

    private CudaValueIr ApplyUserDefinedCompoundConversion(
        CudaValueIr value,
        CommonConversion conversion,
        ImmutableArray<CudaStatementIr>.Builder prefix,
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
        return MaterializeValue(
            CallConversionOperator(conversionTarget, conversionCall, value, prefix, location),
            prefix);
    }

    private CudaExpressionIr LowerUserDefinedCall(
        IMethodSymbol target,
        CudaCallPlan call,
        IReadOnlyList<IOperation> operands,
        ITypeSymbol? resultType,
        Location location)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var arguments = new string[target.Parameters.Length];
        if (operands.Count != arguments.Length)
        {
            ReportUnsupported(operands[0].Syntax);
            return InvalidExpression(location);
        }
        var slots = new List<OperandSlot>();
        for (var index = 0; index < operands.Count; index++)
            AddArgumentOperand(slots, operands[index], target.Parameters[index], prefix);
        for (var index = 0; index < operands.Count; index++)
            arguments[index] = slots[index].Code;
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                call.Format(arguments),
                ResolveType(resultType),
                plan.IsPureCall(target) ? CudaEffectIr.None : CudaEffectIr.Call,
                false,
                location));
    }

    private bool TryPreparePropertyMutation(
        IPropertyReferenceOperation property,
        out CudaCallPlan getterCall,
        out CudaCallPlan setterCall,
        out List<string> getterArguments,
        out List<string> setterArguments,
        out ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        getterCall = null!;
        setterCall = null!;
        getterArguments = [];
        setterArguments = [];
        prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        if (property.Instance is null ||
            property.Property.GetMethod is not { } getter ||
            property.Property.SetMethod is not { } setter)
        {
            return false;
        }

        var targetGetter = plan.ResolveMethod(getter, function);
        var targetSetter = plan.ResolveMethod(setter, function);
        if (plan.GetCallPlan(targetGetter) is not
            { Kind: CudaCallKind.PlannedFunction } resolvedGetter ||
            plan.GetCallPlan(targetSetter) is not
            { Kind: CudaCallKind.PlannedFunction } resolvedSetter)
        {
            return false;
        }

        getterCall = resolvedGetter;
        setterCall = resolvedSetter;
        var receiver = LowerInstanceAddress(property.Instance, prefix);
        var indexes = new string?[targetGetter.Parameters.Length];
        foreach (var argument in property.Arguments.OrderBy(static item => item.Syntax.SpanStart))
        {
            if (argument.Parameter is null)
                continue;
            indexes[argument.Parameter.Ordinal] = LowerCallArgument(
                argument.Value,
                targetGetter.Parameters[argument.Parameter.Ordinal],
                prefix);
        }
        getterArguments.Add(receiver);
        setterArguments.Add(receiver);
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
        IEnumerable<string> arguments,
        Location location) => new(
            ValueExpression(new CudaValueIr(
                call.Format(arguments),
                null,
                CudaEffectIr.Call | CudaEffectIr.Write,
                false,
                location)),
            location);

    private CudaExpressionIr LowerConditional(IConditionalOperation conditional)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var condition = Materialize(LowerOperation(conditional.Condition), prefix);
        if (conditional.Type is null)
        {
            ReportUnsupported(conditional.Syntax);
            return InvalidExpression(conditional.Syntax.GetLocation());
        }
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(conditional);
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(conditional.Type, overReadOnly, conditional.Syntax.GetLocation()),
            resultName,
            null,
            false,
            conditional.Syntax.GetLocation()));
        var whenTrue = CreateConditionalAssignment(
            resultName,
            LowerOperation(conditional.WhenTrue),
            conditional.Syntax.GetLocation());
        var whenFalse = CreateConditionalAssignment(
            resultName,
            LowerOperation(conditional.WhenFalse!),
            conditional.Syntax.GetLocation());
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(condition),
            whenTrue,
            whenFalse,
            conditional.Syntax.GetLocation()));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                resultName,
                conditional.Type,
                CudaEffectIr.None,
                true,
                conditional.Syntax.GetLocation())
            {
                PointsToReadOnly = overReadOnly
            });
    }

    private CudaExpressionIr LowerSwitchExpression(ISwitchExpressionOperation selection)
    {
        if (selection.Type is null)
            return UnsupportedExpression(selection);

        if (selection.Arms.Any(static arm =>
                arm.Guard is not null ||
                arm.Pattern is not (IDiscardPatternOperation or IConstantPatternOperation)))
        {
            return LowerPatternSwitchExpression(selection);
        }

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var value = Materialize(LowerOperation(selection.Value), prefix);
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(selection);
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(selection.Type, overReadOnly, selection.Syntax.GetLocation()),
            resultName,
            null,
            false,
            selection.Syntax.GetLocation()));

        var sections = ImmutableArray.CreateBuilder<CudaSwitchSectionIr>();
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

            var lowered = LowerOperation(arm.Value);
            var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
            statements.AddRange(lowered.Prefix);
            statements.Add(CreateAssignmentStatement(
                resultName,
                lowered.Value,
                arm.Value.Syntax.GetLocation()));
            statements.Add(new CudaBreakStatementIr(arm.Value.Syntax.GetLocation()));
            sections.Add(new CudaSwitchSectionIr(
                [label],
                statements.ToImmutable(),
                arm.Syntax.GetLocation()));
        }

        if (!hasDefault)
        {
            sections.Add(new CudaSwitchSectionIr(
                [null],
                [new CudaTrapStatementIr(selection.Syntax.GetLocation())],
                selection.Syntax.GetLocation()));
        }
        prefix.Add(new CudaSwitchStatementIr(
            ValueExpression(value),
            sections.ToImmutable(),
            selection.Syntax.GetLocation()));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                resultName,
                selection.Type,
                CudaEffectIr.None,
                true,
                selection.Syntax.GetLocation())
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
                var viewPrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
                var view = Materialize(LowerOperation(unwrapped), viewPrefix);
                var code = negated ? $"!(({view.Code}).is_null)" : $"({view.Code}).is_null";
                return new CudaExpressionIr(
                    viewPrefix.ToImmutable(),
                    new CudaValueIr(
                        code,
                        semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean),
                        CudaEffectIr.Read,
                        false,
                        operation.Syntax.GetLocation()));
            }
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var input = LowerOperation(operation.Value);
        prefix.AddRange(input.Prefix);
        var inputName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(operation.Value.Type!, false, operation.Value.Syntax.GetLocation()),
            inputName,
            input.Value,
            false,
            operation.Value.Syntax.GetLocation()));
        var inputValue = new CudaValueIr(
            inputName,
            operation.Value.Type,
            CudaEffectIr.Read,
            true,
            operation.Value.Syntax.GetLocation());
        if (!TryLowerPattern(operation.Pattern, inputValue, out var condition, out var bindings))
            return InvalidExpression(operation.Syntax.GetLocation());
        prefix.AddRange(condition.Prefix);
        prefix.AddRange(bindings);
        return new CudaExpressionIr(prefix.ToImmutable(), condition.Value);
    }

    private CudaStatementGroupIr LowerPatternSwitch(
        SwitchStatementSyntax syntax,
        ISwitchOperation operation)
    {
        var breakLabel = $"csharp2cuda_switch_break_{labelIndex++}";
        patternSwitchBreakLabels.Add(syntax, breakLabel);
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var input = LowerOperation(operation.Value);
        statements.AddRange(input.Prefix);
        var inputName = NewTemporaryName();
        statements.Add(new CudaVariableDeclarationStatementIr(
            FormatType(operation.Value.Type!, false, syntax.Expression.GetLocation()),
            inputName,
            input.Value,
            false,
            syntax.Expression.GetLocation()));
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        var matchedName = NewTemporaryName();
        statements.Add(new CudaVariableDeclarationStatementIr(
            "bool",
            matchedName,
            new CudaValueIr("false", boolType, CudaEffectIr.None, true, syntax.GetLocation()),
            false,
            syntax.GetLocation()));
        var inputValue = new CudaValueIr(
            inputName,
            operation.Value.Type,
            CudaEffectIr.Read,
            true,
            syntax.Expression.GetLocation());
        var deferredDefaultArms = ImmutableArray.CreateBuilder<CudaStatementIr>();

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

                var body = sectionSyntax.Statements
                    .Select(LowerStatement)
                    .ToImmutableArray();
                var arm = CreatePatternArm(
                    matchedName,
                    condition,
                    bindings,
                    guard,
                    body,
                    clause.Syntax.GetLocation());
                if (clause is IDefaultCaseClauseOperation)
                    deferredDefaultArms.Add(arm);
                else
                    statements.Add(arm);
            }
        }
        statements.AddRange(deferredDefaultArms);
        patternSwitchBreakLabels.Remove(syntax);
        if (statements.Any(static arm => arm is CudaIfStatementIr { Condition.Prefix.IsEmpty: false }))
        {
            var arms = new CudaBlockStatementIr(statements.ToImmutable(), syntax.GetLocation());
            statements.Clear();
            statements.Add(arms);
        }
        statements.Add(new CudaLabelStatementIr(breakLabel, syntax.GetLocation()));
        return new CudaStatementGroupIr(statements.ToImmutable(), syntax.GetLocation());
    }

    private CudaStatementIr LowerBreak(BreakStatementSyntax syntax)
    {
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var input = LowerOperation(selection.Value);
        prefix.AddRange(input.Prefix);
        var inputName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(selection.Value.Type!, false, selection.Value.Syntax.GetLocation()),
            inputName,
            input.Value,
            false,
            selection.Value.Syntax.GetLocation()));
        var resultName = NewTemporaryName();
        var overReadOnly = IsReadOnlyPointerExpression(selection);
        prefix.Add(new CudaVariableDeclarationStatementIr(
            FormatType(selection.Type!, overReadOnly, selection.Syntax.GetLocation()),
            resultName,
            null,
            false,
            selection.Syntax.GetLocation()));
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        var matchedName = NewTemporaryName();
        prefix.Add(new CudaVariableDeclarationStatementIr(
            "bool",
            matchedName,
            new CudaValueIr("false", boolType, CudaEffectIr.None, true, selection.Syntax.GetLocation()),
            false,
            selection.Syntax.GetLocation()));
        var inputValue = new CudaValueIr(
            inputName,
            selection.Value.Type,
            CudaEffectIr.Read,
            true,
            selection.Value.Syntax.GetLocation());

        foreach (var arm in selection.Arms)
        {
            if (!TryLowerPattern(arm.Pattern, inputValue, out var condition, out var bindings))
                continue;
            var value = LowerOperation(arm.Value);
            var body = ImmutableArray.CreateBuilder<CudaStatementIr>();
            body.AddRange(value.Prefix);
            body.Add(CreateAssignmentStatement(
                resultName,
                value.Value,
                arm.Value.Syntax.GetLocation()));
            prefix.Add(CreatePatternArm(
                matchedName,
                condition,
                bindings,
                arm.Guard is null ? null : LowerOperation(arm.Guard),
                body.ToImmutable(),
                arm.Syntax.GetLocation()));
        }
        prefix.Add(new CudaIfStatementIr(
            ValueExpression(new CudaValueIr(
                $"!({matchedName})",
                boolType,
                CudaEffectIr.Read,
                false,
                selection.Syntax.GetLocation())),
            new CudaTrapStatementIr(selection.Syntax.GetLocation()),
            null,
            selection.Syntax.GetLocation()));
        return new CudaExpressionIr(
            prefix.ToImmutable(),
            new CudaValueIr(
                resultName,
                selection.Type,
                CudaEffectIr.None,
                true,
                selection.Syntax.GetLocation())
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
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean),
                CudaEffectIr.None,
                true,
                clause.Syntax.GetLocation()));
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
                    semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean),
                    CudaEffectIr.None,
                    false,
                    clause.Syntax.GetLocation()));
            bindings = [];
            return true;
        }
        ReportUnsupported(clause.Syntax);
        condition = InvalidExpression(clause.Syntax.GetLocation());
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
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        var armStatements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        armStatements.AddRange(bindings);
        var selected = ImmutableArray.CreateBuilder<CudaStatementIr>();
        selected.Add(CreateAssignmentStatement(
            matchedName,
            new CudaValueIr("true", boolType, CudaEffectIr.None, true, location),
            location));
        selected.AddRange(body);
        if (guard is null)
        {
            armStatements.AddRange(selected);
        }
        else
        {
            armStatements.Add(new CudaIfStatementIr(
                guard,
                new CudaStatementGroupIr(selected.ToImmutable(), location),
                null,
                location));
        }
        return new CudaIfStatementIr(
            condition with
            {
                Value = condition.Value with
                {
                    Code = $"(!({matchedName}) && ({condition.Value.Code}))",
                    IsSimple = false
                }
            },
            new CudaStatementGroupIr(armStatements.ToImmutable(), location),
            null,
            location);
    }

    private bool TryLowerPattern(
        IPatternOperation pattern,
        CudaValueIr input,
        out CudaExpressionIr condition,
        out ImmutableArray<CudaStatementIr> bindings)
    {
        var boolType = semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean);
        switch (pattern)
        {
            case IDiscardPatternOperation:
                condition = ValueExpression(new CudaValueIr(
                    "true", boolType, CudaEffectIr.None, true, pattern.Syntax.GetLocation()));
                bindings = [];
                return true;
            case IConstantPatternOperation constant:
                {
                    if (plan.IsArrayViewType(input.Type) && IsNullConstant(constant.Value))
                    {
                        condition = ValueExpression(new CudaValueIr(
                            $"({input.Code}).is_null",
                            boolType,
                            CudaEffectIr.Read,
                            false,
                            pattern.Syntax.GetLocation()));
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
                            pattern.Syntax.GetLocation()));
                    bindings = [];
                    return true;
                }
            case IRelationalPatternOperation relational:
                if (TryLowerRelationalPattern(relational, input, out condition))
                {
                    bindings = [];
                    return true;
                }
                break;
            case IBinaryPatternOperation binary:
                {
                    if (!TryLowerPattern(binary.LeftPattern, input, out var left, out var leftBindings) ||
                        !TryLowerPattern(binary.RightPattern, input, out var right, out var rightBindings) ||
                        binary.OperatorKind == BinaryOperatorKind.Or &&
                        (!leftBindings.IsEmpty || !rightBindings.IsEmpty))
                    {
                        break;
                    }
                    var prefixes = ImmutableArray.CreateBuilder<CudaStatementIr>();
                    prefixes.AddRange(left.Prefix);
                    prefixes.AddRange(right.Prefix);
                    var operation = binary.OperatorKind == BinaryOperatorKind.And ? "&&" : "||";
                    condition = new CudaExpressionIr(
                        prefixes.ToImmutable(),
                        new CudaValueIr(
                            $"(({left.Value.Code}) {operation} ({right.Value.Code}))",
                            boolType,
                            CudaEffectIr.None,
                            false,
                            pattern.Syntax.GetLocation()));
                    bindings = binary.OperatorKind == BinaryOperatorKind.And
                        ? leftBindings.AddRange(rightBindings)
                        : [];
                    return true;
                }
            case INegatedPatternOperation negated:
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
            case IDeclarationPatternOperation declaration
                when declaration.Syntax is VarPatternSyntax &&
                    declaration.DeclaredSymbol is ILocalSymbol local:
                bindings =
                [
                    new CudaVariableDeclarationStatementIr(
                        FormatType(
                            local.Type,
                            false,
                            declaration.Syntax.GetLocation()),
                        plan.GetIdentifier(local),
                        input,
                        false,
                        declaration.Syntax.GetLocation())
                ];
                condition = ValueExpression(new CudaValueIr(
                    "true", boolType, CudaEffectIr.None, true, pattern.Syntax.GetLocation()));
                return true;
        }

        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedPattern,
            pattern.Syntax.GetLocation(),
            pattern.Syntax.ToString()));
        condition = InvalidExpression(pattern.Syntax.GetLocation());
        bindings = [];
        return false;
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
            condition = InvalidExpression(relational.Syntax.GetLocation());
            return false;
        }

        var value = LowerOperation(relational.Value);
        condition = new CudaExpressionIr(
            value.Prefix,
            new CudaValueIr(
                $"(({input.Code}) {operation} ({value.Value.Code}))",
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Boolean),
                CudaEffectIr.None,
                false,
                relational.Syntax.GetLocation()));
        return true;
    }

    private static CudaStatementGroupIr CreateConditionalAssignment(
        string target,
        CudaExpressionIr source,
        Location location)
    {
        var statements = ImmutableArray.CreateBuilder<CudaStatementIr>();
        statements.AddRange(source.Prefix);
        statements.Add(CreateAssignmentStatement(target, source.Value, location));
        return new CudaStatementGroupIr(statements.ToImmutable(), location);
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
            return ReferenceExpression(initializedObject, instance.Type, instance.Syntax.GetLocation());
        if (function.IsConstructor)
        {
            return ReferenceExpression(
                "csharp2cuda_constructed",
                function.Symbol.ContainingType,
                instance.Syntax.GetLocation());
        }
        if (!function.HasInstance)
        {
            ReportUnsupported(instance.Syntax);
            return InvalidExpression(instance.Syntax.GetLocation());
        }
        return ValueExpression(new CudaValueIr(
            "*(csharp2cuda_this)",
            function.Symbol.ContainingType,
            CudaEffectIr.Read,
            true,
            instance.Syntax.GetLocation()));
    }

    // Where a variable lies. The target of an assignment to an auto-property is a place too.
    private CudaPlaceIr LowerPlace(IOperation operation)
    {
        var place = LowerPlaceCore(operation);
        return place with
        {
            HoldsReadOnlyPointer = IsReadOnlyPointerExpression(operation),
            IsConst = CudaStorageAnalysis.IsConstInCuda(operation, function) || IsReadOnlyPlace(operation)
        };
    }

    private CudaPlaceIr LowerPlaceCore(IOperation operation)
    {
        while (operation is IConversionOperation { Conversion.IsIdentity: true } conversion)
            operation = conversion.Operand;
        if (IsPointerIndirection(operation))
        {
            var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
            var address = Materialize(
                LowerOperation(operation.ChildOperations.Single()),
                prefix);
#pragma warning restore HLQ005
            return new CudaPlaceIr(
                prefix.ToImmutable(),
                $"*({address.Code})",
                address.Code,
                operation.Type!,
                CudaEffectIr.Read,
                operation.Syntax.GetLocation());
        }
        if (IsPointerElement(operation))
            return LowerPointerElementPlace(operation);
        switch (operation)
        {
            case ILocalReferenceOperation local:
                return LowerVariablePlace(local, local.Local, local.Local.RefKind);
            case IParameterReferenceOperation parameter:
                return LowerVariablePlace(parameter, parameter.Parameter, parameter.Parameter.RefKind);
            case IInstanceReferenceOperation { ReferenceKind: InstanceReferenceKind.ImplicitReceiver } receiver
                when initializedObject is not null:
                return new CudaPlaceIr(
                    [],
                    initializedObject,
                    $"&({initializedObject})",
                    receiver.Type!,
                    CudaEffectIr.Read,
                    receiver.Syntax.GetLocation());
            case IInstanceReferenceOperation instance when function.HasInstance:
                return new CudaPlaceIr(
                    [],
                    "*(csharp2cuda_this)",
                    "csharp2cuda_this",
                    function.Symbol.ContainingType,
                    CudaEffectIr.Read,
                    instance.Syntax.GetLocation());
            case IInstanceReferenceOperation instance when function.IsConstructor:
                return new CudaPlaceIr(
                    [],
                    "csharp2cuda_constructed",
                    "&(csharp2cuda_constructed)",
                    function.Symbol.ContainingType,
                    CudaEffectIr.Read,
                    instance.Syntax.GetLocation());
            case IParenthesizedOperation parenthesized:
                return LowerPlaceCore(parenthesized.Operand);
            case IInvocationOperation invocation when IsVariable(invocation):
                return LowerReturnedPlace(invocation);
            case IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional:
                return LowerConditionalPlace(conditional, whenFalse);
            case ISimpleAssignmentOperation { IsRef: true, Target: ILocalReferenceOperation target } assignment:
                {
                    var assigned = LowerSimpleAssignment(assignment);
                    var place = LowerPlaceCore(target);
                    return place with
                    {
                        Prefix = assigned.Prefix.Add(new CudaExpressionStatementIr(
                            ValueExpression(assigned.Value),
                            assignment.Syntax.GetLocation()))
                    };
                }
            case IFieldReferenceOperation field:
                return LowerFieldPlace(field);
            case IArrayElementReferenceOperation element:
                return LowerElementPlace(element);
            case IImplicitIndexerReferenceOperation indexer when
                indexer.Argument is not IRangeOperation && IsVariable(indexer):
                return LowerImplicitIndexerPlace(indexer);
            case IInlineArrayAccessOperation inlineArray:
                return LowerInlineArrayAccessPlace(inlineArray);
            case IPropertyReferenceOperation property when TryLowerPropertyPlace(property, out var propertyPlace):
                return propertyPlace;
            default:
                diagnostics.Add(Diagnostic.Create(
                    CudaDiagnostics.UnsupportedSyntax,
                    operation.Syntax.GetLocation(),
                    operation.Syntax.Kind().ToString()));
                return new CudaPlaceIr(
                    [],
                    "csharp2cuda_invalid",
                    "nullptr",
                    operation.Type ?? compilationIntType(),
                    CudaEffectIr.None,
                    operation.Syntax.GetLocation());
        }

        ITypeSymbol compilationIntType() =>
            semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);
    }

    // A property is a place when it returns a reference, when it is stored as a field and as an element of a view.
    private bool TryLowerPropertyPlace(IPropertyReferenceOperation property, [NotNullWhen(true)] out CudaPlaceIr? place)
    {
        if (IsVariable(property) &&
            property.Property.GetMethod is { } getter &&
            plan.InvokedAccessor(property, getter, function) is { } resolvedGetter &&
            plan.GetCallPlan(plan.ResolveMethod(resolvedGetter, function)) is
            { Kind: CudaCallKind.PlannedFunction } getterCall)
        {
            place = LowerReturnedPlace(property, resolvedGetter, getterCall);
        }
        else if (property.Instance is not null &&
            CudaFunctionsMetadata.TryGetBuiltInPropertyName(property.Property, out var builtInProperty))
        {
            plan.RecordFunctionsTypeHeaders(ResolveType(property.Type));
            place = LowerBuiltInPropertyPlace(property, property.Instance, builtInProperty);
        }
        else if (property.Instance is not null && plan.TryGetProperty(property.Property, out var propertyPlan))
        {
            place = LowerStoredPropertyPlace(property, property.Instance, plan.GetIdentifier(propertyPlan.Symbol));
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        string access;
        var isConst = property.Property.ReturnsByRefReadonly;
        if (property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
        {
            access = $"({Materialize(LowerOperation(instance), prefix).Code})->{name}";
        }
        else if (IsVariable(instance))
        {
            var owner = LowerPlace(instance);
            prefix.AddRange(owner.Prefix);
            access = $"({owner.AccessCode}).{name}";
            isConst |= owner.IsConst;
        }
        else
        {
            access = $"({Materialize(LowerOperation(instance), prefix).Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax.GetLocation())
        {
            IsConst = isConst
        };
    }

    private CudaPlaceIr LowerStoredPropertyPlace(IPropertyReferenceOperation property, IOperation instance, string name)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        string access;
        CudaPlaceIr? container = null;
        if (property.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
        {
            access = $"({Materialize(LowerOperation(instance), prefix).Code})->{name}";
        }
        else if (IsVariable(instance))
        {
            // A write must reach the variable, so its place is used and not a copy of its value.
            var owner = LowerPlace(instance);
            prefix.AddRange(owner.Prefix);
            access = $"({owner.AccessCode}).{name}";
            container = owner;
        }
        else
        {
            access = $"({Materialize(LowerOperation(instance), prefix).Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax.GetLocation())
        {
            Packed = PackedMember(property, container, name)
        };
    }

    // The variable that a call returns by ref; the call is made once.
    private CudaPlaceIr LowerReturnedPlace(IInvocationOperation invocation)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var called = LowerInvocation(invocation, preserveReference: true);
        var address = Materialize(
            called with { Value = called.Value with { PointsToReadOnly = invocation.TargetMethod.ReturnsByRefReadonly } },
            prefix).Code;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            $"*({address})",
            address,
            invocation.Type!,
            CudaEffectIr.Read,
            invocation.Syntax.GetLocation())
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
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var called = LowerPropertyGetterCall(property, getter, call);
        var pointerType = semanticModel.Compilation.CreatePointerTypeSymbol(ResolveType(property.Type)!);
        var value = called.Value with { Type = pointerType, PointsToReadOnly = getter.ReturnsByRefReadonly };
        var address = Materialize(called with { Value = value }, prefix).Code;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            $"*({address})",
            address,
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax.GetLocation())
        {
            IsAddressPinned = true
        };
    }

    private static bool IsGridConstantParameter(CudaFunctionPlan function, IParameterSymbol parameter) =>
        function.Kind == CudaFunctionKind.Global && parameter.RefKind == RefKind.In;

    private CudaPlaceIr LowerVariablePlace(IOperation reference, ISymbol symbol, RefKind refKind)
    {
        var captured = function.TryGetCapture(symbol, out var capture);
        var name = captured ? capture.EmittedName : plan.GetIdentifier(symbol);
        var isGridConstant = symbol is IParameterSymbol parameter &&
            IsGridConstantParameter(function, parameter);
        var indirect = captured
            ? capture.ByReference
            : refKind != RefKind.None && !isGridConstant;
        return new CudaPlaceIr(
            [],
            indirect ? $"*({name})" : name,
            indirect ? name : $"&({name})",
            reference.Type!,
            CudaEffectIr.Read,
            reference.Syntax.GetLocation())
        {
            IsAddressPinned = isGridConstant
        };
    }

    private CudaPlaceIr LowerFieldPlace(IFieldReferenceOperation field)
    {
        if (TryGetTupleFieldName(field.Field, out var tupleFieldName))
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
                    field.Syntax.GetLocation());
            }
            var tuplePrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            string tupleAccess;
            if (IsVariable(field.Instance))
            {
                var instance = LowerPlace(field.Instance);
                tuplePrefix.AddRange(instance.Prefix);
                tupleAccess = $"({instance.AccessCode}).{tupleFieldName}";
            }
            else
            {
                var instance = Materialize(LowerOperation(field.Instance), tuplePrefix);
                tupleAccess = $"({instance.Code}).{tupleFieldName}";
            }
            return new CudaPlaceIr(
                tuplePrefix.ToImmutable(),
                tupleAccess,
                $"&({tupleAccess})",
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax.GetLocation());
        }
        if ((!plan.TryGetIdentifier(field.Field, out var name) &&
                !CudaFunctionsMetadata.TryGetVectorFieldName(field.Field, out name)) ||
            IsInlineArrayElementField(field.Field))
        {
            ReportUnsupported(field.Syntax);
            name = "csharp2cuda_invalid";
        }
        if (plan.TryGetExplicitFieldLayout(field.Field, out _, out _))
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
                field.Syntax.GetLocation())
            {
                IsAddressPinned = field.Field.IsStatic && plan.TryGetDeviceVariable(field.Field, out _)
            };
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        string access;
        CudaPlaceIr? container = null;
        if (IsPointerMemberAccess(field))
        {
            var instance = Materialize(LowerOperation(fieldInstance), prefix);
            access = $"({instance.Code})->{name}";
        }
        else if (IsPointerIndirection(fieldInstance))
        {
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
            var instance = Materialize(
                LowerOperation(fieldInstance.ChildOperations.Single()),
                prefix);
#pragma warning restore HLQ005
            access = $"({instance.Code})->{name}";
        }
        else if (IsVariable(fieldInstance) || IsFieldOfFreshValue(fieldInstance))
        {
            var instance = LowerPlace(fieldInstance);
            prefix.AddRange(instance.Prefix);
            access = $"({instance.AccessCode}).{name}";
            // this is a pointer already, so a misaligned member of it needs no other one.
            container = fieldInstance is IInstanceReferenceOperation ? null : instance;
        }
        else
        {
            var instance = Materialize(LowerOperation(fieldInstance), prefix);
            access = $"({instance.Code}).{name}";
        }
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            field.Type!,
            CudaEffectIr.Read,
            field.Syntax.GetLocation())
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
        if (!fieldLayouts.TryGetValue(member, out var cached))
        {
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
                cached = match is null ? null : (found, match);
            }
            fieldLayouts[member] = cached;
        }
        if (cached is { } hit)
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
            ? element.ChildOperations.First()
            : element.Syntax is ElementAccessExpressionSyntax syntax
                ? semanticModel.GetOperation(syntax.Expression)
                : null;
        if (target is not IFieldReferenceOperation reference || !IsInlineArrayMember(reference))
            return false;
        array = reference;
        return true;
    }

    // An element of a misaligned inline array is named through the array, so no pointer to it or to the array is made.
    private CudaPlaceIr LowerMisalignedElementPlace(IOperation element, IFieldReferenceOperation array)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var indexOperation = element.ChildOperations.Count == 2
            ? element.ChildOperations.Last()
            : element.Syntax is ElementAccessExpressionSyntax elementSyntax
                ? semanticModel.GetOperation(elementSyntax.ArgumentList.Arguments[0].Expression)
                : null;
        string holderAccess;
        CudaPlaceIr? packedContainer = null;
        if (indexOperation is not null &&
            OperandOrder.CanChange(OperandOrder.Analyze(array), OperandOrder.Analyze(indexOperation)) &&
            TryBindPackedPointerInlineArray(array, prefix, IsReadOnlyPlace(array), out var pinnedAccess))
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
            prefix);
        var access = $"({holderAccess})[{index.Code}]";
        var type = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type!;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            type,
            CudaEffectIr.Read,
            element.Syntax.GetLocation())
        {
            Packed = IsMisaligned(element)
                ? new CudaPackedMember(packedContainer, $"[{index.Code}]", element.Syntax) { IsElement = true }
                : null
        };
    }

    private bool TryBindPackedPointerInlineArray(
        IOperation collectionOperation,
        ImmutableArray<CudaStatementIr>.Builder initializers,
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
            pointerOperation.Syntax.GetLocation());
        var temp = DeclareTemporary(
            pointerIsConst ? $"const {pointeeTypeName}*" : $"{pointeeTypeName}*",
            loweredPointer.Value with { PointsToReadOnly = pointerIsConst },
            initializers);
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
                pointerOperation = instance.ChildOperations.First();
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
            pointerOperation = instance.ChildOperations.First();
            return true;
        }
        pointerOperation = null;
        return false;
    }

    private static IOperation UnwrapIdentityAndParens(IOperation operation)
    {
        while (true)
        {
            if (operation is IConversionOperation { Conversion.IsIdentity: true } conversion)
                operation = conversion.Operand;
            else if (operation is IParenthesizedOperation parenthesized)
                operation = parenthesized.Operand;
            else
                return operation;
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
                field.Syntax.GetLocation());
        }

        if (CudaEmissionPlan.IsUnionStruct(structure))
        {
            var unionPrefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
            var name = plan.GetIdentifier(field.Field);
            string access;
            if (field.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression))
            {
                access = $"({Materialize(LowerOperation(field.Instance), unionPrefix).Code})->{name}";
            }
            else if (IsVariable(field.Instance))
            {
                var owner = LowerPlace(field.Instance);
                unionPrefix.AddRange(owner.Prefix);
                access = $"({owner.AccessCode}).{name}";
            }
            else
            {
                access = $"({Materialize(LowerOperation(field.Instance), unionPrefix).Code}).{name}";
            }
            return new CudaPlaceIr(
                unionPrefix.ToImmutable(),
                access,
                $"&({access})",
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax.GetLocation());
        }

        // Explicit layout is read and written through a typed pointer, so a misaligned field has no translation.
        if (IsMisaligned(field))
            ReportUnsupported(field.Syntax);

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var instanceAddress = LowerInstanceAddress(field.Instance, prefix);
        var byteAddress =
            $"((unsigned char*)({instanceAddress}) + {layout.Offset.ToString(CultureInfo.InvariantCulture)})";
        if (fieldPlan.InlineArrayLength > 0)
        {
            var pointerType = FormatType(fieldPlan.ElementType, false, field.Syntax.GetLocation()) + "*";
            var address = $"(({pointerType})({byteAddress}))";
            return new CudaPlaceIr(
                prefix.ToImmutable(),
                address,
                address,
                field.Type!,
                CudaEffectIr.Read,
                field.Syntax.GetLocation());
        }

        var typeName = FormatType(field.Type!, false, field.Syntax.GetLocation());
        var typedAddress = $"(({typeName}*)({byteAddress}))";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            $"*({typedAddress})",
            typedAddress,
            field.Type!,
            CudaEffectIr.Read,
            field.Syntax.GetLocation());
    }

    private bool TryGetConstantTable(IOperation array, out CudaExpressionIr table)
    {
        if (array is IFieldReferenceOperation { Field: var field } &&
            plan.TryGetConstantArray(field, out var constant))
        {
            table = ReferenceExpression(constant.EmittedName, field.Type, array.Syntax.GetLocation(), CudaViewMutability.ReadOnly);
            return true;
        }
        table = null!;
        return false;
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
                element.Syntax.GetLocation());
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var targetExpression = element.Indices[0] is not IRangeOperation &&
            TryGetConstantTable(element.ArrayReference, out var table)
                ? table
                : LowerOperation(element.ArrayReference);
        prefix.AddRange(targetExpression.Prefix);
        var target = targetExpression.Value;
        if (target.Type is IPointerTypeSymbol)
            target = MaterializeValue(target, prefix);
        var index = element.ArrayReference is IFieldReferenceOperation { Field: var constantField } &&
            plan.TryGetConstantArray(constantField, out var constant)
            ? LowerConstantArrayIndex(element.Indices[0], constant, target, prefix)
            : LowerIndexArgument(element.Indices[0], target, prefix);
        var access = $"({target.Code})[{index.Code}]";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            element.Type!,
            CudaEffectIr.Read,
            element.Syntax.GetLocation())
        {
            ViewMutability = target.ViewMutability
        };
    }

    private CudaPlaceIr LowerImplicitIndexerPlace(IImplicitIndexerReferenceOperation indexer)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(LowerOperation(indexer.Instance), prefix);
        if (!plan.IsArrayViewType(indexer.Instance.Type))
            ReportUnsupported(indexer.Syntax);
        var argument = LowerIndexArgument(indexer.Argument, target, prefix);
        var access = $"({target.Code})[{argument.Code}]";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            indexer.Type!,
            CudaEffectIr.Read,
            indexer.Syntax.GetLocation())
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

        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        string instanceCode;
        if (IsVariable(access.Instance))
        {
            if (IsMisaligned(access.Instance) &&
                OperandOrder.CanChange(
                    OperandOrder.Analyze(access.Instance),
                    OperandOrder.Analyze(access.Argument)) &&
                TryBindPackedPointerInlineArray(
                    access.Instance,
                    prefix,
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
            instanceCode = Materialize(LowerOperation(access.Instance), prefix).Code;
        }
        var lengthCode = length.ToString(CultureInfo.InvariantCulture);
        var indexCode = LowerInlineArrayIndex(access.Argument, lengthCode, prefix);
        var elementAccess =
            $"({instanceCode}).{plan.GetIdentifier(element.Symbol)}" +
            $"[csharp2cuda_inline_index({indexCode}, {lengthCode})]";
        plan.UsesInlineArrayIndex = true;
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            elementAccess,
            $"&({elementAccess})",
            access.Type!,
            CudaEffectIr.Read | CudaEffectIr.Trap,
            access.Syntax.GetLocation());
    }

    private static CudaPlaceIr InvalidInlineArrayPlace(IInlineArrayAccessOperation access) => new(
        [],
        "csharp2cuda_invalid",
        "nullptr",
        access.Type!,
        CudaEffectIr.None,
        access.Syntax.GetLocation());

    private string LowerInlineArrayIndex(
        IOperation argument,
        string lengthCode,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        while (argument is IConversionOperation conversion && plan.IsIndexType(conversion.Type))
            argument = conversion.Operand;
        if (argument is IUnaryOperation { OperatorKind: UnaryOperatorKind.Hat } fromEnd)
        {
            var value = Materialize(LowerOperation(fromEnd.Operand), prefix);
            return $"csharp2cuda_index_from_end({lengthCode}, {value.Code})";
        }
        return Materialize(LowerOperation(argument), prefix).Code;
    }

    private CudaPlaceIr LowerIndexerPlace(IPropertyReferenceOperation property)
    {
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(LowerOperation(property.Instance!), prefix);
        var index = Materialize(LowerOperation(property.Arguments[0].Value), prefix);
        var access = $"({target.Code})[{index.Code}]";
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            property.Type!,
            CudaEffectIr.Read,
            property.Syntax.GetLocation())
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
        if (TryGetInlineArray(element, out var array) && IsMisaligned(array))
            return LowerMisalignedElementPlace(element, array);

        CudaExpressionIr targetExpression;
        CudaExpressionIr indexExpression;
        if (element.ChildOperations.Count == 2)
        {
            targetExpression = LowerOperation(element.ChildOperations.First());
            indexExpression = LowerOperation(element.ChildOperations.Last());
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
                semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
                CudaEffectIr.None,
                element.Syntax.GetLocation());
        }
        var prefix = ImmutableArray.CreateBuilder<CudaStatementIr>();
        var target = Materialize(targetExpression, prefix);
        var index = Materialize(indexExpression, prefix);
        var access = $"({target.Code})[{index.Code}]";
        var elementType = element.Type ?? semanticModel.GetTypeInfo(element.Syntax).Type ??
            semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32);
        return new CudaPlaceIr(
            prefix.ToImmutable(),
            access,
            $"&({access})",
            elementType,
            CudaEffectIr.Read,
            element.Syntax.GetLocation());
    }

    private CudaValueIr Materialize(
        CudaExpressionIr expression,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        prefix.AddRange(expression.Prefix);
        return MaterializeValue(expression.Value, prefix);
    }

    private CudaValueIr MaterializeValue(
        CudaValueIr value,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var resolvedType = ResolveType(value.Type);
        if (resolvedType is not null && !SymbolEqualityComparer.Default.Equals(resolvedType, value.Type))
            value = value with { Type = resolvedType };
        if (value.Type is null || value.Type.SpecialType == SpecialType.System_Void)
            return value;
        if (value.Effects == CudaEffectIr.None ||
            (value.IsSimple && value.Effects == CudaEffectIr.Read))
        {
            return value;
        }
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, prefix);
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        PinEarlierOperands(earlier, operation, prefix);
        var slot = new OperandSlot(operation, Materialize(LowerOperation(operation), prefix));
        earlier.Add(slot);
        return slot;
    }

    // Evaluates the arguments in the order written, as C# does, and returns them in the order of the parameters.
    private OperandSlot[] AddArgumentsByParameter(
        ImmutableArray<IArgumentOperation> arguments,
        ImmutableArray<CudaStatementIr>.Builder prefix,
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
                AddOperand(earlier, argument.Value, prefix));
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

    private static IArgumentOperation[] OrderArgumentsBySource(
        ImmutableArray<IArgumentOperation> arguments,
        bool skipDefaultArguments = false)
    {
        if (arguments.IsEmpty)
            return [];
        IArgumentOperation[] ordered;
        if (!skipDefaultArguments)
        {
            ordered = new IArgumentOperation[arguments.Length];
            arguments.CopyTo(ordered);
        }
        else
        {
            var count = 0;
            foreach (var argument in arguments)
            {
                if (argument.ArgumentKind != ArgumentKind.DefaultValue)
                    count++;
            }
            if (count == 0)
                return [];
            ordered = new IArgumentOperation[count];
            var target = 0;
            foreach (var argument in arguments)
            {
                if (argument.ArgumentKind != ArgumentKind.DefaultValue)
                    ordered[target++] = argument;
            }
        }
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
        return ordered;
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

    private bool HasLaterWrite(IArgumentOperation[] arguments, int startIndex)
    {
        foreach (ref readonly var argument in arguments.AsSpan(startIndex))
        {
            if (OperandOrder.Analyze(argument.Value).Writes)
                return true;
        }
        return false;
    }

    private OperandSlot AddArgumentOperand(
        List<OperandSlot> earlier,
        IOperation operation,
        IParameterSymbol parameter,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        PinEarlierOperands(earlier, operation, prefix);
        RejectScopedAtomicRefArgument(operation, parameter);
        if (parameter.RefKind == RefKind.None)
            RejectReadOnlyArgument(operation, parameter);
        var slot = parameter.RefKind == RefKind.None
            ? new OperandSlot(operation, Materialize(LowerOperation(operation), prefix))
            : new OperandSlot(operation, LowerCallArgument(operation, parameter, prefix));
        earlier.Add(slot);
        return slot;
    }

    private void PinEarlierOperands(
        List<OperandSlot> earlier,
        IOperation next,
        ImmutableArray<CudaStatementIr>.Builder prefix,
        bool directOnly = false)
    {
        CudaOperandAccess? later = null;
        foreach (ref var slot in CollectionsMarshal.AsSpan(earlier))
        {
            var value = slot.Value;
            if (slot.FixedCode is not null ||
                value.Type is null ||
                value.Type.SpecialType == SpecialType.System_Void ||
                value.IsSimple && value.Effects == CudaEffectIr.None ||
                slot.Operation.ConstantValue.HasValue)
            {
                continue;
            }
            later ??= OperandOrder.Analyze(next);
            if (!later.Writes)
                return;
            if (!OperandOrder.CanChange(OperandOrder.Analyze(slot.Operation), later, directOnly))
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        var resolvedType = ResolveType(value.Type);
        if (resolvedType is not null &&
            !SymbolEqualityComparer.Default.Equals(resolvedType, value.Type))
        {
            value = value with { Type = resolvedType };
        }
        if (value.Type is null ||
            value.Type.SpecialType == SpecialType.System_Void ||
            value.IsSimple)
        {
            return value;
        }
        return DeclareTemporary(TemporaryTypeName(value.Type, value), value, prefix);
    }

    // What an assignment in this expression writes. A misaligned member is named as a member, never through a pointer.
    private string MaterializeTarget(
        CudaPlaceIr place,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (place.Packed is not { } packed)
            return $"*({MaterializeAddress(place, prefix).Code})";
        prefix.AddRange(place.Prefix);
        return PinnedPath(place, packed, prefix);
    }

    private CudaValueIr MaterializeAddress(
        CudaPlaceIr place,
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        RefuseMisaligned(place);
        prefix.AddRange(place.Prefix);
        var pointerType = semanticModel.Compilation.CreatePointerTypeSymbol(place.Type);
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
        ImmutableArray<CudaStatementIr>.Builder prefix)
    {
        if (packed.Container is not { } container)
            return place.AccessCode;
        if (container.Packed is { } outer)
            return $"({PinnedPath(container, outer, prefix)}){(packed.IsElement ? string.Empty : ".")}{packed.Name}";
        return $"({MaterializeAddress(container with { Prefix = [] }, prefix).Code})->{packed.Name}";
    }

    private static CudaValueIr ApplyConversion(CudaValueIr value, string? typeName) =>
        typeName is null
            ? value
            : value with
            {
                Code = $"(({typeName})({value.Code}))",
                IsSimple = false
            };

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

    private CudaViewMutability GetViewMutability(ISymbol symbol, ITypeSymbol? type)
    {
        if (!plan.IsArrayViewType(type))
            return CudaViewMutability.None;
        if (viewMutabilities.TryGetValue(symbol, out var mutability))
            return mutability;
        if (function.TryGetCapture(symbol, out var capture))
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
    private IFieldSymbol? FindParameterArrayField(IOperation target) => target switch
    {
        IParenthesizedOperation parenthesized => FindParameterArrayField(parenthesized.Operand),
        IConversionOperation { Conversion.IsIdentity: true } conversion => FindParameterArrayField(conversion.Operand),
        IFieldReferenceOperation field when plan.TryGetParameter(field.Field, out var arrayParameter) && arrayParameter.IsArray =>
            arrayParameter.Symbol,
        IFieldReferenceOperation { Instance: { } instance } => FindParameterArrayField(instance),
        IArrayElementReferenceOperation element => FindParameterArrayField(element.ArrayReference),
        IImplicitIndexerReferenceOperation { Instance: { } instance } => FindParameterArrayField(instance),
        IInlineArrayAccessOperation inlineArray => FindParameterArrayField(inlineArray.Instance),
        IPropertyReferenceOperation { Instance: { } instance } => FindParameterArrayField(instance),
        ISimpleAssignmentOperation { IsRef: true } assignment => FindParameterArrayField(assignment.Target),
        IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional =>
            FindParameterArrayField(conditional.WhenTrue) ?? FindParameterArrayField(whenFalse),
        _ => null
    };

    private void RejectWrite(CudaPlaceIr place, IOperation target)
    {
        if (target is ILocalReferenceOperation local &&
            (local.Local.RefKind == RefKind.RefReadOnly ||
             function.TryGetCapture(local.Local, out var localCapture) &&
             localCapture.IsReadOnly) ||
            target is IParameterReferenceOperation parameter &&
            (parameter.Parameter.RefKind == RefKind.In ||
             function.TryGetCapture(parameter.Parameter, out var parameterCapture) &&
             parameterCapture.IsReadOnly))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidReferenceEscape,
                target.Syntax.GetLocation(),
                target.Syntax.ToString()));
            return;
        }
        if (target is IFieldReferenceOperation parameterTarget &&
            plan.TryGetParameter(parameterTarget.Field, out _))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ConstantWrite,
                target.Syntax.GetLocation(),
                parameterTarget.Field.Name));
            return;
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


        if (target is IFieldReferenceOperation field &&
            plan.TryGetField(field.Field, out var fieldPlan) &&
            fieldPlan.InlineArrayLength > 0)
        {
            ReportUnsupported(target.Syntax);
            return;
        }

        if (place.ViewMutability != CudaViewMutability.ReadOnly && !IsReadOnlyPlace(target))
            return;
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ViewEscape,
            place.Location,
            place.AccessCode));
    }

    private static IEnumerable<IOperation> EnumerateOperationTree(IOperation operation)
    {
        yield return operation;
        foreach (var child in operation.ChildOperations)
        {
            foreach (var descendant in EnumerateOperationTree(child))
                yield return descendant;
        }
    }

    private static IConversionOperation? FindContextualConversionOperation(
        IOperation? root,
        ExpressionSyntax expression)
    {
        if (root is null)
            return null;
        return EnumerateOperationTree(root).OfType<IConversionOperation>()
            .FirstOrDefault(operation =>
            !operation.Conversion.IsIdentity &&
            operation.Operand is not (IObjectCreationOperation or IDefaultValueOperation) &&
            expression is not StackAllocArrayCreationExpressionSyntax &&
            operation.Syntax.RawKind == expression.RawKind &&
            operation.Syntax.SyntaxTree == expression.SyntaxTree &&
            operation.Syntax.Span == expression.Span);
    }

    private CudaEmptyStatementIr UnsupportedStatement(StatementSyntax syntax)
    {
        ReportUnsupported(syntax);
        return new CudaEmptyStatementIr(syntax.GetLocation());
    }

    private CudaExpressionIr UnsupportedExpression(IOperation operation)
    {
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.UnsupportedSyntax,
            operation.Syntax.GetLocation(),
            operation.Syntax.Kind().ToString()));
        return InvalidExpression(operation.Syntax.GetLocation());
    }

    private CudaExpressionIr ManagedAllocationExpression(IOperation operation)
    {
        if (operation is IDelegateCreationOperation)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.ClosureEscape,
                operation.Syntax.GetLocation(),
                operation.Syntax.ToString()));
            return InvalidExpression(operation.Syntax.GetLocation());
        }
        diagnostics.Add(Diagnostic.Create(
            CudaDiagnostics.ManagedAllocation,
            operation.Syntax.GetLocation(),
            operation.Syntax.Kind().ToString()));
        return InvalidExpression(operation.Syntax.GetLocation());
    }

    private CudaExpressionIr InvalidExpression(Location location) => ValueExpression(
        new CudaValueIr(
            "csharp2cuda_invalid",
            semanticModel.Compilation.GetSpecialType(SpecialType.System_Int32),
            CudaEffectIr.None,
            true,
            location));

    private void ReportUnsupported(SyntaxNode syntax) => diagnostics.Add(Diagnostic.Create(
        CudaDiagnostics.UnsupportedSyntax,
        syntax.GetLocation(),
        syntax.Kind().ToString()));

    private void ReportArgList(SyntaxNode syntax) => diagnostics.Add(Diagnostic.Create(
        CudaDiagnostics.UnsupportedSyntax,
        syntax.GetLocation(),
        "__arglist"));

    private string NewTemporaryName() => $"csharp2cuda_temp_{temporaryIndex++}";

    private void ValidateIntrinsicInvocation(
        IInvocationOperation invocation,
        IMethodSymbol targetMethod,
        CudaCallPlan call)
    {
        if (!plan.IsCudaType(targetMethod.ContainingType))
            return;

        if (string.Equals(targetMethod.Name, nameof(Cuda.SyncWarp), StringComparison.Ordinal) && invocation.Arguments.Length == 1)
        {
            ValidateWarpMask(invocation.Arguments[0].Value);
        }
        else if (string.Equals(targetMethod.Name, nameof(Cuda.ShuffleDownSync), StringComparison.Ordinal) &&
            invocation.Arguments.Length == 4)
        {
            ValidateWarpMask(invocation.Arguments[0].Value);
            ValidateWarpWidth(invocation.Arguments[3].Value);
        }

        if (call.Kind != CudaCallKind.DynamicSharedView)
            return;
        var elementType = targetMethod.TypeArguments[0];
        if (!CudaEmissionPlan.IsStorageElementType(elementType))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidStorageType,
                invocation.Syntax.GetLocation(),
                elementType.ToDisplayString(),
                nameof(Cuda.DynamicSharedView)));
            return;
        }

        var storageOperation = invocation.Arguments[0].Value;
        var storageSymbol = storageOperation switch
        {
            ILocalReferenceOperation local => (ISymbol)local.Local,
            IConversionOperation { Operand: ILocalReferenceOperation local } => local.Local,
            _ => null
        };
        var requiredAlignment = CudaEmissionPlan.GetNaturalAlignment(elementType);
        if (storageSymbol is null ||
            !plan.TryGetDynamicSharedStorage(storageSymbol, out var storage) ||
            storage.Alignment < requiredAlignment)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidAlignment,
                storageOperation.Syntax.GetLocation(),
                storageSymbol is not null &&
                    plan.TryGetDynamicSharedStorage(storageSymbol, out var candidate)
                    ? candidate.Alignment.ToString(CultureInfo.InvariantCulture)
                    : "unplanned",
                nameof(Cuda.DynamicSharedView)));
        }
    }

    private void ValidateWarpMask(IOperation operation)
    {
        if (!operation.ConstantValue.HasValue ||
            operation.ConstantValue.Value is not uint value || value == 0u)
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidWarpMask,
                operation.Syntax.GetLocation()));
        }
    }

    private void ValidateWarpWidth(IOperation operation)
    {
        if (!operation.ConstantValue.HasValue ||
            operation.ConstantValue.Value is not int value ||
            value is not (1 or 2 or 4 or 8 or 16 or 32))
        {
            diagnostics.Add(Diagnostic.Create(
                CudaDiagnostics.InvalidWarpWidth,
                operation.Syntax.GetLocation()));
        }
    }

    private bool TryPlanBinary(IBinaryOperation operation, out string? helper)
    {
        helper = null;
        if (operation.OperatorMethod is { } operatorMethod &&
            !plan.IsCudaInt32Type(operatorMethod.ContainingType) &&
            !plan.IsBuiltInNumericInterfaceOperator(operatorMethod, function))
        {
            return false;
        }

        var leftType = ResolveType(operation.LeftOperand.Type);
        var rightType = ResolveType(operation.RightOperand.Type);
        var result = EffectiveType(operation.Type);
        var left = EffectiveType(leftType);
        var right = EffectiveType(rightType);
        var hasPointer = leftType is IPointerTypeSymbol || rightType is IPointerTypeSymbol;
        if (hasPointer)
            return TryPlanPointerBinary(operation, leftType, rightType, out helper);

        if (operation.OperatorKind is BinaryOperatorKind.ConditionalAnd or
            BinaryOperatorKind.ConditionalOr)
        {
            return result == SpecialType.System_Boolean &&
                left == SpecialType.System_Boolean &&
                right == SpecialType.System_Boolean;
        }

        if (operation.OperatorKind is BinaryOperatorKind.Equals or
            BinaryOperatorKind.NotEquals or
            BinaryOperatorKind.LessThan or
            BinaryOperatorKind.LessThanOrEqual or
            BinaryOperatorKind.GreaterThan or
            BinaryOperatorKind.GreaterThanOrEqual)
        {
            return left == right &&
                (IsArithmetic(left) || left == SpecialType.System_Boolean);
        }

        var operationName = operation.OperatorKind switch
        {
            BinaryOperatorKind.Add => "add",
            BinaryOperatorKind.Subtract => "sub",
            BinaryOperatorKind.Multiply => "mul",
            BinaryOperatorKind.Divide => "div",
            BinaryOperatorKind.Remainder => "rem",
            BinaryOperatorKind.And => "and",
            BinaryOperatorKind.Or => "or",
            BinaryOperatorKind.ExclusiveOr => "xor",
            BinaryOperatorKind.LeftShift => "shl",
            BinaryOperatorKind.RightShift => "shr",
            BinaryOperatorKind.UnsignedRightShift => "ushr",
            _ => null
        };
        if (operationName is null)
            return false;

        var isDivision = operation.OperatorKind is BinaryOperatorKind.Divide or
            BinaryOperatorKind.Remainder;
        var isBitwise = operation.OperatorKind is BinaryOperatorKind.And or
            BinaryOperatorKind.Or or BinaryOperatorKind.ExclusiveOr;
        var isShift = operation.OperatorKind is BinaryOperatorKind.LeftShift or
            BinaryOperatorKind.RightShift or BinaryOperatorKind.UnsignedRightShift;
        helper = result switch
        {
            SpecialType.System_Int32 => $"csharp2cuda_i32_{operationName}",
            SpecialType.System_Int64 => $"csharp2cuda_i64_{operationName}",
            SpecialType.System_UInt32 when isDivision || isShift =>
                $"csharp2cuda_u32_{(string.Equals(operationName, "ushr", StringComparison.Ordinal) ? "shr" : operationName)}",
            SpecialType.System_UInt64 when isDivision || isShift =>
                $"csharp2cuda_u64_{(string.Equals(operationName, "ushr", StringComparison.Ordinal) ? "shr" : operationName)}",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Add =>
                "__fadd_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Subtract =>
                "__fsub_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Multiply =>
                "__fmul_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Divide =>
                "__fdiv_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Remainder =>
                "fmodf",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Add =>
                "__dadd_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Subtract =>
                "__dsub_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Multiply =>
                "__dmul_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Divide =>
                "__ddiv_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Remainder =>
                "fmod",
            _ => null
        };

        if (helper is not null)
            return true;
        if (result == SpecialType.System_Boolean)
            return isBitwise;
        if (result is SpecialType.System_UInt32 or SpecialType.System_UInt64)
            return !isDivision && !isShift;
        return false;
    }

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
        return operation.OperatorKind is BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual or
                BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual &&
            leftType is IPointerTypeSymbol &&
            rightType is IPointerTypeSymbol;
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
            return false;
        if (ResolveType(operation.Target.Type) is IPointerTypeSymbol)
        {
            helper = operation.OperatorKind switch
            {
                BinaryOperatorKind.Add => "csharp2cuda_pointer_add",
                BinaryOperatorKind.Subtract => "csharp2cuda_pointer_sub",
                _ => null
            };
            return helper is not null && IsPointerOffset(EffectiveType(operation.Value.Type));
        }
        var type = EffectiveType(operation.Target.Type);
        // C++ works these out as int; the assignment makes the bool again.
        if (type == SpecialType.System_Boolean)
        {
            return operation.OperatorKind is BinaryOperatorKind.And or BinaryOperatorKind.Or or
                BinaryOperatorKind.ExclusiveOr;
        }
        var name = operation.OperatorKind switch
        {
            BinaryOperatorKind.Add => "add",
            BinaryOperatorKind.Subtract => "sub",
            BinaryOperatorKind.Multiply => "mul",
            BinaryOperatorKind.Divide => "div",
            BinaryOperatorKind.Remainder => "rem",
            BinaryOperatorKind.And => "and",
            BinaryOperatorKind.Or => "or",
            BinaryOperatorKind.ExclusiveOr => "xor",
            BinaryOperatorKind.LeftShift => "shl",
            BinaryOperatorKind.RightShift => "shr",
            BinaryOperatorKind.UnsignedRightShift => "ushr",
            _ => null
        };
        if (name is null)
            return false;
        var isDivision = operation.OperatorKind is BinaryOperatorKind.Divide or
            BinaryOperatorKind.Remainder;
        var isShift = operation.OperatorKind is BinaryOperatorKind.LeftShift or
            BinaryOperatorKind.RightShift or BinaryOperatorKind.UnsignedRightShift;
        var valueType = EffectiveType(operation.Value.Type);
        if (type is SpecialType.System_SByte or SpecialType.System_Byte or
            SpecialType.System_Int16 or SpecialType.System_UInt16 or SpecialType.System_Char)
        {
            if (valueType is not (SpecialType.System_SByte or SpecialType.System_Byte or
                SpecialType.System_Int16 or SpecialType.System_UInt16 or
                SpecialType.System_Char or SpecialType.System_Int32))
            {
                return false;
            }
            helper = $"csharp2cuda_i32_{name}";
            return true;
        }
        helper = type switch
        {
            SpecialType.System_Int32 => $"csharp2cuda_i32_{name}",
            SpecialType.System_Int64 => $"csharp2cuda_i64_{name}",
            SpecialType.System_UInt32 when isDivision || isShift =>
                $"csharp2cuda_u32_{(string.Equals(name, "ushr", StringComparison.Ordinal) ? "shr" : name)}",
            SpecialType.System_UInt64 when isDivision || isShift =>
                $"csharp2cuda_u64_{(string.Equals(name, "ushr", StringComparison.Ordinal) ? "shr" : name)}",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Add =>
                "__fadd_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Subtract =>
                "__fsub_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Multiply =>
                "__fmul_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Divide =>
                "__fdiv_rn",
            SpecialType.System_Single when operation.OperatorKind == BinaryOperatorKind.Remainder =>
                "fmodf",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Add =>
                "__dadd_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Subtract =>
                "__dsub_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Multiply =>
                "__dmul_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Divide =>
                "__ddiv_rn",
            SpecialType.System_Double when operation.OperatorKind == BinaryOperatorKind.Remainder =>
                "fmod",
            _ => null
        };
        if (helper is not null)
            return true;
        if (type is SpecialType.System_UInt32 or SpecialType.System_UInt64)
            return !isDivision && !isShift;
        return false;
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
        helper = null;
        var type = EffectiveType(operation.Target.Type);
        var operationName = operation.Kind == OperationKind.Increment
            ? "increment"
            : "decrement";
        var position = operation.IsPostfix ? "post" : "pre";
        if (ResolveType(operation.Target.Type) is IPointerTypeSymbol)
        {
            helper = $"csharp2cuda_pointer_{position}_{operationName}";
            return true;
        }
        helper = type switch
        {
            SpecialType.System_SByte => $"csharp2cuda_i8_{position}_{operationName}",
            SpecialType.System_Int16 => $"csharp2cuda_i16_{position}_{operationName}",
            SpecialType.System_Int32 => $"csharp2cuda_i32_{position}_{operationName}",
            SpecialType.System_Int64 => $"csharp2cuda_i64_{position}_{operationName}",
            _ => null
        };
        return helper is not null || type is SpecialType.System_Byte or
            SpecialType.System_UInt16 or SpecialType.System_Char or
            SpecialType.System_UInt32 or
            SpecialType.System_UInt64 or SpecialType.System_Single or
            SpecialType.System_Double;
    }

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
            helper = target switch
            {
                SpecialType.System_SByte => "csharp2cuda_f64_to_i8",
                SpecialType.System_Byte => "csharp2cuda_f64_to_u8",
                SpecialType.System_Int16 => "csharp2cuda_f64_to_i16",
                SpecialType.System_UInt16 or SpecialType.System_Char =>
                    "csharp2cuda_f64_to_u16",
                SpecialType.System_Int32 => "csharp2cuda_f64_to_i32",
                SpecialType.System_UInt32 => "csharp2cuda_f64_to_u32",
                SpecialType.System_Int64 => "csharp2cuda_f64_to_i64",
                SpecialType.System_UInt64 => "csharp2cuda_f64_to_u64",
                _ => null
            };
            return helper is not null;
        }
        if (target == SpecialType.System_SByte && source != target)
        {
            helper = "csharp2cuda_i8_from_bits";
        }
        else if (target == SpecialType.System_Int16 && source != target)
        {
            helper = "csharp2cuda_i16_from_bits";
        }
        else if (target == SpecialType.System_Int32 &&
            source is SpecialType.System_UInt32 or SpecialType.System_Int64 or
                SpecialType.System_UInt64)
        {
            helper = "csharp2cuda_i32_from_bits";
        }
        else if (target == SpecialType.System_Int64 && source == SpecialType.System_UInt64)
        {
            helper = "csharp2cuda_i64_from_bits";
        }
        return true;
    }

    private SpecialType EffectiveType(ITypeSymbol? type)
    {
        type = ResolveType(type);
        return type is INamedTypeSymbol { TypeKind: TypeKind.Enum } enumeration
            ? enumeration.EnumUnderlyingType?.SpecialType ?? SpecialType.None
            : plan.IsCudaInt32Type(type)
                ? SpecialType.System_Int32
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

    private static string GetCompoundOperator(BinaryOperatorKind kind) =>
        GetBinaryOperator(kind) + "=";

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
            bool boolean => boolean ? "true" : "false",
            sbyte number => number.ToString(CultureInfo.InvariantCulture),
            byte number => number.ToString(CultureInfo.InvariantCulture),
            short number => number.ToString(CultureInfo.InvariantCulture),
            ushort number => number.ToString(CultureInfo.InvariantCulture),
            int number when number == int.MinValue => "(-2147483647 - 1)",
            int number => number.ToString(CultureInfo.InvariantCulture),
            uint number => number.ToString(CultureInfo.InvariantCulture) + "u",
            long number when number == long.MinValue => "(-9223372036854775807LL - 1LL)",
            long number => number.ToString(CultureInfo.InvariantCulture) + "LL",
            ulong number => number.ToString(CultureInfo.InvariantCulture) + "ull",
            float number => FormatFloating(number),
            double number => FormatFloating(number),
            char character => ((ushort)character).ToString(CultureInfo.InvariantCulture),
            _ when type?.TypeKind == TypeKind.Enum => Convert.ToInt64(value, CultureInfo.InvariantCulture)
                .ToString(CultureInfo.InvariantCulture),
            _ => throw new InvalidOperationException(
                $"Constant type '{value.GetType().FullName}' does not have a CUDA format.")
        };
    }

    private static string FormatFloating(float value)
    {
        var bits = BitConverter.SingleToUInt32Bits(value);
        if (!float.IsFinite(value) || bits == 0x80000000u)
            return $"__int_as_float(csharp2cuda_i32_from_bits(0x{bits:x8}u))";
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) && !text.Contains('E', StringComparison.Ordinal) && !text.Contains('e', StringComparison.Ordinal))
            text += ".0";
        return text + "f";
    }

    private static string FormatFloating(double value)
    {
        var bits = BitConverter.DoubleToUInt64Bits(value);
        if (!double.IsFinite(value) || bits == 0x8000000000000000ul)
        {
            return $"__longlong_as_double(csharp2cuda_i64_from_bits(0x{bits:x16}ull))";
        }
        var text = value.ToString("R", CultureInfo.InvariantCulture);
        if (!text.Contains('.', StringComparison.Ordinal) && !text.Contains('E', StringComparison.Ordinal) && !text.Contains('e', StringComparison.Ordinal))
            text += ".0";
        return text;
    }

    private static bool IsPointerIndirection(IOperation operation) =>
        CudaStorageAnalysis.IsPointerIndirection(operation);

    // True when the emitted C++ type of the expression is a pointer to const: a [CudaReadOnly] pointer
    // parameter, a local declared so, arithmetic on one, and a pointer loaded through one.
    // A pointer cast emits a cast to the plain type, so it ends the search.
    private bool IsReadOnlyPointerExpression(IOperation operation, bool throughCasts = false)
    {
        while (true)
        {
            if (operation is IParenthesizedOperation parenthesized)
                operation = parenthesized.Operand;
            else if (operation is IConversionOperation { Conversion.IsIdentity: true } conversion)
                operation = conversion.Operand;
            else if (throughCasts &&
                operation is IConversionOperation { Type: IPointerTypeSymbol, Operand.Type: IPointerTypeSymbol } cast)
                operation = cast.Operand;
            else
                break;
        }
        if (operation.Type is not IPointerTypeSymbol)
            return false;
        switch (operation)
        {
            case IAddressOfOperation address:
                return IsReadOnlyPlace(address.Reference, throughCasts);
            case IParameterReferenceOperation { Parameter: var parameter }:
                return plan.HasAttribute(parameter, CudaEmissionPlan.ReadOnlyAttributeName);
            case ILocalReferenceOperation { Local: var local }:
                return readOnlyPointerLocals.Contains(local);
            case IFieldReferenceOperation inlineField when IsInlineArrayBufferField(inlineField.Field):
                return (inlineField.Instance is null || !IsCastToMutableInlineArray(inlineField, inlineField.Instance)) &&
                    (IsReadOnlyPlace(inlineField, throughCasts) ||
                     CudaStorageAnalysis.IsConstInCuda(inlineField, function));
            case IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary:
                return IsReadOnlyPointerExpression(binary.LeftOperand, throughCasts) ||
                    IsReadOnlyPointerExpression(binary.RightOperand, throughCasts);
            case IIncrementOrDecrementOperation increment:
                return IsReadOnlyPointerExpression(increment.Target, throughCasts);
            case IAssignmentOperation assignment:
                return IsReadOnlyPointerExpression(assignment.Target, throughCasts);
            case ISwitchExpressionOperation selection:
                return selection.Arms.Any(arm => IsReadOnlyPointerExpression(arm.Value, throughCasts));
            case IConditionalOperation { WhenFalse: { } whenFalse } conditional:
                return IsReadOnlyPointerExpression(conditional.WhenTrue, throughCasts) ||
                    IsReadOnlyPointerExpression(whenFalse, throughCasts);
        }
        if (IsPointerIndirection(operation))
            return IsReadOnlyPointerExpression(operation.ChildOperations.First(), throughCasts);
        if (IsPointerElement(operation))
            return IsReadOnlyPointerExpression(operation.ChildOperations.First(), throughCasts);
        return false;
    }

    // True for an element, a target or a member of a target of a pointer to const.
    private bool IsReadOnlyPlace(IOperation operation, bool throughCasts = false) =>
        IsPointerIndirection(operation) || IsPointerElement(operation)
            ? IsReadOnlyPointerExpression(operation.ChildOperations.First(), throughCasts)
            : operation switch
            {
                IInlineArrayAccessOperation inlineArray => IsReadOnlyPlace(inlineArray.Instance, throughCasts),
                IFieldReferenceOperation { Instance: { } instance } field when IsPointerMemberAccess(field) =>
                    IsReadOnlyPointerExpression(
                        instance.Type is IPointerTypeSymbol ? instance : instance.ChildOperations.First(),
                        throughCasts),
                IFieldReferenceOperation { Instance: { } instance } => IsReadOnlyPlace(instance, throughCasts),
                _ => false
            };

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

    private CudaCallPlan? GetCallPlan(IMethodSymbol method) =>
        plan.GetCallPlan(plan.ResolveMethod(method, function));

    private ITypeSymbol? ResolveType(ITypeSymbol? type)
    {
        if (type is null)
            return null;
        if (resolvedTypes.TryGetValue(type, out var cached))
            return cached;
        var resolved = plan.SubstituteType(type, function);
        resolvedTypes[type] = resolved;
        return resolved;
    }

    private string FormatType(ITypeSymbol type, bool deepReadOnly, Location location)
    {
        var resolved = ResolveType(type)!;
        if (deepReadOnly)
        {
            if (formattedReadOnlyTypes is not null &&
                formattedReadOnlyTypes.TryGetValue(resolved, out var cachedReadOnly))
            {
                return cachedReadOnly;
            }
            var formattedReadOnly = plan.FormatType(resolved, true, location);
            if (IsCacheableTypeName(formattedReadOnly))
            {
                formattedReadOnlyTypes ??= new Dictionary<ITypeSymbol, string>(SymbolEqualityComparer.Default);
                formattedReadOnlyTypes[resolved] = formattedReadOnly;
            }
            return formattedReadOnly;
        }
        if (formattedTypes.TryGetValue(resolved, out var cached))
            return cached;
        var formatted = plan.FormatType(resolved, false, location);
        if (IsCacheableTypeName(formatted))
            formattedTypes[resolved] = formatted;
        return formatted;
    }

    private static bool IsCacheableTypeName(string formatted) =>
        !formatted.Contains("csharp2cuda_unsupported_type", StringComparison.Ordinal) &&
        !formatted.Contains("csharp2cuda_invalid", StringComparison.Ordinal);
}
