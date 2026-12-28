using System.Collections.Frozen;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA;

// The CUDA holds the values of the initializer of a [CudaConstant] array, so every use of the array has to be one that
// surely only reads it. A use is followed through locals, parameters, fields, properties and return values in all source
// of the compilation; whatever is not known to read at the end is returned as a change.
// A holder is an expression that leads to the array: the array, a view or a pointer. A place is one of its elements.
internal sealed class CudaConstantArrayUses
{
    // The .NET methods of System.Array and System.MemoryExtensions that only read the array or a view of it.
    private static readonly FrozenSet<string> ArrayReaders = new[]
    {
        "AsReadOnly", "BinarySearch", "Clone", "ConvertAll", "Equals", "Exists", "Find", "FindAll", "FindIndex",
        "FindLast", "FindLastIndex", "ForEach", "GetEnumerator", "GetLength", "GetLongLength", "GetLowerBound",
        "GetUpperBound", "GetValue", "IndexOf", "LastIndexOf", "TrueForAll"
    }.ToFrozenSet(StringComparer.Ordinal);

    private static readonly FrozenSet<string> MemoryExtensionsReaders = new[]
    {
        "AsMemory", "AsSpan", "BinarySearch", "CommonPrefixLength", "Contains", "ContainsAny", "ContainsAnyExcept",
        "ContainsAnyExceptInRange", "ContainsAnyInRange", "Count", "EndsWith", "IndexOf", "IndexOfAny",
        "IndexOfAnyExcept", "IndexOfAnyExceptInRange", "IndexOfAnyInRange", "LastIndexOf", "LastIndexOfAny",
        "LastIndexOfAnyExcept", "LastIndexOfAnyExceptInRange", "LastIndexOfAnyInRange", "SequenceCompareTo",
        "SequenceEqual", "StartsWith"
    }.ToFrozenSet(StringComparer.Ordinal);

    // These read what they are called on, or their first argument, and write what they copy it to.
    private static readonly FrozenSet<string> CopiesFromSource = new[] { "BlockCopy", "ConstrainedCopy", "Copy", "CopyTo", "TryCopyTo" }
        .ToFrozenSet(StringComparer.Ordinal);

    // The compiler calls these members without their name in the source, so their callers cannot be followed.
    private static readonly FrozenSet<string> CalledByPattern = new[]
    {
        "Current", "GetAsyncEnumerator", "GetAwaiter", "GetEnumerator", "GetPinnableReference", "GetResult", "Slice",
        // A query expression.
        "Cast", "GroupBy", "GroupJoin", "Join", "OrderBy", "OrderByDescending", "Select", "SelectMany", "ThenBy",
        "ThenByDescending", "Where"
    }.ToFrozenSet(StringComparer.Ordinal);

    private readonly CudaSourceNames source;
    private readonly IFieldSymbol table;
    private readonly HashSet<(ISymbol Symbol, bool IsPlace)> followed = [];
    private readonly Queue<(ISymbol Symbol, bool IsPlace)> pending = new();
    private readonly List<SyntaxNode> changes = [];

    private CudaConstantArrayUses(CudaSourceNames source, IFieldSymbol table)
    {
        this.source = source;
        this.table = table;
    }

    // The places where the array is changed, or given to something that may change it.
    public static List<SyntaxNode> FindChanges(CudaSourceNames source, IFieldSymbol table)
    {
        var uses = new CudaConstantArrayUses(source, table);
        uses.Follow(table, isPlace: false);
        while (uses.pending.TryDequeue(out var next))
            uses.VisitReferences(next.Symbol, next.IsPlace);
        return uses.changes;
    }

    private void Follow(ISymbol symbol, bool isPlace)
    {
        var item = (symbol.OriginalDefinition, isPlace);
        if (followed.Add(item))
            pending.Enqueue(item);
    }

    private void VisitReferences(ISymbol symbol, bool isPlace)
    {
        if (symbol is not (ILocalSymbol or IParameterSymbol))
        {
            foreach (ref readonly var name in source.NamedSpan(symbol.Name))
                VisitReference(name, symbol, isPlace);
            return;
        }
        foreach (var root in DeclaringMembers(symbol))
        {
            foreach (ref readonly var name in source.NamedIn(symbol.Name, root))
                VisitReference(name, symbol, isPlace);
        }
    }

    private void VisitReference(SimpleNameSyntax name, ISymbol symbol, bool isPlace)
    {
        var model = source.GetModel(name.SyntaxTree);
        var referenced = model.GetSymbolInfo(name).Symbol;
        if (referenced is IMethodSymbol { ReducedFrom: { } reducedFrom })
            referenced = reducedFrom;
        if (!SymbolEqualityComparer.Default.Equals(referenced?.OriginalDefinition, symbol) || IsOnlyNamed(name, model))
            return;
        var expression = name.Parent is MemberAccessExpressionSyntax access && access.Name == name ||
            name.Parent is MemberBindingExpressionSyntax
                ? (ExpressionSyntax)name.Parent
                : name;
        if (symbol is not IMethodSymbol)
            Visit(expression, isPlace, model);
        else if (expression.Parent is InvocationExpressionSyntax call && call.Expression == expression)
            Visit(call, isPlace, model);
        else
            changes.Add(expression);
    }

    // Where a local or a parameter can be used: its member, all top-level statements, or all parts of a type.
    private static IEnumerable<SyntaxNode> DeclaringMembers(ISymbol symbol)
    {
        var declarations = symbol.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()).ToList();
        if (symbol.ContainingSymbol is IMethodSymbol { PartialImplementationPart: { } implementation })
        {
            declarations.AddRange(implementation.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()));
        }
        return declarations
            .Select(static node => node.AncestorsAndSelf().OfType<MemberDeclarationSyntax>().First())
            .SelectMany(member => member switch
            {
                GlobalStatementSyntax => [member.SyntaxTree.GetRoot()],
                TypeDeclarationSyntax => symbol.ContainingType.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()),
                _ => [member]
            })
            .Distinct();
    }

    private static bool IsOnlyNamed(SyntaxNode name, SemanticModel model) =>
        name.Ancestors().Any(node => node is AttributeSyntax ||
            node is InvocationExpressionSyntax { Expression: IdentifierNameSyntax { Identifier.ValueText: "nameof" } } &&
            model.GetConstantValue(node).HasValue);

    // Goes outward from a holder or a place until the use is known to read, to change, or to go on under another name.
    private void Visit(ExpressionSyntax expression, bool isPlace, SemanticModel model)
    {
        var current = expression;
        while (current is not null)
            current = isPlace ? VisitPlace(current, ref isPlace, model) : VisitHolder(current, ref isPlace, model);
    }

    private bool IsTable(ExpressionSyntax value) =>
        value is IdentifierNameSyntax or MemberAccessExpressionSyntax &&
        SymbolEqualityComparer.Default.Equals(source.GetModel(value.SyntaxTree).GetSymbolInfo(value).Symbol, table);

    private ExpressionSyntax? Changed(SyntaxNode node)
    {
        changes.Add(node);
        return null;
    }

    // An element that is used as a value is a copy.
    private ExpressionSyntax? VisitPlace(ExpressionSyntax place, ref bool isPlace, SemanticModel model)
    {
        switch (place.Parent)
        {
            case ParenthesizedExpressionSyntax parenthesized:
                return parenthesized;
            case PostfixUnaryExpressionSyntax suppression when suppression.IsKind(SyntaxKind.SuppressNullableWarningExpression):
                return suppression;
            case RefExpressionSyntax reference:
                return VisitReference(reference, model);
            case AssignmentExpressionSyntax assignment when assignment.Left == place:
                return assignment.Right is RefExpressionSyntax ? null : Changed(place);
            case PrefixUnaryExpressionSyntax prefix when prefix.IsKind(SyntaxKind.AddressOfExpression):
                isPlace = false;
                return prefix;
            case PrefixUnaryExpressionSyntax prefix when prefix.Kind() is SyntaxKind.PreIncrementExpression or
                SyntaxKind.PreDecrementExpression:
            case PostfixUnaryExpressionSyntax postfix when postfix.Kind() is SyntaxKind.PostIncrementExpression or
                SyntaxKind.PostDecrementExpression:
                return Changed(place);
            case ArgumentSyntax { Parent: TupleExpressionSyntax tuple }:
                return IsDeconstructionTarget(tuple) ? Changed(place) : null;
            case ArgumentSyntax argument:
                return model.GetOperation(argument) is IArgumentOperation { Parameter: { } parameter }
                    ? VisitArgument(place, parameter, ref isPlace)
                    : argument.RefKindKeyword.IsKind(SyntaxKind.None) ? null : Changed(place);
            case MemberAccessExpressionSyntax access when access.Expression == place &&
                model.GetSymbolInfo(access).Symbol is IMethodSymbol { ReducedFrom: not null } method &&
                method.GetConstructedReducedFrom() is { } extension:
                return VisitArgument(place, extension.Parameters[0], ref isPlace);
            case BinaryExpressionSyntax or PrefixUnaryExpressionSyntax
                when model.GetSymbolInfo(place.Parent).Symbol is IMethodSymbol { MethodKind: MethodKind.UserDefinedOperator } operation:
                return VisitArgument(place, OperandParameter(operation, place), ref isPlace);
            default:
                return null;
        }
    }

    // ref element: a ref local, a ref assignment, a ref return or a branch of a ref conditional.
    private ExpressionSyntax? VisitReference(RefExpressionSyntax reference, SemanticModel model)
    {
        switch (reference.Parent)
        {
            case ConditionalExpressionSyntax conditional:
                return conditional;
            case EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax declarator }
                when model.GetDeclaredSymbol(declarator) is ILocalSymbol local:
                Follow(local, isPlace: true);
                return null;
            case AssignmentExpressionSyntax assignment
                when model.GetSymbolInfo(assignment.Left).Symbol is { } assigned &&
                    assigned is ILocalSymbol or IParameterSymbol:
                Follow(assigned, isPlace: true);
                return assignment;
            case ReturnStatementSyntax or ArrowExpressionClauseSyntax:
                VisitReturn(reference, isPlace: true, model);
                return null;
            default:
                return Changed(reference);
        }
    }

    private ExpressionSyntax? VisitHolder(ExpressionSyntax holder, ref bool isPlace, SemanticModel model)
    {
        var conversion = model.GetConversion(holder);
        if (conversion is { IsUserDefined: true, MethodSymbol: { } converter } && !IsView(converter.ContainingType))
            return VisitArgument(holder, converter.Parameters[0], ref isPlace);
        switch (holder.Parent)
        {
            case AssignmentExpressionSyntax assignment:
                return VisitAssignment(holder, assignment, ref isPlace, model);
            case EqualsValueClauseSyntax { Parent: VariableDeclaratorSyntax declarator }
                when model.GetDeclaredSymbol(declarator) is { } declared:
                return Store(declared, holder);
            case EqualsValueClauseSyntax { Parent: PropertyDeclarationSyntax declaration }
                when model.GetDeclaredSymbol(declaration) is { } property:
                return Store(property, holder);
            case ArgumentSyntax argument when model.GetOperation(argument) is IArgumentOperation { Parameter: { } parameter }:
                return VisitArgument(holder, parameter, ref isPlace);
            case FromClauseSyntax or JoinClauseSyntax:
                return VisitQuery(holder, model);
            case ForEachStatementSyntax loop when loop.Expression == holder:
                if (loop.Type is RefTypeSyntax && model.GetDeclaredSymbol(loop) is { } variable)
                    Follow(variable, isPlace: true);
                return null;
            case InterpolationSyntax { Parent: InterpolatedStringExpressionSyntax text }:
                return model.GetTypeInfo(text).ConvertedType?.SpecialType == SpecialType.System_String ? null : Changed(holder);
            case ReturnStatementSyntax or ArrowExpressionClauseSyntax or YieldStatementSyntax:
                VisitReturn(holder, isPlace: false, model);
                return null;
            case AnonymousFunctionExpressionSyntax lambda:
                return model.GetSymbolInfo(lambda).Symbol is IMethodSymbol function && IsReadOnlyType(function.ReturnType)
                    ? null
                    : Changed(holder);
            case ExpressionStatementSyntax or LockStatementSyntax or SpreadElementSyntax:
                return null;
            default:
                return VisitOperator(holder, ref isPlace, model);
        }
    }

    // The holder is an operand: the result can lead to the array again.
    private ExpressionSyntax? VisitOperator(ExpressionSyntax holder, ref bool isPlace, SemanticModel model)
    {
        switch (holder.Parent)
        {
            case ParenthesizedExpressionSyntax or CheckedExpressionSyntax or SwitchExpressionSyntax:
                return holder.Parent is SwitchExpressionSyntax choice && choice.GoverningExpression == holder
                    ? VisitPatterns(choice.Arms.Select(static arm => arm.Pattern), choice, model)
                    : (ExpressionSyntax)holder.Parent;
            case SwitchExpressionArmSyntax { Parent: SwitchExpressionSyntax arm }:
                return arm;
            case CastExpressionSyntax cast
                when model.GetTypeInfo(holder).Type is IPointerTypeSymbol && model.GetTypeInfo(cast).Type is not IPointerTypeSymbol:
                // Arithmetic on the address as a number is not followed.
                return Changed(holder);
            case CastExpressionSyntax cast:
                return model.GetSymbolInfo(cast).Symbol is IMethodSymbol castOperator && !IsView(castOperator.ContainingType)
                    ? VisitArgument(holder, castOperator.Parameters[0], ref isPlace)
                    : cast;
            case ConditionalExpressionSyntax conditional:
                return conditional;
            case IsPatternExpressionSyntax test:
                return VisitPatterns([test.Pattern], test, model);
            case SwitchStatementSyntax statement:
                VisitPatterns(
                    statement.Sections.SelectMany(static section => section.Labels)
                        .OfType<CasePatternSwitchLabelSyntax>()
                        .Select(static label => label.Pattern),
                    holder,
                    model);
                return null;
            case BinaryExpressionSyntax binary:
                return VisitBinary(holder, binary, ref isPlace, model);
            case ElementAccessExpressionSyntax element when element.Expression == holder:
                return VisitElement(holder, element, element.ArgumentList, ref isPlace, model);
            case ConditionalAccessExpressionSyntax access when access.Expression == holder:
                return VisitBinding(holder, access, ref isPlace, model);
            case PrefixUnaryExpressionSyntax prefix when prefix.IsKind(SyntaxKind.PointerIndirectionExpression):
                isPlace = true;
                return prefix;
            case PrefixUnaryExpressionSyntax or PostfixUnaryExpressionSyntax
                when model.GetTypeInfo(holder).Type is IPointerTypeSymbol &&
                    !holder.Parent.IsKind(SyntaxKind.AddressOfExpression):
                return (ExpressionSyntax)holder.Parent;
            case PostfixUnaryExpressionSyntax suppression when suppression.IsKind(SyntaxKind.SuppressNullableWarningExpression):
                return suppression;
            case MemberAccessExpressionSyntax access when access.Expression == holder:
                return VisitMember(holder, access, ref isPlace, model);
            default:
                return Changed(holder);
        }
    }

    private ExpressionSyntax? Store(ISymbol target, SyntaxNode value)
    {
        var type = target switch
        {
            ILocalSymbol local => local.Type,
            IFieldSymbol field => field.Type,
            IPropertySymbol property => property.Type,
            IParameterSymbol parameter => parameter.Type,
            _ => null
        };
        // Through a ref or out name the array reaches a variable that is not followed, as through a setter.
        var goesOn = target switch
        {
            ILocalSymbol local => local.RefKind == RefKind.None,
            IParameterSymbol parameter => parameter.RefKind == RefKind.None,
            IPropertySymbol property => IsInSource(property) && IsAutoProperty(property) && !IsVisibleOutside(property) &&
                !property.IsVirtual && !property.IsOverride && property.ContainingType.AllInterfaces.IsEmpty,
            IFieldSymbol field => IsInSource(field) && !IsVisibleOutside(field),
            _ => false
        };
        if (type is null || !goesOn && !IsReadOnlyType(type))
            return Changed(value);
        if (goesOn || IsInSource(target) && target is IFieldSymbol or IPropertySymbol)
            Follow(target, isPlace: false);
        return null;
    }

    private static bool IsAutoProperty(IPropertySymbol property) =>
        property.DeclaringSyntaxReferences.All(static item => item.GetSyntax() is PropertyDeclarationSyntax
        {
            AccessorList: { } list
        } && list.Accessors.All(static accessor => accessor.Body is null && accessor.ExpressionBody is null));

    private ExpressionSyntax? VisitAssignment(
        ExpressionSyntax holder,
        AssignmentExpressionSyntax assignment,
        ref bool isPlace,
        SemanticModel model)
    {
        var target = model.GetSymbolInfo(assignment.Left).Symbol;
        if (assignment.Left == holder)
        {
            // Another array for the table itself changes it. A second name can move on, and a pointer that moves stays one.
            if (SymbolEqualityComparer.Default.Equals(target?.OriginalDefinition, table))
                return Changed(holder);
            return !assignment.IsKind(SyntaxKind.SimpleAssignmentExpression) &&
                model.GetTypeInfo(assignment).Type is IPointerTypeSymbol
                    ? assignment
                    : null;
        }
        if (assignment.Kind() is not (SyntaxKind.SimpleAssignmentExpression or SyntaxKind.CoalesceAssignmentExpression))
        {
            return model.GetSymbolInfo(assignment).Symbol is IMethodSymbol { MethodKind: MethodKind.UserDefinedOperator } operation &&
                operation.ContainingType.SpecialType != SpecialType.System_String
                    ? Changed(holder)
                    : null;
        }
        if (target is not IDiscardSymbol)
        {
            var type = model.GetTypeInfo(assignment.Left).Type;
            if (target is ILocalSymbol or IParameterSymbol or IFieldSymbol or IPropertySymbol { IsIndexer: false })
                Store(target, holder);
            else if (type is null || !IsReadOnlyType(type))
                return Changed(holder);
        }
        return assignment;
    }

    // from x in array: the query calls a method with the array.
    private ExpressionSyntax? VisitQuery(ExpressionSyntax holder, SemanticModel model)
    {
        var operation = model.GetOperation(holder)?.Parent;
        while (operation is IConversionOperation)
            operation = operation.Parent;
        return operation is IArgumentOperation { Parameter: { } parameter } &&
            parameter.ContainingSymbol.DeclaringSyntaxReferences.Length == 0 &&
            IsReadOnlyType(parameter.Type)
                ? null
                : Changed(holder);
    }

    private ExpressionSyntax? VisitBinary(
        ExpressionSyntax holder,
        BinaryExpressionSyntax binary,
        ref bool isPlace,
        SemanticModel model)
    {
        if (binary.Kind() is SyntaxKind.AsExpression or SyntaxKind.CoalesceExpression)
            return binary;
        if (model.GetSymbolInfo(binary).Symbol is IMethodSymbol { MethodKind: MethodKind.UserDefinedOperator } operation &&
            !IsView(operation.ContainingType) && operation.ContainingType.SpecialType != SpecialType.System_String)
        {
            return VisitArgument(holder, OperandParameter(operation, holder), ref isPlace);
        }
        return model.GetTypeInfo(binary).Type is IPointerTypeSymbol ? binary : null;
    }

    private static IParameterSymbol OperandParameter(IMethodSymbol operation, ExpressionSyntax operand) =>
        operation.Parameters[operand.Parent is BinaryExpressionSyntax binary && binary.Right == operand ? 1 : 0];

    // A range of an array is a copy, a range of a view is the same memory.
    private static ExpressionSyntax? VisitElement(
        ExpressionSyntax holder,
        ExpressionSyntax element,
        BracketedArgumentListSyntax arguments,
        ref bool isPlace,
        SemanticModel model)
    {
        foreach (var argument in arguments.Arguments)
        {
            if (IsSystemRange(model.GetTypeInfo(argument.Expression).Type))
                return model.GetTypeInfo(holder).Type is IArrayTypeSymbol ? null : element;
        }
        isPlace = true;
        return element;
    }

    // a?.M(), a?[i]: the member that is bound to the array is used on it; the rest of the chain follows from there.
    private ConditionalAccessExpressionSyntax? VisitBinding(
        ExpressionSyntax holder,
        ConditionalAccessExpressionSyntax access,
        ref bool isPlace,
        SemanticModel model)
    {
        var binding = access.WhenNotNull.DescendantNodesAndSelf()
            .First(static node => node is MemberBindingExpressionSyntax or ElementBindingExpressionSyntax);
        var next = binding is ElementBindingExpressionSyntax element
            ? VisitElement(holder, element, element.ArgumentList, ref isPlace, model)
            : VisitMember(holder, (MemberBindingExpressionSyntax)binding, ref isPlace, model);
        while (next is not null && next != access.WhenNotNull)
            next = isPlace ? VisitPlace(next, ref isPlace, model) : VisitHolder(next, ref isPlace, model);
        return next is null ? null : access;
    }

    private ExpressionSyntax? VisitMember(
        ExpressionSyntax holder,
        ExpressionSyntax access,
        ref bool isPlace,
        SemanticModel model)
    {
        var member = model.GetSymbolInfo(access).Symbol;
        if (member is IMethodSymbol { ReducedFrom: not null } reduced && reduced.GetConstructedReducedFrom() is { } extension)
        {
            return access.Parent is InvocationExpressionSyntax call
                ? VisitParameter(call, holder, extension.Parameters[0], ref isPlace)
                : Changed(holder);
        }
        if (member is null || member.DeclaringSyntaxReferences.Length != 0)
            return Changed(holder);
        if (member is IPropertySymbol property)
        {
            if (property.ReturnsByRef || property.ReturnsByRefReadonly)
            {
                isPlace = true;
                return access;
            }
            return property.Type is IPointerTypeSymbol or IArrayTypeSymbol ||
                property.Type.SpecialType == SpecialType.System_Object ||
                IsView(property.Type)
                    ? access
                    : null;
        }
        if (member is not IMethodSymbol method)
            return Changed(holder);
        if (!IsReadOnlyType(method.ContainingType) && !IsReader(method, parameter: null))
            return Changed(holder);
        return access.Parent is InvocationExpressionSyntax invocation
            ? VisitResult(invocation, method, ref isPlace)
            : null;
    }

    private ExpressionSyntax? VisitArgument(ExpressionSyntax value, IParameterSymbol parameter, ref bool isPlace) =>
        VisitParameter(value.Parent is ArgumentSyntax { Parent.Parent: ExpressionSyntax call } ? call : null, value, parameter, ref isPlace);

    // call is the expression whose value can lead to the argument again, if there is one.
    private ExpressionSyntax? VisitParameter(
        ExpressionSyntax? call,
        ExpressionSyntax value,
        IParameterSymbol parameter,
        ref bool isPlace)
    {
        if (isPlace && parameter.RefKind == RefKind.None)
            return null;
        if (parameter.ContainingSymbol is not IMethodSymbol method ||
            !isPlace && parameter.RefKind is RefKind.Ref or RefKind.Out && IsTable(value))
        {
            return Changed(value);
        }

        // The function is translated or of this class: what it does with the parameter decides.
        if (CanFollow(method))
        {
            Follow(parameter, isPlace);
            return null;
        }

        if (parameter.RefKind is RefKind.Ref or RefKind.Out)
            return Changed(value);
        // A T that happens to be a read-only type can be kept and given out again, as by a list.
        var takesOnlyToRead = IsReadOnlyType(parameter.Type) && parameter.OriginalDefinition.Type is not ITypeParameterSymbol ||
            IsReadOnlyParameter(parameter);
        if (!isPlace && !takesOnlyToRead && !IsReader(method, parameter))
            return Changed(value);
        // A reference that the method gives out through another parameter is not followed.
        if (method.Parameters.Any(static other => other.RefKind is RefKind.Ref or RefKind.Out &&
                other.Type.SpecialType is SpecialType.None or SpecialType.System_Object))
        {
            return Changed(value);
        }
        return call is null ? null : VisitResult(call, method, ref isPlace);
    }

    // The result of a method that is not followed, when it can lead to what the method was given.
    private static ExpressionSyntax? VisitResult(ExpressionSyntax call, IMethodSymbol method, ref bool isPlace)
    {
        if (method.ReturnsByRef || method.ReturnsByRefReadonly)
        {
            isPlace = true;
            return call;
        }
        var type = method.MethodKind == MethodKind.Constructor ? method.ContainingType : method.ReturnType;
        var containing = method.ContainingType;
        var same = type is IPointerTypeSymbol ||
            IsView(type) ||
            type.ContainingType is { } outer && IsView(outer) ||
            IsUnsafeOrMemoryMarshal(containing) &&
                !method.ReturnsVoid && type.SpecialType is SpecialType.None or SpecialType.System_Object ||
            method.Name is "AsEnumerable" or "AsQueryable" or "Cast" &&
                IsLinqEnumerableOrQueryable(containing);
        isPlace = false;
        return same ? call : null;
    }

    private void VisitReturn(ExpressionSyntax value, bool isPlace, SemanticModel model)
    {
        var declaration = value.Ancestors().FirstOrDefault(static node => node is LocalFunctionStatementSyntax or
            AnonymousFunctionExpressionSyntax or AccessorDeclarationSyntax or BaseMethodDeclarationSyntax or
            BasePropertyDeclarationSyntax);
        var function = declaration switch
        {
            null => null,
            AnonymousFunctionExpressionSyntax lambda => model.GetSymbolInfo(lambda).Symbol as IMethodSymbol,
            _ => model.GetDeclaredSymbol(declaration) switch
            {
                IPropertySymbol property => property.GetMethod,
                var symbol => symbol as IMethodSymbol
            }
        };
        if (function is null || value.Parent is YieldStatementSyntax)
        {
            changes.Add(value);
            return;
        }
        // An element returned by value is a copy.
        if (isPlace && value is not RefExpressionSyntax)
            return;

        ISymbol named = function.AssociatedSymbol as IPropertySymbol ?? (ISymbol)function;
        var givesOnlyReads = isPlace ? function.ReturnsByRefReadonly : IsReadOnlyType(function.ReturnType);
        var hasNamedCalls = function.MethodKind is MethodKind.Ordinary or MethodKind.LocalFunction or MethodKind.ReducedExtension ||
            named is IPropertySymbol { IsIndexer: false };
        var leaves = function.MethodKind != MethodKind.LocalFunction &&
            (!hasNamedCalls || IsVisibleOutside(named) || named.IsVirtual || named.IsOverride ||
             !named.ContainingType.AllInterfaces.IsEmpty || CalledByPattern.Contains(named.Name));
        if (!givesOnlyReads && (!hasNamedCalls || leaves))
            changes.Add(value);
        else if (hasNamedCalls)
            Follow(named, isPlace);
    }

    // is and switch: a name that a pattern gives to the array, or to a part of it, is followed.
    private ExpressionSyntax? VisitPatterns(IEnumerable<PatternSyntax> patterns, ExpressionSyntax at, SemanticModel model)
    {
        foreach (var node in patterns.SelectMany(static pattern => pattern.DescendantNodesAndSelf()))
        {
            if (node is PositionalPatternClauseSyntax)
                return Changed(at);
            if (node is SingleVariableDesignationSyntax designation &&
                model.GetDeclaredSymbol(designation) is ILocalSymbol { Type: var type } local &&
                (type is IArrayTypeSymbol or IPointerTypeSymbol || type.IsReferenceType || IsView(type)) &&
                !(designation.Parent is VarPatternSyntax or DeclarationPatternSyntax &&
                  designation.Parent.Parent is SlicePatternSyntax && type is IArrayTypeSymbol))
            {
                Follow(local, isPlace: false);
            }
        }
        // The value of a switch expression can be a name that a pattern gave; that name is followed.
        return null;
    }

    private bool CanFollow(IMethodSymbol method)
    {
        var definition = method.OriginalDefinition;
        if (definition.PartialImplementationPart is { } implementation)
            definition = implementation;
        return IsInSource(definition) && definition.DeclaringSyntaxReferences.Length != 0 &&
            !definition.IsExtern && !definition.IsAbstract && !definition.IsVirtual && !definition.IsOverride &&
            definition.MethodKind != MethodKind.DelegateInvoke &&
            !(definition.MethodKind == MethodKind.Constructor && definition.ContainingType.IsRecord) &&
            !HasExternalAttribute(definition);
    }

    private static bool HasExternalAttribute(IMethodSymbol method)
    {
        foreach (var attribute in method.GetAttributes())
        {
            if (attribute.AttributeClass is
                {
                    Arity: 0,
                    ContainingType: null,
                    Name: "CudaExternalAttribute" or "CudaExternalDeviceAttribute"
                } attributeClass &&
                IsNamespace(attributeClass.ContainingNamespace, "Supprocom", "CSharp2CUDA"))
            {
                return true;
            }
        }
        return false;
    }

    private static bool IsReadOnlyParameter(IParameterSymbol parameter)
    {
        foreach (var attribute in parameter.GetAttributes())
        {
            if (attribute.AttributeClass is
                {
                    Arity: 0,
                    ContainingType: null,
                    Name: "CudaReadOnlyAttribute"
                } attributeClass &&
                IsNamespace(attributeClass.ContainingNamespace, "Supprocom", "CSharp2CUDA"))
            {
                return true;
            }
        }
        return false;
    }

    // parameter is null when the method is called on the array or on a view of it.
    private static bool IsReader(IMethodSymbol method, IParameterSymbol? parameter)
    {
        if (method.DeclaringSyntaxReferences.Length != 0)
            return false;
        var type = method.ContainingType.OriginalDefinition;
        var name = method.MethodKind == MethodKind.Constructor ? null : method.Name;
        if (name is null)
            return IsView(type);
        // object.Equals(x, array) hands the array to x; array.Equals(x) does not.
        if (string.Equals(name, "Equals", StringComparison.Ordinal))
            return parameter is null;
        if (CopiesFromSource.Contains(name))
            return parameter is null || method.IsStatic && parameter.Ordinal == 0;
        if (!IsReaderMethod(type, name, out var takesAnyArgument))
            return false;
        // As another argument the array can reach code of the developer, such as an Equals or a comparer.
        return parameter is null || takesAnyArgument || method.IsStatic && parameter.Ordinal == 0;
    }

    private static bool IsReaderMethod(INamedTypeSymbol type, string name, out bool takesAnyArgument)
    {
        takesAnyArgument = false;
        if (type.ContainingType is { } outer)
        {
            return type is { Name: "Enumerator", Arity: 0 } &&
                outer is { Name: "Span" or "ReadOnlySpan", Arity: 1, ContainingType: null } &&
                IsNamespace(outer.ContainingNamespace, "System") &&
                string.Equals(name, "MoveNext", StringComparison.Ordinal);
        }
        if (IsNamespace(type.ContainingNamespace, "System"))
            return IsSystemReaderMethod(type, name, out takesAnyArgument);
        if (IsNamespace(type.ContainingNamespace, "System", "Collections", "Generic"))
        {
            return type.Arity == 1 && type.Name switch
            {
                "ICollection" => string.Equals(name, "Contains", StringComparison.Ordinal),
                "IList" => string.Equals(name, "IndexOf", StringComparison.Ordinal),
                _ => false
            };
        }
        if (IsNamespace(type.ContainingNamespace, "System", "Collections"))
            return type is { Name: "IList", Arity: 0 } && name is "Contains" or "IndexOf";
        return false;
    }

    private static bool IsSystemReaderMethod(INamedTypeSymbol type, string name, out bool takesAnyArgument)
    {
        takesAnyArgument = false;
        if (type.Arity == 0)
        {
            switch (type.Name)
            {
                case "Array":
                    return ArrayReaders.Contains(name);
                case "Buffer":
                    return name is "ByteLength" or "GetByte";
                case "Object":
                    takesAnyArgument = true;
                    return name is "GetHashCode" or "GetType" or "ReferenceEquals" or "ToString";
                case "String":
                    takesAnyArgument = true;
                    return name is "Concat" or "Join";
                case "Console":
                    takesAnyArgument = true;
                    return name is "Write" or "WriteLine";
                case "GC":
                    takesAnyArgument = true;
                    return string.Equals(name, "KeepAlive", StringComparison.Ordinal);
                case "ArgumentNullException":
                    takesAnyArgument = true;
                    return string.Equals(name, "ThrowIfNull", StringComparison.Ordinal);
                case "MemoryExtensions":
                    return MemoryExtensionsReaders.Contains(name);
                default:
                    return false;
            }
        }
        if (type.Arity == 1)
        {
            return type.Name switch
            {
                "Span" => name is "Equals" or "GetEnumerator" or "GetHashCode" or
                    "GetPinnableReference" or "Slice" or "ToArray" or "ToString",
                "Memory" => name is "Equals" or "GetHashCode" or "Slice" or "ToArray" or "ToString",
                "ArraySegment" => name is "Equals" or "GetEnumerator" or "GetHashCode" or "Slice" or "ToArray",
                _ => false
            };
        }
        return false;
    }

    private static bool IsReadOnlyType(ITypeSymbol type)
    {
        if (type.SpecialType is SpecialType.System_String or
            SpecialType.System_Collections_IEnumerable or
            SpecialType.System_Collections_Generic_IEnumerable_T or
            SpecialType.System_Collections_Generic_IReadOnlyCollection_T or
            SpecialType.System_Collections_Generic_IReadOnlyList_T)
        {
            return true;
        }
        if (type.OriginalDefinition is not INamedTypeSymbol { ContainingType: null } named)
            return false;
        if (IsNamespace(named.ContainingNamespace, "System"))
        {
            return named.Arity == 0 && string.Equals(named.Name, "String", StringComparison.Ordinal) ||
                named.Arity == 1 && named.Name is "ReadOnlySpan" or "ReadOnlyMemory";
        }
        if (IsNamespace(named.ContainingNamespace, "System", "Collections"))
        {
            return named.Arity == 0 &&
                named.Name is "IEnumerable" or "IStructuralComparable" or "IStructuralEquatable";
        }
        if (IsNamespace(named.ContainingNamespace, "System", "Collections", "Generic"))
        {
            return named.Arity == 1 &&
                named.Name is "IEnumerable" or "IReadOnlyCollection" or "IReadOnlyList";
        }
        return false;
    }

    private static bool IsView(ITypeSymbol type) =>
        type.OriginalDefinition is INamedTypeSymbol
        {
            Arity: 1,
            ContainingType: null,
            Name: "Span" or "ReadOnlySpan" or "Memory" or "ReadOnlyMemory" or "ArraySegment"
        } named &&
        IsNamespace(named.ContainingNamespace, "System");

    private static bool IsSystemRange(ITypeSymbol? type) =>
        type is INamedTypeSymbol { Name: "Range", Arity: 0, ContainingType: null } named &&
        IsNamespace(named.ContainingNamespace, "System");

    private static bool IsUnsafeOrMemoryMarshal(INamedTypeSymbol? type) =>
        type is { Arity: 0, ContainingType: null } &&
        (string.Equals(type.Name, "Unsafe", StringComparison.Ordinal) &&
            IsNamespace(type.ContainingNamespace, "System", "Runtime", "CompilerServices") ||
         string.Equals(type.Name, "MemoryMarshal", StringComparison.Ordinal) &&
            IsNamespace(type.ContainingNamespace, "System", "Runtime", "InteropServices"));

    private static bool IsLinqEnumerableOrQueryable(INamedTypeSymbol? type) =>
        type is { Arity: 0, ContainingType: null, Name: "Enumerable" or "Queryable" } &&
        IsNamespace(type.ContainingNamespace, "System", "Linq");

    private static bool IsNamespace(INamespaceSymbol? ns, string name) =>
        ns is { IsGlobalNamespace: false } &&
        string.Equals(ns.Name, name, StringComparison.Ordinal) &&
        ns.ContainingNamespace is { IsGlobalNamespace: true };

    private static bool IsNamespace(INamespaceSymbol? ns, string first, string second) =>
        ns is { IsGlobalNamespace: false } &&
        string.Equals(ns.Name, second, StringComparison.Ordinal) &&
        IsNamespace(ns.ContainingNamespace, first);

    private static bool IsNamespace(INamespaceSymbol? ns, string first, string second, string third) =>
        ns is { IsGlobalNamespace: false } &&
        string.Equals(ns.Name, third, StringComparison.Ordinal) &&
        IsNamespace(ns.ContainingNamespace, first, second);

    // A referenced project has source too, but it is another assembly.
    private bool IsInSource(ISymbol symbol) =>
        SymbolEqualityComparer.Default.Equals(symbol.ContainingAssembly, source.Compilation.Assembly);

    // Code of another assembly can name the symbol.
    private bool IsVisibleOutside(ISymbol symbol)
    {
        for (var current = symbol; current is not null; current = current.ContainingType)
        {
            if (current.DeclaredAccessibility == Accessibility.Private ||
                current.DeclaredAccessibility is Accessibility.Internal or Accessibility.ProtectedAndInternal &&
                !source.HasFriendAssemblies)
            {
                return false;
            }
        }
        return true;
    }

    private static bool IsDeconstructionTarget(ExpressionSyntax tuple)
    {
        while (tuple.Parent is ArgumentSyntax { Parent: TupleExpressionSyntax outer })
            tuple = outer;
        return tuple.Parent is AssignmentExpressionSyntax assignment && assignment.Left == tuple;
    }
}
