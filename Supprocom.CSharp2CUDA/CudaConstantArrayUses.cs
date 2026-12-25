using System.Collections.Frozen;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA;

// The CUDA holds the values of the initializer of a [CudaConstant] array, so every use of the array has to be one that
// surely only reads it. A use is followed through locals, parameters, fields, properties and return values of the class
// and of the translated functions; whatever is not known to read at the end is returned as a change.
// A holder is an expression that leads to the array: the array, a view or a pointer. A place is one of its elements.
internal sealed class CudaConstantArrayUses
{
    private static readonly FrozenSet<string> ReadOnlyTypes = new[]
    {
        "System.ReadOnlySpan<T>",
        "System.ReadOnlyMemory<T>",
        "System.Collections.IEnumerable",
        "System.Collections.Generic.IEnumerable<T>",
        "System.Collections.Generic.IReadOnlyCollection<T>",
        "System.Collections.Generic.IReadOnlyList<T>",
        "System.Collections.IStructuralComparable",
        "System.Collections.IStructuralEquatable",
        "string"
    }.ToFrozenSet(StringComparer.Ordinal);

    private static readonly FrozenSet<string> ViewTypes = new[]
    {
        "System.Span<T>",
        "System.ReadOnlySpan<T>",
        "System.Memory<T>",
        "System.ReadOnlyMemory<T>",
        "System.ArraySegment<T>"
    }.ToFrozenSet(StringComparer.Ordinal);

    // The .NET methods that take the array, or a writable view of it, and only read it.
    private static readonly FrozenDictionary<string, FrozenSet<string>> Readers = new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["System.Array"] = "AsReadOnly BinarySearch ConvertAll Exists Find FindAll FindIndex FindLast FindLastIndex ForEach " +
            "Equals GetEnumerator GetLength GetLongLength GetLowerBound GetUpperBound GetValue IndexOf LastIndexOf TrueForAll Clone",
        ["System.Buffer"] = "ByteLength GetByte",
        ["object"] = "GetHashCode GetType ReferenceEquals ToString",
        ["string"] = "Concat Join",
        ["System.Console"] = "Write WriteLine",
        ["System.GC"] = "KeepAlive",
        ["System.ArgumentNullException"] = "ThrowIfNull",
        ["System.MemoryExtensions"] = "AsMemory AsSpan BinarySearch CommonPrefixLength Contains ContainsAny ContainsAnyExcept " +
            "ContainsAnyExceptInRange ContainsAnyInRange Count EndsWith IndexOf IndexOfAny IndexOfAnyExcept IndexOfAnyExceptInRange " +
            "IndexOfAnyInRange LastIndexOf LastIndexOfAny LastIndexOfAnyExcept LastIndexOfAnyExceptInRange LastIndexOfAnyInRange " +
            "SequenceCompareTo SequenceEqual StartsWith",
        ["System.Span<T>"] = "Equals GetEnumerator GetHashCode GetPinnableReference Slice ToArray ToString",
        ["System.Span<T>.Enumerator"] = "MoveNext",
        ["System.ReadOnlySpan<T>.Enumerator"] = "MoveNext",
        ["System.Memory<T>"] = "Equals GetHashCode Slice ToArray ToString",
        ["System.ArraySegment<T>"] = "Equals GetEnumerator GetHashCode Slice ToArray",
        ["System.Collections.Generic.ICollection<T>"] = "Contains",
        ["System.Collections.Generic.IList<T>"] = "IndexOf",
        ["System.Collections.ICollection"] = "",
        ["System.Collections.IList"] = "Contains IndexOf"
    }.ToFrozenDictionary(
        static pair => pair.Key,
        static pair => pair.Value.Split(' ', StringSplitOptions.RemoveEmptyEntries).ToFrozenSet(StringComparer.Ordinal),
        StringComparer.Ordinal);

    // These only print, compare or keep alive what they are given.
    private static readonly FrozenSet<string> TakesAnyArgument = new[]
    {
        "object", "string", "System.ArgumentNullException", "System.Console", "System.GC"
    }.ToFrozenSet(StringComparer.Ordinal);

    // These read what they are called on, or their first argument, and write what they copy it to.
    private static readonly FrozenSet<string> CopiesFromSource = new[] { "BlockCopy", "ConstrainedCopy", "Copy", "CopyTo", "TryCopyTo" }
        .ToFrozenSet(StringComparer.Ordinal);

    // The compiler calls these members without their name in the source, so their callers cannot be followed.
    private static readonly FrozenSet<string> CalledByPattern = new[]
    {
        "Current", "GetAsyncEnumerator", "GetAwaiter", "GetEnumerator", "GetPinnableReference", "GetResult", "Slice"
    }.ToFrozenSet(StringComparer.Ordinal);

    private readonly CSharpCompilation compilation;
    private readonly IFieldSymbol table;
    private readonly HashSet<IMethodSymbol> translated;
    private readonly List<SyntaxNode> roots;
    private readonly HashSet<(ISymbol Symbol, bool IsPlace)> followed = [];
    private readonly Queue<(ISymbol Symbol, bool IsPlace)> pending = new();
    private readonly List<SyntaxNode> changes = [];

    private CudaConstantArrayUses(CSharpCompilation compilation, IFieldSymbol table, IReadOnlyCollection<CudaFunctionPlan> functions)
    {
        this.compilation = compilation;
        this.table = table;
        translated = functions.Where(static function => !function.IsExternal)
            .Select(static function => function.DefinitionSymbol)
            .ToHashSet<IMethodSymbol>(SymbolEqualityComparer.Default);
        var declarations = table.ContainingType.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()).ToList();
        declarations.AddRange(functions
            .Where(function => !function.IsExternal && !IsInClass(function.DefinitionSymbol))
            .Select(static function => function.Syntax.Node)
            .Where(node => !declarations.Exists(declaration => declaration.Contains(node))));
        roots = declarations;
    }

    // The places where the array is changed, or given to something that may change it.
    public static List<SyntaxNode> FindChanges(
        CSharpCompilation compilation,
        IFieldSymbol table,
        IReadOnlyCollection<CudaFunctionPlan> functions)
    {
        var uses = new CudaConstantArrayUses(compilation, table, functions);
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
        foreach (var root in ReferenceRoots(symbol))
        {
            var model = compilation.GetSemanticModel(root.SyntaxTree);
            foreach (var name in root.DescendantNodes().OfType<SimpleNameSyntax>())
            {
                if (!string.Equals(name.Identifier.ValueText, symbol.Name, StringComparison.Ordinal))
                    continue;
                var referenced = model.GetSymbolInfo(name).Symbol;
                if (referenced is IMethodSymbol { ReducedFrom: { } reducedFrom })
                    referenced = reducedFrom;
                if (!SymbolEqualityComparer.Default.Equals(referenced?.OriginalDefinition, symbol) || IsOnlyNamed(name, model))
                    continue;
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
        }
    }

    // A local or a parameter is used only in its member; everything else in the class and the translated functions.
    private IEnumerable<SyntaxNode> ReferenceRoots(ISymbol symbol)
    {
        if (symbol is not (ILocalSymbol or IParameterSymbol))
            return roots;
        var declarations = symbol.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()).ToList();
        if (symbol.ContainingSymbol is IMethodSymbol { PartialImplementationPart: { } implementation })
        {
            declarations.AddRange(implementation.DeclaringSyntaxReferences.Select(static item => item.GetSyntax()));
        }
        return declarations
            .Select(static node => node.AncestorsAndSelf().OfType<MemberDeclarationSyntax>().First())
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
        SymbolEqualityComparer.Default.Equals(compilation.GetSemanticModel(value.SyntaxTree).GetSymbolInfo(value).Symbol, table);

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
                when model.GetSymbolInfo(assignment.Left).Symbol is ILocalSymbol or IParameterSymbol:
                Follow(model.GetSymbolInfo(assignment.Left).Symbol!, isPlace: true);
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
            IPropertySymbol property => IsInClass(property) && IsAutoProperty(property) && !IsVisibleOutside(property),
            IFieldSymbol field => IsInClass(field) && !IsVisibleOutside(field),
            _ => false
        };
        if (type is null || !goesOn && !IsReadOnlyType(type))
            return Changed(value);
        if (goesOn || IsInClass(target) && target is IFieldSymbol or IPropertySymbol)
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
        var isRange = arguments.Arguments.Any(argument =>
            string.Equals(model.GetTypeInfo(argument.Expression).Type?.ToDisplayString(), "System.Range", StringComparison.Ordinal));
        if (isRange)
            return model.GetTypeInfo(holder).Type is IArrayTypeSymbol ? null : element;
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
        var declaring = method.ContainingType.ToDisplayString();
        var same = type is IPointerTypeSymbol ||
            IsView(type) ||
            type.ContainingType is { } outer && IsView(outer) ||
            declaring is "System.Runtime.CompilerServices.Unsafe" or "System.Runtime.InteropServices.MemoryMarshal" &&
                !method.ReturnsVoid && type.SpecialType is SpecialType.None or SpecialType.System_Object ||
            method.Name is "AsEnumerable" or "AsQueryable" or "Cast" &&
                declaring is "System.Linq.Enumerable" or "System.Linq.Queryable";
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
        return definition.DeclaringSyntaxReferences.Length != 0 &&
            !definition.IsExtern && !definition.IsAbstract && !definition.IsVirtual && !definition.IsOverride &&
            definition.MethodKind != MethodKind.DelegateInvoke &&
            !(definition.MethodKind == MethodKind.Constructor && definition.ContainingType.IsRecord) &&
            (translated.Contains(method.OriginalDefinition) ||
             IsInClass(definition) && !HasExternalAttribute(definition));
    }

    private static bool HasExternalAttribute(IMethodSymbol method) =>
        method.GetAttributes().Any(static attribute => attribute.AttributeClass?.ToDisplayString() is
            CudaEmissionPlan.ExternalAttributeName or CudaEmissionPlan.ExternalDeviceAttributeName);

    private static bool IsReadOnlyParameter(IParameterSymbol parameter) =>
        parameter.GetAttributes().Any(static attribute => string.Equals(
            attribute.AttributeClass?.ToDisplayString(),
            CudaEmissionPlan.ReadOnlyAttributeName,
            StringComparison.Ordinal));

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
        var declaring = type.ToDisplayString();
        if (!Readers.TryGetValue(declaring, out var readers) || !readers.Contains(name))
            return false;
        // As another argument the array can reach code of the developer, such as an Equals or a comparer.
        return parameter is null || TakesAnyArgument.Contains(declaring) || method.IsStatic && parameter.Ordinal == 0;
    }

    private static bool IsReadOnlyType(ITypeSymbol type) => ReadOnlyTypes.Contains(type.OriginalDefinition.ToDisplayString());

    private static bool IsView(ITypeSymbol type) => ViewTypes.Contains(type.OriginalDefinition.ToDisplayString());

    private bool IsInClass(ISymbol symbol)
    {
        for (var type = symbol.ContainingType; type is not null; type = type.ContainingType)
        {
            if (SymbolEqualityComparer.Default.Equals(type.OriginalDefinition, table.ContainingType))
                return true;
        }
        return false;
    }

    // Code outside the class of the table can name the symbol.
    private bool IsVisibleOutside(ISymbol symbol)
    {
        for (var current = symbol;
            current is not null && !SymbolEqualityComparer.Default.Equals(current.OriginalDefinition, table.ContainingType);
            current = current.ContainingType)
        {
            if (current.DeclaredAccessibility == Accessibility.Private)
                return false;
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
