using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

// The one answer to "is this a variable or a value?" for receivers, references and assignment targets, as C# gives it.
internal static class CudaStorageAnalysis
{
    private sealed class TypeNeverSetCache(ConcurrentDictionary<IFieldSymbol, bool>? fields)
    {
        public static readonly TypeNeverSetCache HasStaticConstructor = new(null);

        public ConcurrentDictionary<IFieldSymbol, bool>? Fields { get; } = fields;
    }

    private static readonly ConditionalWeakTable<INamedTypeSymbol, TypeNeverSetCache> NeverSetByType = new();

    public static CudaStorage Classify(IOperation operation, CudaFunctionPlan function)
    {
        while (true)
        {
            switch (operation.Kind)
            {
                case OperationKind.Literal:
                case OperationKind.DefaultValue:
                case OperationKind.SizeOf:
                case OperationKind.TypeOf:
                case OperationKind.Binary:
                case OperationKind.Unary:
                    return CudaStorage.Value;
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    continue;
                // A cast that is written gives a value, also one to the same type.
                case OperationKind.Conversion:
                    if ((IConversionOperation)operation is { Conversion.IsIdentity: true, IsImplicit: true } conversion)
                    {
                        operation = conversion.Operand;
                        continue;
                    }
                    return IsPointerIndirection(operation) ? CudaStorage.Variable : CudaStorage.Value;
                case OperationKind.LocalReference:
                    return FromRefKind(((ILocalReferenceOperation)operation).Local.RefKind);
                case OperationKind.ParameterReference:
                    return FromRefKind(((IParameterReferenceOperation)operation).Parameter.RefKind);
                case OperationKind.InstanceReference:
                    return ClassifyInstance((IInstanceReferenceOperation)operation, function);
                case OperationKind.FieldReference:
                    return ClassifyField((IFieldReferenceOperation)operation, function);
                case OperationKind.InlineArrayAccess:
                    operation = ((IInlineArrayAccessOperation)operation).Instance;
                    continue;
                case OperationKind.SimpleAssignment:
                    if ((ISimpleAssignmentOperation)operation is { IsRef: true } assignment)
                    {
                        operation = assignment.Target;
                        continue;
                    }
                    return CudaStorage.Value;
                default:
                    return ClassifyOther(operation, function);
            }
        }
    }

    private static CudaStorage ClassifyOther(IOperation operation, CudaFunctionPlan function) => operation.Kind switch
    {
        OperationKind.ArrayElementReference =>
            ((IArrayElementReferenceOperation)operation).Indices is [{ Kind: not OperationKind.Range }]
                ? CudaStorage.Variable
                : CudaStorage.Value,
        OperationKind.ImplicitIndexerReference =>
            (IImplicitIndexerReferenceOperation)operation is { Argument.Kind: not OperationKind.Range, IndexerSymbol: IPropertySymbol indexer }
                ? FromReturn(indexer.ReturnsByRef, indexer.ReturnsByRefReadonly)
                : CudaStorage.Value,
        OperationKind.PropertyReference =>
            FromPropertyReturn(((IPropertyReferenceOperation)operation).Property),
        OperationKind.Invocation =>
            FromMethodReturn(((IInvocationOperation)operation).TargetMethod),
        OperationKind.Conditional =>
            (IConditionalOperation)operation is { IsRef: true, WhenFalse: { } whenFalse } conditional
                ? Stricter(Classify(conditional.WhenTrue, function), Classify(whenFalse, function))
                : CudaStorage.Value,
        OperationKind.None =>
            IsPointerIndirection(operation) ||
            operation.Syntax.IsKind(SyntaxKind.ElementAccessExpression) ||
            IsPointerReceiver(operation)
                ? CudaStorage.Variable
                : CudaStorage.Value,
        _ => IsPointerIndirection(operation) ? CudaStorage.Variable : CudaStorage.Value
    };

    // True when C++ knows the variable as const, so that a pointer to it has to be declared as a pointer to const.
    public static bool IsConstInCuda(IOperation operation, CudaFunctionPlan function)
    {
        while (true)
        {
            switch (operation.Kind)
            {
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    continue;
                case OperationKind.Conversion:
                    if ((IConversionOperation)operation is { Conversion.IsIdentity: true } conversion)
                    {
                        operation = conversion.Operand;
                        continue;
                    }
                    return false;
                case OperationKind.LocalReference:
                    return FromRefKind(((ILocalReferenceOperation)operation).Local.RefKind) == CudaStorage.ReadOnlyVariable;
                case OperationKind.ParameterReference:
                    return FromRefKind(((IParameterReferenceOperation)operation).Parameter.RefKind) == CudaStorage.ReadOnlyVariable;
                case OperationKind.InstanceReference:
                    return function.HasInstance && function.IsReadOnlyInstance;
                case OperationKind.FieldReference:
                    var field = (IFieldReferenceOperation)operation;
                    if (field.Instance is { Type.IsValueType: true } owner && !IsPointerMember(field))
                    {
                        operation = owner;
                        continue;
                    }
                    return false;
                case OperationKind.Invocation:
                    return ((IInvocationOperation)operation).TargetMethod.ReturnsByRefReadonly;
                case OperationKind.PropertyReference:
                    return ((IPropertyReferenceOperation)operation).Property.ReturnsByRefReadonly;
                case OperationKind.ImplicitIndexerReference:
                    return ((IImplicitIndexerReferenceOperation)operation).IndexerSymbol is IPropertySymbol { ReturnsByRefReadonly: true };
                case OperationKind.InlineArrayAccess:
                    operation = ((IInlineArrayAccessOperation)operation).Instance;
                    continue;
                case OperationKind.SimpleAssignment:
                    if ((ISimpleAssignmentOperation)operation is { IsRef: true } assignment)
                    {
                        operation = assignment.Target;
                        continue;
                    }
                    return false;
                default:
                    return false;
            }
        }
    }

    // The receiver that a member or accessor can write: a variable of a struct that C# hands over as it is.
    public static bool MayWriteReceiver(IOperation instance, IMethodSymbol member, CudaFunctionPlan function) =>
        member is { IsStatic: false, IsReadOnly: false, ContainingType: { IsValueType: true, IsReadOnly: false } } &&
        Classify(instance, function) == CudaStorage.Variable;

    public static bool IsPointerIndirection(IOperation operation) =>
        operation.Syntax.IsKind(SyntaxKind.PointerIndirectionExpression);

    public static bool IsPointerElement(IOperation operation) =>
        operation.Kind == OperationKind.None &&
        operation.Syntax.IsKind(SyntaxKind.ElementAccessExpression);

    // p->Member: Roslyn reports the instance as an implicit operation of the struct type whose only child is p.
    private static bool IsPointerReceiver(IOperation operation) =>
        operation is { IsImplicit: true, ChildOperations.Count: 1 };

    public static bool IsPointerMember(IFieldReferenceOperation field) =>
        field.Syntax.IsKind(SyntaxKind.PointerMemberAccessExpression);

    private static CudaStorage FromRefKind(RefKind kind) =>
        kind is RefKind.In or RefKind.RefReadOnlyParameter ? CudaStorage.ReadOnlyVariable : CudaStorage.Variable;

    private static CudaStorage FromReturn(bool byRef, bool byReadOnlyRef)
    {
        if (byReadOnlyRef)
            return CudaStorage.ReadOnlyVariable;
        return byRef ? CudaStorage.Variable : CudaStorage.Value;
    }

    private static CudaStorage FromPropertyReturn(IPropertySymbol property) =>
        FromReturn(property.ReturnsByRef, property.ReturnsByRefReadonly);

    private static CudaStorage FromMethodReturn(IMethodSymbol method) =>
        FromReturn(method.ReturnsByRef, method.ReturnsByRefReadonly);

    private static CudaStorage Stricter(CudaStorage left, CudaStorage right)
    {
        if (left == CudaStorage.Value || right == CudaStorage.Value)
            return CudaStorage.Value;
        return left == CudaStorage.ReadOnlyVariable ? left : right;
    }

    private static CudaStorage ClassifyInstance(IInstanceReferenceOperation instance, CudaFunctionPlan function) =>
        instance.ReferenceKind != InstanceReferenceKind.ImplicitReceiver &&
        !function.IsConstructor &&
        function.Symbol.IsReadOnly
            ? CudaStorage.ReadOnlyVariable
            : CudaStorage.Variable;

    // A static readonly struct without an initializer and without a static constructor holds its default for good.
    public static bool IsNeverSet(IFieldSymbol field)
    {
        if (!field.IsStatic ||
            !field.IsReadOnly ||
            field.Type is not { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None })
        {
            return false;
        }
        var containingType = field.ContainingType;
        if (containingType is null)
            return false;
        var typeCache = NeverSetByType.GetValue(
            containingType.OriginalDefinition,
            static type => type.StaticConstructors.IsEmpty
                ? new TypeNeverSetCache(new ConcurrentDictionary<IFieldSymbol, bool>(SymbolEqualityComparer.Default))
                : TypeNeverSetCache.HasStaticConstructor);
        return typeCache.Fields is { } fields &&
            fields.GetOrAdd(field.OriginalDefinition, static symbol => HasNullInitializer(symbol));
    }

    private static bool HasNullInitializer(IFieldSymbol field) =>
        field.DeclaringSyntaxReferences is [var reference] &&
        reference.GetSyntax() is VariableDeclaratorSyntax { Initializer: null };

    private static CudaStorage ClassifyField(IFieldReferenceOperation field, CudaFunctionPlan function)
    {
        var symbol = field.Field;
        if (symbol.IsConst || (symbol.IsStatic && symbol.IsReadOnly && IsNeverSet(symbol)))
            return CudaStorage.Value;
        // A field of a class or behind a pointer stays where it is; a field of a struct is where the struct is.
        var holder = field.Instance is { Type.IsValueType: true } owner && !IsPointerMember(field)
            ? Classify(owner, function)
            : CudaStorage.Variable;
        if (holder == CudaStorage.Value || !symbol.IsReadOnly)
            return holder;
        var constructing = function.IsConstructor && !symbol.IsStatic && field.Instance?.Kind == OperationKind.InstanceReference;
        return constructing ? holder : CudaStorage.ReadOnlyVariable;
    }
}
