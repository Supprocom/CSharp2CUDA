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

    public static CudaStorage Classify(IOperation operation, CudaFunctionPlan function) => operation switch
    {
        IParenthesizedOperation parenthesized => Classify(parenthesized.Operand, function),
        // A cast that is written gives a value, also one to the same type.
        IConversionOperation { Conversion.IsIdentity: true, IsImplicit: true } conversion =>
            Classify(conversion.Operand, function),
        ILocalReferenceOperation local => FromRefKind(local.Local.RefKind),
        IParameterReferenceOperation parameter => FromRefKind(parameter.Parameter.RefKind),
        IInstanceReferenceOperation instance => ClassifyInstance(instance, function),
        IFieldReferenceOperation field => ClassifyField(field, function),
        IArrayElementReferenceOperation { Indices: [not IRangeOperation] } => CudaStorage.Variable,
        IImplicitIndexerReferenceOperation { Argument: not IRangeOperation, IndexerSymbol: IPropertySymbol indexer } =>
            FromReturn(indexer.ReturnsByRef, indexer.ReturnsByRefReadonly),
        IInlineArrayAccessOperation inlineArray => Classify(inlineArray.Instance, function),
        IPropertyReferenceOperation property =>
            FromReturn(property.Property.ReturnsByRef, property.Property.ReturnsByRefReadonly),
        IInvocationOperation invocation =>
            FromReturn(invocation.TargetMethod.ReturnsByRef, invocation.TargetMethod.ReturnsByRefReadonly),
        IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional =>
            Stricter(Classify(conditional.WhenTrue, function), Classify(whenFalse, function)),
        ISimpleAssignmentOperation { IsRef: true } assignment => Classify(assignment.Target, function),
        _ when IsPointerIndirection(operation) || IsPointerElement(operation) || IsPointerReceiver(operation) =>
            CudaStorage.Variable,
        _ => CudaStorage.Value
    };

    // True when C++ knows the variable as const, so that a pointer to it has to be declared as a pointer to const.
    public static bool IsConstInCuda(IOperation operation, CudaFunctionPlan function) => operation switch
    {
        IParenthesizedOperation parenthesized => IsConstInCuda(parenthesized.Operand, function),
        IConversionOperation { Conversion.IsIdentity: true } conversion => IsConstInCuda(conversion.Operand, function),
        ILocalReferenceOperation local => FromRefKind(local.Local.RefKind) == CudaStorage.ReadOnlyVariable,
        IParameterReferenceOperation parameter =>
            FromRefKind(parameter.Parameter.RefKind) == CudaStorage.ReadOnlyVariable,
        IInstanceReferenceOperation => function.HasInstance && function.IsReadOnlyInstance,
        IFieldReferenceOperation { Instance: { Type.IsValueType: true } owner } field when !IsPointerMember(field) =>
            IsConstInCuda(owner, function),
        IInvocationOperation invocation => invocation.TargetMethod.ReturnsByRefReadonly,
        IPropertyReferenceOperation property => property.Property.ReturnsByRefReadonly,
        IImplicitIndexerReferenceOperation { IndexerSymbol: IPropertySymbol indexer } => indexer.ReturnsByRefReadonly,
        IInlineArrayAccessOperation inlineArray => IsConstInCuda(inlineArray.Instance, function),
        ISimpleAssignmentOperation { IsRef: true } assignment => IsConstInCuda(assignment.Target, function),
        _ => false
    };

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
        operation is { Kind: OperationKind.None, IsImplicit: true, ChildOperations.Count: 1 };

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
        if (field is not { IsStatic: true, IsReadOnly: true, Type: { TypeKind: TypeKind.Struct, SpecialType: SpecialType.None } })
            return false;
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
        if (field.Field.IsConst || IsNeverSet(field.Field))
            return CudaStorage.Value;
        // A field of a class or behind a pointer stays where it is; a field of a struct is where the struct is.
        var holder = field.Instance is { Type.IsValueType: true } owner && !IsPointerMember(field)
            ? Classify(owner, function)
            : CudaStorage.Variable;
        if (holder == CudaStorage.Value || !field.Field.IsReadOnly)
            return holder;
        var constructing = function.IsConstructor && !field.Field.IsStatic && field.Instance is IInstanceReferenceOperation;
        return constructing ? holder : CudaStorage.ReadOnlyVariable;
    }
}
