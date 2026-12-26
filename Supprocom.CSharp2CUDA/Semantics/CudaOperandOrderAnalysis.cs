using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed class CudaOperandOrderAnalysis(CudaEmissionPlan plan, CudaFunctionPlan function)
{
    private HashSet<ISymbol>? escaped;

    public CudaOperandAccess Analyze(IOperation operation)
    {
        var access = new CudaOperandAccess();
        Visit(operation, access);
        return access;
    }

    /// <summary>True when running <paramref name="later"/> can change what <paramref name="earlier"/> reads.</summary>
    public bool CanChange(CudaOperandAccess earlier, CudaOperandAccess later, bool directOnly = false)
    {
        if (!later.Writes)
            return false;
        if (earlier.ReadLocals.Overlaps(later.WrittenLocals))
            return true;
        if (directOnly || !later.WritesMemory)
            return false;
        if (earlier.ReadsMemory)
            return true;
        var escapedSymbols = GetEscaped();
        return earlier.ReadLocals.Overlaps(escapedSymbols);
    }

    private static IOperation? GetAssignedTarget(IOperation operation) => operation switch
    {
        ISimpleAssignmentOperation assignment => assignment.Target,
        ICompoundAssignmentOperation compound => compound.Target,
        ICoalesceAssignmentOperation coalesce => coalesce.Target,
        IIncrementOrDecrementOperation increment => increment.Target,
        IDeconstructionAssignmentOperation deconstruction => deconstruction.Target,
        _ => null
    };

    private void Visit(IOperation operation, CudaOperandAccess access)
    {
        if (GetAssignedTarget(operation) is { } assigned)
            NoteWrite(assigned, access);
        NoteOperatorCalls(operation, access);
        switch (operation)
        {
            case ILocalReferenceOperation local:
                NoteRead(local.Local, access);
                break;
            case IParameterReferenceOperation parameter:
                NoteRead(parameter.Parameter, access);
                break;
            case IFieldReferenceOperation field:
                if (!field.Field.IsConst && !(field.Field.IsStatic && field.Field.IsReadOnly))
                    access.ReadsMemory = true;
                break;
            case IArrayElementReferenceOperation or
                IImplicitIndexerReferenceOperation or
                IInstanceReferenceOperation or
                IInlineArrayAccessOperation:
                access.ReadsMemory = true;
                break;
            case IPropertyReferenceOperation property:
                access.ReadsMemory = true;
                NoteReceiverWrite(property.Instance, property.Property.GetMethod, access);
                if (!plan.TryGetProperty(property.Property, out _) &&
                    property.Property.GetMethod is { } getter &&
                    !plan.IsPureCall(getter))
                {
                    access.WritesMemory = true;
                }
                break;
            case IInvocationOperation invocation:
                NoteCall(invocation.TargetMethod, invocation.Arguments, access);
                NoteReceiverWrite(invocation.Instance, invocation.TargetMethod, access);
                break;
            case IObjectCreationOperation creation:
                if (creation.Constructor is { } constructor && !constructor.IsImplicitlyDeclared)
                    NoteCall(constructor, creation.Arguments, access);
                else
                    NoteRefArguments(creation.Arguments, access);
                break;
            case { Kind: OperationKind.None }:
                access.ReadsMemory = true; // pointer indirection and pointer element access have no public operation type
                break;
            case IDelegateCreationOperation or IDynamicInvocationOperation or IDynamicObjectCreationOperation:
                access.WritesMemory = true;
                break;
        }
        foreach (var child in operation.ChildOperations)
            Visit(child, access);
    }

    // A member of a struct that writes changes the variable it is called on, like an assignment to it.
    private void NoteReceiverWrite(IOperation? instance, IMethodSymbol? member, CudaOperandAccess access)
    {
        if (instance is not null &&
            member is not null &&
            CudaStorageAnalysis.MayWriteReceiver(instance, member, function) &&
            // A setter that writes only its own struct counts as one that only reads: the struct is its caller's.
            (member.MethodKind == MethodKind.PropertySet || !plan.OnlyReads(member)))
        {
            NoteWrite(instance, access);
        }
    }

    private void NoteOperatorCalls(IOperation operation, CudaOperandAccess access)
    {
        var userOperator = operation switch
        {
            IBinaryOperation binary => binary.OperatorMethod,
            IUnaryOperation unary => unary.OperatorMethod,
            IConversionOperation conversion => conversion.OperatorMethod,
            ICompoundAssignmentOperation compound => compound.OperatorMethod,
            IIncrementOrDecrementOperation increment => increment.OperatorMethod,
            _ => null
        };
        if (userOperator is not null && !plan.IsCudaInt32Type(userOperator.ContainingType))
        {
            // A record's generated == calls only the Equals methods that records declare.
            if (CudaEmissionPlan.IsGeneratedRecordMember(userOperator))
            {
                foreach (var method in CudaEmissionPlan.GetComparedEquals(userOperator.Parameters[0].Type))
                    NoteCall(method, [], access);
            }
            else
            {
                NoteCall(userOperator, [], access);
            }
        }
        // A declared Deconstruct and the conversion operators of elements are called without a node of their own.
        foreach (var method in plan.GetImplicitCalls(operation))
            NoteCall(method, [], access);
    }

    private void NoteCall(
        IMethodSymbol method,
        ImmutableArray<IArgumentOperation> arguments,
        CudaOperandAccess access)
    {
        if (!plan.IsPureCall(method))
            access.WritesMemory = true;
        else if (plan.TryGetFunction(method, out _))
            access.ReadsMemory = true; // a pure function of ours can still read static data or memory behind its arguments
        NoteRefArguments(arguments, access);
    }

    private void NoteRefArguments(ImmutableArray<IArgumentOperation> arguments, CudaOperandAccess access)
    {
        foreach (var argument in arguments)
        {
            if (argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out)
                NoteWrite(argument.Value, access);
        }
    }

    private void NoteRead(ISymbol symbol, CudaOperandAccess access)
    {
        if (IsRefSymbol(symbol) || !IsOwnSymbol(symbol))
            access.ReadsMemory = true;
        else
            access.ReadLocals.Add(symbol);
    }

    private void NoteWrite(IOperation target, CudaOperandAccess access)
    {
        switch (target)
        {
            case IDiscardOperation:
                return;
            case ITupleOperation tuple:
                foreach (var element in tuple.Elements)
                    NoteWrite(element, access);
                return;
            case IConversionOperation conversion:
                NoteWrite(conversion.Operand, access);
                return;
            case IParenthesizedOperation parenthesized:
                NoteWrite(parenthesized.Operand, access);
                return;
            case IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional:
                NoteWrite(conditional.WhenTrue, access);
                NoteWrite(whenFalse, access);
                return;
            case IPropertyReferenceOperation property:
                NoteReceiverWrite(property.Instance, property.Property.SetMethod, access);
                break;
            case IFieldReferenceOperation { Instance: { Type.IsValueType: true } holder, Field.IsStatic: false }:
                NoteWrite(holder, access);
                return;
        }
        var root = GetRootSymbol(target);
        if (root is not null && !IsRefSymbol(root) && IsOwnSymbol(root))
            access.WrittenLocals.Add(root);
        else
            access.WritesMemory = true;
    }

    private bool IsOwnSymbol(ISymbol symbol) =>
        SymbolEqualityComparer.Default.Equals(symbol.ContainingSymbol, function.Symbol);

    private static bool IsRefSymbol(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.RefKind != RefKind.None,
        IParameterSymbol parameter => parameter.RefKind != RefKind.None,
        _ => false
    };

    /// <summary>The local or parameter a value-type access path starts at (x, x.F, x.F.G), or null.</summary>
    private static ISymbol? GetRootSymbol(IOperation operation)
    {
        while (true)
        {
            switch (operation)
            {
                case ILocalReferenceOperation local:
                    return local.Local;
                case IParameterReferenceOperation parameter:
                    return parameter.Parameter;
                case IFieldReferenceOperation { Instance: { } instance, Field.IsStatic: false }
                    when instance.Type is { IsValueType: true }:
                    operation = instance;
                    continue;
                case IConversionOperation conversion:
                    operation = conversion.Operand;
                    continue;
                case IParenthesizedOperation parenthesized:
                    operation = parenthesized.Operand;
                    continue;
                default:
                    return null;
            }
        }
    }

    /// <summary>Locals whose storage another name can reach: address taken, passed by reference, aliased, or used by a nested function.</summary>
    private HashSet<ISymbol> GetEscaped()
    {
        if (escaped is not null)
            return escaped;
        var result = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        escaped = result;
        // A property or indexer declaration with an expression body has no operation; its arrow clause has one.
        var root = function.Model.GetOperation(function.Syntax.Node) ??
            (function.Syntax.ExpressionBody is { } arrow ? function.Model.GetOperation(arrow) : null);
        if (root is null)
            return result;
        CollectEscaped(root, result);
        return result;
    }

    private static void CollectEscaped(IOperation operation, HashSet<ISymbol> result)
    {
        switch (operation)
        {
            case IAddressOfOperation address:
                AddRoot(address.Reference, result);
                break;
            case IArgumentOperation { Parameter.RefKind: not RefKind.None } argument:
                AddRoot(argument.Value, result);
                break;
            case IVariableDeclaratorOperation { Symbol.RefKind: not RefKind.None, Initializer: { } initializer }:
                AddRoot(initializer.Value, result);
                break;
            case ISimpleAssignmentOperation { IsRef: true } assignment:
                AddRoot(assignment.Value, result);
                break;
            case ILocalFunctionOperation or IAnonymousFunctionOperation:
                CollectCapturedSymbols(operation, result);
                return;
        }
        foreach (var child in operation.ChildOperations)
            CollectEscaped(child, result);
    }

    private static void CollectCapturedSymbols(IOperation operation, HashSet<ISymbol> result)
    {
        foreach (var child in operation.ChildOperations)
        {
            if (child is ILocalReferenceOperation local)
                result.Add(local.Local);
            else if (child is IParameterReferenceOperation parameter)
                result.Add(parameter.Parameter);
            CollectCapturedSymbols(child, result);
        }
    }

    private static void AddRoot(IOperation operation, HashSet<ISymbol> set)
    {
        while (operation is IFieldReferenceOperation { Instance: { Type.IsValueType: true } holder, Field.IsStatic: false })
            operation = holder;
        if (operation is IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional)
        {
            AddRoot(conditional.WhenTrue, set);
            AddRoot(whenFalse, set);
        }

        if (GetRootSymbol(operation) is { } symbol)
            set.Add(symbol);
    }
}
