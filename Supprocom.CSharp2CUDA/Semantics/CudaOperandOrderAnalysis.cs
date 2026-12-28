using System.Collections.Concurrent;
using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed class CudaOperandOrderAnalysis(CudaEmissionPlan plan, CudaFunctionPlan function)
{
    private readonly ConcurrentDictionary<IOperation, CudaOperandAccess> cache =
        new(ReferenceEqualityComparer.Instance);
    private HashSet<ISymbol>? escaped;

    public CudaOperandAccess Analyze(IOperation operation)
    {
        if (IsTriviallyEmpty(operation))
            return CudaOperandAccess.Empty;
        if (cache.TryGetValue(operation, out var cached))
            return cached;
        var builder = new AccessBuilder();
        Visit(operation, ref builder);
        return cache.GetOrAdd(operation, builder.Build());
    }

    /// <summary>True when running <paramref name="later"/> can change what <paramref name="earlier"/> reads.</summary>
    public bool CanChange(CudaOperandAccess earlier, CudaOperandAccess later, bool directOnly = false)
    {
        if (!later.Writes)
            return false;
        if (earlier.ReadsOverlapWrites(later))
            return true;
        if (directOnly || !later.WritesMemory)
            return false;
        if (earlier.ReadsMemory)
            return true;
        if (!earlier.HasReadLocals)
            return false;
        var escapedSymbols = GetEscaped();
        return earlier.ReadsOverlap(escapedSymbols);
    }

    private static bool IsTriviallyEmpty(IOperation operation) => operation is
        ILiteralOperation or
        IDefaultValueOperation or
        ITypeOfOperation or
        ISizeOfOperation or
        IDiscardOperation;

    private static IOperation? GetAssignedTarget(IOperation operation) => operation switch
    {
        ISimpleAssignmentOperation assignment => assignment.Target,
        ICompoundAssignmentOperation compound => compound.Target,
        ICoalesceAssignmentOperation coalesce => coalesce.Target,
        IIncrementOrDecrementOperation increment => increment.Target,
        IDeconstructionAssignmentOperation deconstruction => deconstruction.Target,
        _ => null
    };

    private void Visit(IOperation operation, ref AccessBuilder access)
    {
        if (GetAssignedTarget(operation) is { } assigned)
            NoteWrite(assigned, ref access);
        NoteOperatorCalls(operation, ref access);
        VisitNode(operation, ref access);
        foreach (var child in operation.ChildOperations)
        {
            if (IsTriviallyEmpty(child))
                continue;
            if (cache.TryGetValue(child, out var cachedChild))
                access.MergeFrom(cachedChild);
            else
                Visit(child, ref access);
        }
    }

    private void VisitNode(IOperation operation, ref AccessBuilder access)
    {
        switch (operation)
        {
            case ILocalReferenceOperation local:
                NoteRead(local.Local, ref access);
                break;
            case IParameterReferenceOperation parameter:
                NoteRead(parameter.Parameter, ref access);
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
                NoteReceiverWrite(property.Instance, property.Property.GetMethod, ref access);
                if (!plan.TryGetProperty(property.Property, out _) &&
                    property.Property.GetMethod is { } getter &&
                    !plan.IsPureCall(getter))
                {
                    access.WritesMemory = true;
                }
                break;
            case IInvocationOperation invocation:
                NoteCall(invocation.TargetMethod, invocation.Arguments, ref access);
                NoteReceiverWrite(invocation.Instance, invocation.TargetMethod, ref access);
                break;
            case IObjectCreationOperation creation:
                if (creation.Constructor is { } constructor && !constructor.IsImplicitlyDeclared)
                    NoteCall(constructor, creation.Arguments, ref access);
                else
                    NoteRefArguments(creation.Arguments, ref access);
                break;
            case { Kind: OperationKind.None }:
                access.ReadsMemory = true; // pointer indirection and pointer element access have no public operation type
                break;
            case IDelegateCreationOperation or IDynamicInvocationOperation or IDynamicObjectCreationOperation:
                access.WritesMemory = true;
                break;
        }
    }

    // A member of a struct that writes changes the variable it is called on, like an assignment to it.
    private void NoteReceiverWrite(IOperation? instance, IMethodSymbol? member, ref AccessBuilder access)
    {
        if (instance is not null &&
            member is not null &&
            CudaStorageAnalysis.MayWriteReceiver(instance, member, function) &&
            // A setter that writes only its own struct counts as one that only reads: the struct is its caller's.
            (member.MethodKind == MethodKind.PropertySet || !plan.OnlyReads(member)))
        {
            NoteWrite(instance, ref access);
        }
    }

    private void NoteOperatorCalls(IOperation operation, ref AccessBuilder access)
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
        if (userOperator is not null)
        {
            // A record's generated == calls only the Equals methods that records declare.
            if (CudaEmissionPlan.IsGeneratedRecordMember(userOperator))
            {
                foreach (var method in CudaEmissionPlan.GetComparedEquals(userOperator.Parameters[0].Type))
                    NoteCall(method, [], ref access);
            }
            else
            {
                NoteCall(userOperator, [], ref access);
            }
        }
        if (operation is IDeconstructionAssignmentOperation or
            IConversionOperation { Operand.Type: INamedTypeSymbol { IsTupleType: true } })
        {
            // A declared Deconstruct and the conversion operators of elements are called without a node of their own.
            foreach (var method in plan.GetImplicitCalls(operation))
                NoteCall(method, [], ref access);
        }
    }

    private void NoteCall(
        IMethodSymbol method,
        ImmutableArray<IArgumentOperation> arguments,
        ref AccessBuilder access)
    {
        if (!plan.IsPureCall(method))
            access.WritesMemory = true;
        else if (plan.TryGetFunction(method, out _))
            access.ReadsMemory = true; // a pure function of ours can still read static data or memory behind its arguments
        NoteRefArguments(arguments, ref access);
    }

    private void NoteRefArguments(ImmutableArray<IArgumentOperation> arguments, ref AccessBuilder access)
    {
        foreach (var argument in arguments)
        {
            if (argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out)
                NoteWrite(argument.Value, ref access);
        }
    }

    private void NoteRead(ISymbol symbol, ref AccessBuilder access)
    {
        if (IsRefSymbol(symbol) || !IsOwnSymbol(symbol))
            access.ReadsMemory = true;
        else
            access.AddReadLocal(symbol);
    }

    private void NoteWrite(IOperation target, ref AccessBuilder access)
    {
        switch (target)
        {
            case IDiscardOperation:
                return;
            case ITupleOperation tuple:
                foreach (var element in tuple.Elements)
                    NoteWrite(element, ref access);
                return;
            case IConversionOperation conversion:
                NoteWrite(conversion.Operand, ref access);
                return;
            case IParenthesizedOperation parenthesized:
                NoteWrite(parenthesized.Operand, ref access);
                return;
            case IConditionalOperation { IsRef: true, WhenFalse: { } whenFalse } conditional:
                NoteWrite(conditional.WhenTrue, ref access);
                NoteWrite(whenFalse, ref access);
                return;
            case IPropertyReferenceOperation property:
                NoteReceiverWrite(property.Instance, property.Property.SetMethod, ref access);
                break;
            case IFieldReferenceOperation { Instance: { Type.IsValueType: true } holder, Field.IsStatic: false }:
                NoteWrite(holder, ref access);
                return;
        }
        var root = GetRootSymbol(target);
        if (root is not null && !IsRefSymbol(root) && IsOwnSymbol(root))
            access.AddWrittenLocal(root);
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
        if (escaped is { } cached)
            return cached;
        var result = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        // A property or indexer declaration with an expression body has no operation; its arrow clause has one.
        var root = function.Model.GetOperation(function.Syntax.Node) ??
            (function.Syntax.ExpressionBody is { } arrow ? function.Model.GetOperation(arrow) : null);
        if (root is not null)
            CollectEscaped(root, result);
        return Interlocked.CompareExchange(ref escaped, result, null) ?? result;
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

    private ref struct AccessBuilder
    {
        private ISymbol? singleReadLocal;
        private HashSet<ISymbol>? readLocals;
        private ISymbol? singleWrittenLocal;
        private HashSet<ISymbol>? writtenLocals;

        public bool ReadsMemory { get; set; }

        public bool WritesMemory { get; set; }

        public void AddReadLocal(ISymbol symbol)
        {
            if (readLocals is not null)
            {
                readLocals.Add(symbol);
                return;
            }
            if (singleReadLocal is null)
            {
                singleReadLocal = symbol;
                return;
            }
            if (SymbolEqualityComparer.Default.Equals(singleReadLocal, symbol))
                return;
            readLocals = new HashSet<ISymbol>(SymbolEqualityComparer.Default) { singleReadLocal, symbol };
            singleReadLocal = null;
        }

        public void AddWrittenLocal(ISymbol symbol)
        {
            if (writtenLocals is not null)
            {
                writtenLocals.Add(symbol);
                return;
            }
            if (singleWrittenLocal is null)
            {
                singleWrittenLocal = symbol;
                return;
            }
            if (SymbolEqualityComparer.Default.Equals(singleWrittenLocal, symbol))
                return;
            writtenLocals = new HashSet<ISymbol>(SymbolEqualityComparer.Default) { singleWrittenLocal, symbol };
            singleWrittenLocal = null;
        }

        public void MergeFrom(CudaOperandAccess access)
        {
            if (access.ReadsMemory)
                ReadsMemory = true;
            if (access.WritesMemory)
                WritesMemory = true;
            if (access.SingleReadLocal is { } read)
            {
                AddReadLocal(read);
            }
            else if (access.ReadLocalSet is { } reads)
            {
                foreach (var symbol in reads)
                    AddReadLocal(symbol);
            }
            if (access.SingleWrittenLocal is { } written)
            {
                AddWrittenLocal(written);
            }
            else if (access.WrittenLocalSet is { } writes)
            {
                foreach (var symbol in writes)
                    AddWrittenLocal(symbol);
            }
        }

        public readonly CudaOperandAccess Build() =>
            CudaOperandAccess.Create(
                singleReadLocal,
                readLocals,
                singleWrittenLocal,
                writtenLocals,
                ReadsMemory,
                WritesMemory);
    }
}
