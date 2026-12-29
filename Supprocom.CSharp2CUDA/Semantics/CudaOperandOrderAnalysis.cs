using System.Collections.Immutable;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed class CudaOperandOrderAnalysis(CudaEmissionPlan plan, CudaFunctionPlan function)
{
    private static readonly CudaOperandAccess ReadsMemoryOnly =
        CudaOperandAccess.Create(null, null, null, null, readsMemory: true, writesMemory: false);
    private static readonly HashSet<ISymbol> EmptySymbolSet = new(SymbolEqualityComparer.Default);

    private Dictionary<IOperation, CudaOperandAccess>? cache;
    private Dictionary<ISymbol, CudaOperandAccess>? singleReadCache;
    private HashSet<ISymbol>? escaped;

    public CudaOperandAccess Analyze(IOperation operation)
    {
        operation = UnwrapPureTrivial(operation);
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.DefaultValue:
            case OperationKind.TypeOf:
            case OperationKind.SizeOf:
            case OperationKind.Discard:
                return CudaOperandAccess.Empty;
            case OperationKind.LocalReference:
                return AnalyzeSymbolRead(((ILocalReferenceOperation)operation).Local);
            case OperationKind.ParameterReference:
                return AnalyzeSymbolRead(((IParameterReferenceOperation)operation).Parameter);
            case OperationKind.InstanceReference:
                return ReadsMemoryOnly;
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)operation;
                if (field.Instance is null)
                {
                    return field.Field.IsConst || (field.Field.IsStatic && field.Field.IsReadOnly)
                        ? CudaOperandAccess.Empty
                        : ReadsMemoryOnly;
                }
                if (field.Instance.Kind == OperationKind.InstanceReference)
                    return ReadsMemoryOnly;
                break;
        }

        if (cache is not null && cache.TryGetValue(operation, out var cached))
            return cached;

        var builder = new AccessBuilder();
        Visit(operation, ref builder);
        var result = builder.PureSingleReadLocal is { } singleRead
            ? GetOrCreateSingleRead(singleRead)
            : builder.Build();
        (cache ??= new Dictionary<IOperation, CudaOperandAccess>(ReferenceEqualityComparer.Instance))[operation] = result;
        return result;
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

    private static IOperation UnwrapPureTrivial(IOperation operation)
    {
        while (true)
        {
            switch (operation.Kind)
            {
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
                    continue;
                case OperationKind.Conversion:
                    var conversion = (IConversionOperation)operation;
                    if (conversion.OperatorMethod is null &&
                        conversion.Operand.Type is not INamedTypeSymbol { IsTupleType: true })
                    {
                        operation = conversion.Operand;
                        continue;
                    }
                    return operation;
                case OperationKind.Unary:
                    var unary = (IUnaryOperation)operation;
                    if (unary.OperatorMethod is null)
                    {
                        operation = unary.Operand;
                        continue;
                    }
                    return operation;
                case OperationKind.Binary:
                    var binary = (IBinaryOperation)operation;
                    if (binary.OperatorMethod is null)
                    {
                        if (IsTriviallyEmpty(binary.LeftOperand))
                        {
                            operation = binary.RightOperand;
                            continue;
                        }
                        if (IsTriviallyEmpty(binary.RightOperand))
                        {
                            operation = binary.LeftOperand;
                            continue;
                        }
                    }
                    return operation;
                default:
                    return operation;
            }
        }
    }

    private static bool IsTriviallyEmpty(IOperation operation) => operation.Kind is
        OperationKind.Literal or
        OperationKind.DefaultValue or
        OperationKind.TypeOf or
        OperationKind.SizeOf or
        OperationKind.Discard;

    private CudaOperandAccess AnalyzeSymbolRead(ISymbol symbol) =>
        IsRefSymbol(symbol) || !IsOwnSymbol(symbol)
            ? ReadsMemoryOnly
            : GetOrCreateSingleRead(symbol);

    private CudaOperandAccess GetOrCreateSingleRead(ISymbol symbol)
    {
        if (singleReadCache is not null && singleReadCache.TryGetValue(symbol, out var cached))
            return cached;
        var access = CudaOperandAccess.Create(symbol, null, null, null, readsMemory: false, writesMemory: false);
        (singleReadCache ??= new Dictionary<ISymbol, CudaOperandAccess>(SymbolEqualityComparer.Default))[symbol] = access;
        return access;
    }

    private void Visit(IOperation operation, ref AccessBuilder access)
    {
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.DefaultValue:
            case OperationKind.TypeOf:
            case OperationKind.SizeOf:
            case OperationKind.Discard:
                return;
            case OperationKind.LocalReference:
                NoteRead(((ILocalReferenceOperation)operation).Local, ref access);
                return;
            case OperationKind.ParameterReference:
                NoteRead(((IParameterReferenceOperation)operation).Parameter, ref access);
                return;
            case OperationKind.InstanceReference:
                access.ReadsMemory = true;
                return;
            case OperationKind.Parenthesized:
                VisitChild(((IParenthesizedOperation)operation).Operand, ref access);
                return;
            case OperationKind.Argument:
                VisitChild(((IArgumentOperation)operation).Value, ref access);
                return;
            case OperationKind.Unary:
                VisitUnary((IUnaryOperation)operation, ref access);
                return;
            case OperationKind.Conversion:
                VisitConversion((IConversionOperation)operation, ref access);
                return;
            case OperationKind.Binary:
                VisitBinary((IBinaryOperation)operation, ref access);
                return;
            case OperationKind.FieldReference:
                VisitFieldReference((IFieldReferenceOperation)operation, ref access);
                return;
            case OperationKind.ArrayElementReference:
                VisitArrayElementReference((IArrayElementReferenceOperation)operation, ref access);
                return;
            case OperationKind.Invocation:
                VisitInvocation((IInvocationOperation)operation, ref access);
                return;
            case OperationKind.PropertyReference:
                VisitPropertyReference((IPropertyReferenceOperation)operation, ref access);
                return;
            default:
                VisitOther(operation, ref access);
                return;
        }
    }

    private void VisitOther(IOperation operation, ref AccessBuilder access)
    {
        switch (operation.Kind)
        {
            case OperationKind.ObjectCreation:
                VisitObjectCreation((IObjectCreationOperation)operation, ref access);
                return;
            case OperationKind.Conditional:
                VisitConditional((IConditionalOperation)operation, ref access);
                return;
            case OperationKind.Tuple:
                VisitTuple((ITupleOperation)operation, ref access);
                return;
            case OperationKind.SimpleAssignment:
            case OperationKind.CompoundAssignment:
            case OperationKind.CoalesceAssignment:
            case OperationKind.Increment:
            case OperationKind.Decrement:
            case OperationKind.DeconstructionAssignment:
                VisitAssignment(operation, ref access);
                return;
            case OperationKind.Coalesce:
                VisitCoalesce((ICoalesceOperation)operation, ref access);
                return;
            case OperationKind.ImplicitIndexerReference:
                VisitImplicitIndexerReference((IImplicitIndexerReferenceOperation)operation, ref access);
                return;
            case OperationKind.InlineArrayAccess:
                VisitInlineArrayAccess((IInlineArrayAccessOperation)operation, ref access);
                return;
            case OperationKind.AddressOf:
                VisitChild(((IAddressOfOperation)operation).Reference, ref access);
                return;
            case OperationKind.None:
                access.ReadsMemory = true; // pointer indirection and pointer element access have no public operation type
                VisitFallbackChildren(operation, ref access);
                return;
            case OperationKind.DelegateCreation:
            case OperationKind.DynamicInvocation:
            case OperationKind.DynamicObjectCreation:
                access.WritesMemory = true;
                VisitFallbackChildren(operation, ref access);
                return;
            default:
                VisitFallbackChildren(operation, ref access);
                return;
        }
    }

    private void VisitAssignment(IOperation operation, ref AccessBuilder access)
    {
        switch (operation.Kind)
        {
            case OperationKind.SimpleAssignment:
                VisitSimpleAssignment((ISimpleAssignmentOperation)operation, ref access);
                return;
            case OperationKind.CompoundAssignment:
                VisitCompoundAssignment((ICompoundAssignmentOperation)operation, ref access);
                return;
            case OperationKind.CoalesceAssignment:
                VisitCoalesceAssignment((ICoalesceAssignmentOperation)operation, ref access);
                return;
            case OperationKind.Increment:
            case OperationKind.Decrement:
                VisitIncrementOrDecrement((IIncrementOrDecrementOperation)operation, ref access);
                return;
            case OperationKind.DeconstructionAssignment:
                VisitDeconstructionAssignment((IDeconstructionAssignmentOperation)operation, ref access);
                return;
        }
    }

    private void VisitChild(IOperation child, ref AccessBuilder access)
    {
        switch (child.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.DefaultValue:
            case OperationKind.TypeOf:
            case OperationKind.SizeOf:
            case OperationKind.Discard:
                return;
            case OperationKind.LocalReference:
                NoteRead(((ILocalReferenceOperation)child).Local, ref access);
                return;
            case OperationKind.ParameterReference:
                NoteRead(((IParameterReferenceOperation)child).Parameter, ref access);
                return;
            case OperationKind.InstanceReference:
                access.ReadsMemory = true;
                return;
        }
        if (cache is not null && cache.TryGetValue(child, out var cachedChild))
            access.MergeFrom(cachedChild);
        else
            Visit(child, ref access);
    }

    private void VisitFallbackChildren(IOperation operation, ref AccessBuilder access)
    {
        foreach (var child in operation.ChildOperations)
            VisitChild(child, ref access);
    }

    private void VisitUnary(IUnaryOperation unary, ref AccessBuilder access)
    {
        if (unary.OperatorMethod is { } opMethod)
            NoteOperatorMethod(opMethod, ref access);
        VisitChild(unary.Operand, ref access);
    }

    private void VisitConversion(IConversionOperation conversion, ref AccessBuilder access)
    {
        if (conversion.OperatorMethod is { } opMethod)
            NoteOperatorMethod(opMethod, ref access);
        if (conversion.Operand.Type is INamedTypeSymbol { IsTupleType: true })
            NoteImplicitCalls(conversion, ref access);
        VisitChild(conversion.Operand, ref access);
    }

    private void VisitBinary(IBinaryOperation binary, ref AccessBuilder access)
    {
        if (binary.OperatorMethod is { } opMethod)
            NoteOperatorMethod(opMethod, ref access);
        VisitChild(binary.LeftOperand, ref access);
        VisitChild(binary.RightOperand, ref access);
    }

    private void VisitFieldReference(IFieldReferenceOperation field, ref AccessBuilder access)
    {
        if (!field.Field.IsConst && !(field.Field.IsStatic && field.Field.IsReadOnly))
            access.ReadsMemory = true;
        if (field.Instance is { } instance)
            VisitChild(instance, ref access);
    }

    private void VisitArrayElementReference(IArrayElementReferenceOperation element, ref AccessBuilder access)
    {
        access.ReadsMemory = true;
        VisitChild(element.ArrayReference, ref access);
        foreach (var index in element.Indices)
            VisitChild(index, ref access);
    }

    private void VisitImplicitIndexerReference(IImplicitIndexerReferenceOperation indexer, ref AccessBuilder access)
    {
        access.ReadsMemory = true;
        if (indexer.Instance is { } instance)
            VisitChild(instance, ref access);
        VisitChild(indexer.Argument, ref access);
    }

    private void VisitInlineArrayAccess(IInlineArrayAccessOperation inlineArray, ref AccessBuilder access)
    {
        access.ReadsMemory = true;
        VisitChild(inlineArray.Instance, ref access);
        VisitChild(inlineArray.Argument, ref access);
    }

    private void VisitConditional(IConditionalOperation conditional, ref AccessBuilder access)
    {
        VisitChild(conditional.Condition, ref access);
        VisitChild(conditional.WhenTrue, ref access);
        if (conditional.WhenFalse is { } whenFalse)
            VisitChild(whenFalse, ref access);
    }

    private void VisitTuple(ITupleOperation tuple, ref AccessBuilder access)
    {
        foreach (var element in tuple.Elements)
            VisitChild(element, ref access);
    }

    private void VisitInvocation(IInvocationOperation invocation, ref AccessBuilder access)
    {
        NoteCall(invocation.TargetMethod, invocation.Arguments, ref access);
        NoteReceiverWrite(invocation.Instance, invocation.TargetMethod, ref access);
        if (invocation.Instance is { } instance)
            VisitChild(instance, ref access);
        foreach (var argument in invocation.Arguments)
            VisitChild(argument.Value, ref access);
    }

    private void VisitPropertyReference(IPropertyReferenceOperation property, ref AccessBuilder access)
    {
        access.ReadsMemory = true;
        NoteReceiverWrite(property.Instance, property.Property.GetMethod, ref access);
        if (!plan.TryGetProperty(property.Property, out _) &&
            property.Property.GetMethod is { } getter &&
            !plan.IsPureCall(getter))
        {
            access.WritesMemory = true;
        }
        if (property.Instance is { } instance)
            VisitChild(instance, ref access);
        foreach (var argument in property.Arguments)
            VisitChild(argument.Value, ref access);
    }

    private void VisitObjectCreation(IObjectCreationOperation creation, ref AccessBuilder access)
    {
        if (creation.Constructor is { } constructor && !constructor.IsImplicitlyDeclared)
            NoteCall(constructor, creation.Arguments, ref access);
        else
            NoteRefArguments(creation.Arguments, ref access);
        foreach (var argument in creation.Arguments)
            VisitChild(argument.Value, ref access);
        if (creation.Initializer is { } initializer)
            VisitChild(initializer, ref access);
    }

    private void VisitSimpleAssignment(ISimpleAssignmentOperation assignment, ref AccessBuilder access)
    {
        NoteWrite(assignment.Target, ref access);
        VisitChild(assignment.Target, ref access);
        VisitChild(assignment.Value, ref access);
    }

    private void VisitCompoundAssignment(ICompoundAssignmentOperation compound, ref AccessBuilder access)
    {
        NoteWrite(compound.Target, ref access);
        if (compound.OperatorMethod is { } opMethod)
            NoteOperatorMethod(opMethod, ref access);
        VisitChild(compound.Target, ref access);
        VisitChild(compound.Value, ref access);
    }

    private void VisitCoalesceAssignment(ICoalesceAssignmentOperation coalesce, ref AccessBuilder access)
    {
        NoteWrite(coalesce.Target, ref access);
        VisitChild(coalesce.Target, ref access);
        VisitChild(coalesce.Value, ref access);
    }

    private void VisitCoalesce(ICoalesceOperation coalesce, ref AccessBuilder access)
    {
        VisitChild(coalesce.Value, ref access);
        VisitChild(coalesce.WhenNull, ref access);
    }

    private void VisitIncrementOrDecrement(IIncrementOrDecrementOperation increment, ref AccessBuilder access)
    {
        NoteWrite(increment.Target, ref access);
        if (increment.OperatorMethod is { } opMethod)
            NoteOperatorMethod(opMethod, ref access);
        VisitChild(increment.Target, ref access);
    }

    private void VisitDeconstructionAssignment(IDeconstructionAssignmentOperation deconstruction, ref AccessBuilder access)
    {
        NoteWrite(deconstruction.Target, ref access);
        NoteImplicitCalls(deconstruction, ref access);
        VisitChild(deconstruction.Target, ref access);
        VisitChild(deconstruction.Value, ref access);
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

    private void NoteOperatorMethod(IMethodSymbol userOperator, ref AccessBuilder access)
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

    private void NoteImplicitCalls(IOperation operation, ref AccessBuilder access)
    {
        // A declared Deconstruct and the conversion operators of elements are called without a node of their own.
        foreach (var method in plan.GetImplicitCalls(operation))
            NoteCall(method, [], ref access);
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
        while (true)
        {
            switch (target.Kind)
            {
                case OperationKind.Discard:
                    return;
                case OperationKind.Tuple:
                    foreach (var element in ((ITupleOperation)target).Elements)
                        NoteWrite(element, ref access);
                    return;
                case OperationKind.Conversion:
                    target = ((IConversionOperation)target).Operand;
                    continue;
                case OperationKind.Parenthesized:
                    target = ((IParenthesizedOperation)target).Operand;
                    continue;
                case OperationKind.Conditional:
                    if ((IConditionalOperation)target is { IsRef: true, WhenFalse: { } whenFalse } conditional)
                    {
                        NoteWrite(conditional.WhenTrue, ref access);
                        target = whenFalse;
                        continue;
                    }
                    access.WritesMemory = true;
                    return;
                case OperationKind.PropertyReference:
                    var property = (IPropertyReferenceOperation)target;
                    NoteReceiverWrite(property.Instance, property.Property.SetMethod, ref access);
                    access.WritesMemory = true;
                    return;
                case OperationKind.FieldReference:
                    if ((IFieldReferenceOperation)target is { Instance: { Type.IsValueType: true } holder, Field.IsStatic: false })
                    {
                        target = holder;
                        continue;
                    }
                    access.WritesMemory = true;
                    return;
                case OperationKind.LocalReference:
                    NoteWriteSymbol(((ILocalReferenceOperation)target).Local, ref access);
                    return;
                case OperationKind.ParameterReference:
                    NoteWriteSymbol(((IParameterReferenceOperation)target).Parameter, ref access);
                    return;
                default:
                    access.WritesMemory = true;
                    return;
            }
        }
    }

    private void NoteWriteSymbol(ISymbol symbol, ref AccessBuilder access)
    {
        if (!IsRefSymbol(symbol) && IsOwnSymbol(symbol))
            access.AddWrittenLocal(symbol);
        else
            access.WritesMemory = true;
    }

    private bool IsOwnSymbol(ISymbol symbol) =>
        ReferenceEquals(symbol.ContainingSymbol, function.Symbol) ||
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
            switch (operation.Kind)
            {
                case OperationKind.LocalReference:
                    return ((ILocalReferenceOperation)operation).Local;
                case OperationKind.ParameterReference:
                    return ((IParameterReferenceOperation)operation).Parameter;
                case OperationKind.FieldReference:
                    if ((IFieldReferenceOperation)operation is { Instance: { Type.IsValueType: true } instance, Field.IsStatic: false })
                    {
                        operation = instance;
                        continue;
                    }
                    return null;
                case OperationKind.Conversion:
                    operation = ((IConversionOperation)operation).Operand;
                    continue;
                case OperationKind.Parenthesized:
                    operation = ((IParenthesizedOperation)operation).Operand;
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
        HashSet<ISymbol>? result = null;
        // A property or indexer declaration with an expression body has no operation; its arrow clause has one.
        var root = function.Model.GetOperation(function.Syntax.Node) ??
            (function.Syntax.ExpressionBody is { } arrow ? function.Model.GetOperation(arrow) : null);
        if (root is not null)
            CollectEscaped(root, ref result);
        escaped = result ?? EmptySymbolSet;
        return escaped;
    }

    private static void CollectEscaped(IOperation operation, ref HashSet<ISymbol>? result)
    {
        switch (operation.Kind)
        {
            case OperationKind.Literal:
            case OperationKind.DefaultValue:
            case OperationKind.TypeOf:
            case OperationKind.SizeOf:
            case OperationKind.Discard:
            case OperationKind.LocalReference:
            case OperationKind.ParameterReference:
            case OperationKind.InstanceReference:
                return;
            case OperationKind.AddressOf:
                AddRoot(((IAddressOfOperation)operation).Reference, ref result);
                break;
            case OperationKind.Argument:
                if ((IArgumentOperation)operation is { Parameter.RefKind: not RefKind.None } argument)
                    AddRoot(argument.Value, ref result);
                break;
            case OperationKind.VariableDeclarator:
                if ((IVariableDeclaratorOperation)operation is { Symbol.RefKind: not RefKind.None, Initializer: { } initializer })
                    AddRoot(initializer.Value, ref result);
                break;
            case OperationKind.SimpleAssignment:
                if ((ISimpleAssignmentOperation)operation is { IsRef: true } assignment)
                    AddRoot(assignment.Value, ref result);
                break;
            case OperationKind.LocalFunction:
            case OperationKind.AnonymousFunction:
                CollectCapturedSymbols(operation, ref result);
                return;
        }
        foreach (var child in operation.ChildOperations)
            CollectEscaped(child, ref result);
    }

    private static void CollectCapturedSymbols(IOperation operation, ref HashSet<ISymbol>? result)
    {
        foreach (var child in operation.ChildOperations)
        {
            switch (child.Kind)
            {
                case OperationKind.LocalReference:
                    (result ??= new HashSet<ISymbol>(SymbolEqualityComparer.Default)).Add(((ILocalReferenceOperation)child).Local);
                    continue;
                case OperationKind.ParameterReference:
                    (result ??= new HashSet<ISymbol>(SymbolEqualityComparer.Default)).Add(((IParameterReferenceOperation)child).Parameter);
                    continue;
                case OperationKind.Literal:
                case OperationKind.DefaultValue:
                case OperationKind.TypeOf:
                case OperationKind.SizeOf:
                case OperationKind.Discard:
                case OperationKind.InstanceReference:
                    continue;
            }
            CollectCapturedSymbols(child, ref result);
        }
    }

    private static void AddRoot(IOperation operation, ref HashSet<ISymbol>? set)
    {
        while (operation.Kind == OperationKind.FieldReference &&
               (IFieldReferenceOperation)operation is { Instance: { Type.IsValueType: true } holder, Field.IsStatic: false })
        {
            operation = holder;
        }
        if (operation.Kind == OperationKind.Conditional &&
            (IConditionalOperation)operation is { IsRef: true, WhenFalse: { } whenFalse } conditional)
        {
            AddRoot(conditional.WhenTrue, ref set);
            AddRoot(whenFalse, ref set);
        }

        if (GetRootSymbol(operation) is { } symbol)
            (set ??= new HashSet<ISymbol>(SymbolEqualityComparer.Default)).Add(symbol);
    }

    private ref struct AccessBuilder
    {
        private ISymbol? singleReadLocal;
        private HashSet<ISymbol>? readLocals;
        private ISymbol? singleWrittenLocal;
        private HashSet<ISymbol>? writtenLocals;

        public bool ReadsMemory { get; set; }

        public bool WritesMemory { get; set; }

        public readonly ISymbol? PureSingleReadLocal =>
            !ReadsMemory && !WritesMemory &&
            singleWrittenLocal is null && writtenLocals is null &&
            readLocals is null
                ? singleReadLocal
                : null;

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
            if (ReferenceEquals(singleReadLocal, symbol) || SymbolEqualityComparer.Default.Equals(singleReadLocal, symbol))
                return;
            readLocals = new HashSet<ISymbol>(2, SymbolEqualityComparer.Default) { singleReadLocal, symbol };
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
            if (ReferenceEquals(singleWrittenLocal, symbol) || SymbolEqualityComparer.Default.Equals(singleWrittenLocal, symbol))
                return;
            writtenLocals = new HashSet<ISymbol>(2, SymbolEqualityComparer.Default) { singleWrittenLocal, symbol };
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
