using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.Semantics;

internal sealed partial class CudaMemoryWarningAnalysis
{
    private readonly record struct ThreadVaryingCandidate(ILocalSymbol Target, IOperation Value);
    private readonly record struct DependencyEdge(ILocalSymbol Target, int Next);

    private static void RecordThreadVaryingCandidate(IOperation node, ref List<ThreadVaryingCandidate>? candidates)
    {
        switch (node.Kind)
        {
            case OperationKind.VariableDeclarator:
                RecordDeclaratorThreadVaryingCandidate((IVariableDeclaratorOperation)node, ref candidates);
                break;
            case OperationKind.SimpleAssignment:
            case OperationKind.CompoundAssignment:
            case OperationKind.CoalesceAssignment:
            case OperationKind.DeconstructionAssignment:
                RecordAssignmentThreadVaryingCandidate((IAssignmentOperation)node, ref candidates);
                break;
        }
    }

    private static void RecordDeclaratorThreadVaryingCandidate(
        IVariableDeclaratorOperation declarator,
        ref List<ThreadVaryingCandidate>? candidates)
    {
        if (declarator.Initializer is { Value: { } init } && !IsTrivialNonVaryingValue(init))
        {
            candidates ??= new List<ThreadVaryingCandidate>(16);
            candidates.Add(new ThreadVaryingCandidate(declarator.Symbol, init));
        }
    }

    private static void RecordAssignmentThreadVaryingCandidate(
        IAssignmentOperation assignment,
        ref List<ThreadVaryingCandidate>? candidates)
    {
        if (UnwrapExpression(assignment.Target) is ILocalReferenceOperation target &&
            !IsTrivialNonVaryingValue(assignment.Value))
        {
            candidates ??= new List<ThreadVaryingCandidate>(16);
            candidates.Add(new ThreadVaryingCandidate(target.Local, assignment.Value));
        }
    }

    private static bool IsTrivialNonVaryingValue(IOperation value) =>
        IsTrivialNonVaryingKind(UnwrapExpression(value).Kind);

    private static void ResolveThreadVaryingLocals(
        List<ThreadVaryingCandidate> candidates,
        FunctionSharedContext shared)
    {
        var span = CollectionsMarshal.AsSpan(candidates);
        HashSet<ILocalSymbol>? varying = null;
        Queue<ILocalSymbol>? worklist = null;
        Dictionary<ILocalSymbol, int>? dependentHeads = null;
        List<DependencyEdge>? dependentEdges = null;
        Stack<IOperation>? traversalStack = null;
        List<ILocalSymbol>? candidateRefs = null;

        foreach (ref readonly var candidate in span)
        {
            if (varying is not null && varying.Contains(candidate.Target))
                continue;
            var unwrapped = UnwrapExpression(candidate.Value);
            if (unwrapped.Kind == OperationKind.LocalReference)
            {
                if (ResolveSimpleLocalCandidate(
                        ((ILocalReferenceOperation)unwrapped).Local,
                        candidate.Target,
                        varying,
                        ref dependentHeads,
                        ref dependentEdges))
                {
                    MarkVaryingLocal(candidate.Target, ref varying, ref worklist);
                }
                continue;
            }

            candidateRefs?.Clear();
            if (ScanCandidateValue(unwrapped, candidate.Target, varying, ref traversalStack, ref candidateRefs))
            {
                MarkVaryingLocal(candidate.Target, ref varying, ref worklist);
            }
            else if (candidateRefs is { Count: > 0 })
            {
                RecordDependencyEdges(ref dependentHeads, ref dependentEdges, candidateRefs, candidate.Target);
            }
        }

        if (varying is null)
            return;
        if (worklist is not null && dependentHeads is not null && dependentEdges is not null)
            PropagateThreadVaryingLocals(varying, worklist, dependentHeads, dependentEdges);
        shared.SetThreadVaryingLocals(varying);
    }

    private static void MarkVaryingLocal(
        ILocalSymbol target,
        ref HashSet<ILocalSymbol>? varying,
        ref Queue<ILocalSymbol>? worklist)
    {
        varying ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
        if (varying.Add(target))
        {
            worklist ??= new Queue<ILocalSymbol>();
            worklist.Enqueue(target);
        }
    }

    private static bool ResolveSimpleLocalCandidate(
        ILocalSymbol sourceLocal,
        ILocalSymbol target,
        HashSet<ILocalSymbol>? varying,
        ref Dictionary<ILocalSymbol, int>? dependentHeads,
        ref List<DependencyEdge>? dependentEdges)
    {
        if (varying is not null && varying.Contains(sourceLocal))
            return true;
        if (!SymbolEqualityComparer.Default.Equals(sourceLocal, target))
            AddDependencyEdge(sourceLocal, target, ref dependentHeads, ref dependentEdges);
        return false;
    }

    private static bool ScanCandidateValue(
        IOperation root,
        ILocalSymbol target,
        HashSet<ILocalSymbol>? varying,
        ref Stack<IOperation>? stack,
        ref List<ILocalSymbol>? referencedLocals)
    {
        stack ??= new Stack<IOperation>(16);
        stack.Clear();
        stack.Push(root);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (IsTrivialNonVaryingKind(node.Kind))
                continue;
            switch (node.Kind)
            {
                case OperationKind.LocalReference:
                    var local = ((ILocalReferenceOperation)node).Local;
                    if (varying is not null && varying.Contains(local))
                        return true;
                    if (!SymbolEqualityComparer.Default.Equals(local, target))
                    {
                        referencedLocals ??= new List<ILocalSymbol>(8);
                        referencedLocals.Add(local);
                    }
                    continue;
                case OperationKind.Conversion:
                    stack.Push(((IConversionOperation)node).Operand);
                    continue;
                case OperationKind.Parenthesized:
                    stack.Push(((IParenthesizedOperation)node).Operand);
                    continue;
                case OperationKind.Unary:
                    stack.Push(((IUnaryOperation)node).Operand);
                    continue;
                case OperationKind.Binary:
                    var binary = (IBinaryOperation)node;
                    stack.Push(binary.LeftOperand);
                    stack.Push(binary.RightOperand);
                    continue;
                case OperationKind.Argument:
                    stack.Push(((IArgumentOperation)node).Value);
                    continue;
                default:
                    if (ScanComplexCandidateNode(node, stack))
                        return true;
                    continue;
            }
        }
        return false;
    }

    private static bool IsTrivialNonVaryingKind(OperationKind kind) => kind switch
    {
        OperationKind.Literal or
        OperationKind.ParameterReference or
        OperationKind.InstanceReference or
        OperationKind.DefaultValue or
        OperationKind.SizeOf or
        OperationKind.TypeOf or
        OperationKind.NameOf or
        OperationKind.Discard => true,
        _ => false
    };

    private static bool ScanComplexCandidateNode(IOperation node, Stack<IOperation> stack)
    {
        switch (node.Kind)
        {
            case OperationKind.PropertyReference:
                var property = (IPropertyReferenceOperation)node;
                if (CudaEmissionPlan.IsThreadCoordinateMember(property.Property, property.Instance))
                    return true;
                if (property.Instance is not null)
                    stack.Push(property.Instance);
                foreach (var argument in property.Arguments)
                    stack.Push(argument.Value);
                return false;
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)node;
                if (field.Instance is IPropertyReferenceOperation parent &&
                    CudaEmissionPlan.IsThreadCoordinateProperty(parent.Property))
                {
                    return true;
                }
                if (field.Instance is not null)
                    stack.Push(field.Instance);
                return false;
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)node;
                if (CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                    functionCall.Name is "__lane_id" or "__warp_id")
                {
                    return true;
                }
                if (invocation.Instance is not null)
                    stack.Push(invocation.Instance);
                foreach (var argument in invocation.Arguments)
                    stack.Push(argument.Value);
                return false;
            default:
                foreach (var child in node.ChildOperations)
                    stack.Push(child);
                return false;
        }
    }

    private static void RecordDependencyEdges(
        ref Dictionary<ILocalSymbol, int>? dependentHeads,
        ref List<DependencyEdge>? dependentEdges,
        List<ILocalSymbol> referencedLocals,
        ILocalSymbol target)
    {
        foreach (ref readonly var source in CollectionsMarshal.AsSpan(referencedLocals))
            AddDependencyEdge(source, target, ref dependentHeads, ref dependentEdges);
    }

    private static void AddDependencyEdge(
        ILocalSymbol source,
        ILocalSymbol target,
        ref Dictionary<ILocalSymbol, int>? dependentHeads,
        ref List<DependencyEdge>? dependentEdges)
    {
        dependentHeads ??= new Dictionary<ILocalSymbol, int>(SymbolEqualityComparer.Default);
        dependentEdges ??= new List<DependencyEdge>(16);
        if (dependentHeads.TryGetValue(source, out var head))
        {
            if (ReferenceEquals(dependentEdges[head].Target, target))
                return;
        }
        else
        {
            head = -1;
        }
        dependentHeads[source] = dependentEdges.Count;
        dependentEdges.Add(new DependencyEdge(target, head));
    }

    private static void PropagateThreadVaryingLocals(
        HashSet<ILocalSymbol> varying,
        Queue<ILocalSymbol> worklist,
        Dictionary<ILocalSymbol, int> dependentHeads,
        List<DependencyEdge> dependentEdges)
    {
        var edges = CollectionsMarshal.AsSpan(dependentEdges);
        while (worklist.Count > 0)
        {
            var current = worklist.Dequeue();
            if (!dependentHeads.TryGetValue(current, out var index))
                continue;
            while (index >= 0)
            {
                ref readonly var edge = ref edges[index];
                if (varying.Add(edge.Target))
                    worklist.Enqueue(edge.Target);
                index = edge.Next;
            }
        }
    }

    private static bool HasDefaultClause(ISwitchOperation switchOperation)
    {
        foreach (var section in switchOperation.Cases)
        {
            foreach (var clause in section.Clauses)
            {
                if (clause is IDefaultCaseClauseOperation)
                    return true;
            }
        }
        return false;
    }

    private static ILocalSymbol? FindFirstDeadLocal(HashSet<ILocalSymbol> targets, HashSet<ILocalSymbol> deadLocals)
    {
        foreach (var target in targets)
        {
            if (deadLocals.Contains(target))
                return target;
        }
        return null;
    }

    private static IOperation? GetFirstChild(IOperation operation)
    {
        foreach (var child in operation.ChildOperations)
            return child;
        return null;
    }

    private static IArgumentOperation? FindArgumentByOrdinal(ImmutableArray<IArgumentOperation> arguments, int ordinal)
    {
        foreach (var argument in arguments)
        {
            if (argument.Parameter?.Ordinal == ordinal)
                return argument;
        }
        return null;
    }

    private static void CheckRaceOnRawPointerWrite(IOperation pointerArg, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        if (!IsGlobalPointerSource(pointerArg, state) && !IsSharedSource(pointerArg, state))
            return;
        if (IsThreadVarying(pointerArg, state))
            return;
        if (!state.Shared.TryAddReportedRace(pointerArg.Syntax.Span))
            return;
        state.Shared.AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            pointerArg.Syntax.GetLocation(),
            pointerArg.Syntax.ToString().Trim(),
            BuildRaceSuggestion(pointerArg, state)));
    }

    private void CheckRaceOnWrite(IOperation target, FunctionState state)
    {
        if (state.Function.Kind != CudaFunctionKind.Global || state.IsThreadGuarded)
            return;
        var unwrapped = UnwrapExpression(target);
        if (unwrapped.Kind == OperationKind.None &&
            CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            TryGetPointerElementParts(unwrapped, state, out var baseOp, out var idxOp))
        {
            if ((!IsGlobalPointerSource(baseOp, state) && !IsSharedSource(baseOp, state)) ||
                IsThreadVarying(idxOp, state) ||
                IsThreadVarying(baseOp, state))
            {
                return;
            }
        }
        else if (!IsGlobalOrSharedWriteTarget(unwrapped, state) || IsAddressThreadVarying(unwrapped, state))
        {
            return;
        }
        if (!state.Shared.TryAddReportedRace(target.Syntax.Span))
            return;
        state.Shared.AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.KernelDataRace,
            target.Syntax.GetLocation(),
            target.Syntax.ToString().Trim(),
            BuildRaceSuggestion(target, state)));
    }

    private bool IsGlobalOrSharedWriteTarget(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        switch (unwrapped.Kind)
        {
            case OperationKind.LocalReference:
                return state.IsSharedScalarLocal(((ILocalReferenceOperation)unwrapped).Local);
            case OperationKind.ArrayElementReference:
                var arrayRef = ((IArrayElementReferenceOperation)unwrapped).ArrayReference;
                return IsGlobalPointerSource(arrayRef, state) || IsSharedSource(arrayRef, state);
            case OperationKind.ImplicitIndexerReference:
                return ((IImplicitIndexerReferenceOperation)unwrapped).Instance is { } indexerInstance &&
                    (IsGlobalPointerSource(indexerInstance, state) || IsSharedSource(indexerInstance, state));
            case OperationKind.PropertyReference:
                return unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase } &&
                    (IsGlobalPointerSource(propBase, state) || IsSharedSource(propBase, state));
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)unwrapped;
                if (field.Instance is not { } instance)
                    return false;
                return CudaStorageAnalysis.IsPointerMember(field)
                    ? IsGlobalPointerSource(instance, state) || IsSharedSource(instance, state)
                    : IsGlobalOrSharedWriteTarget(instance, state);
            case OperationKind.Invocation:
                return (state.Shared.Capabilities & FunctionCapabilities.Uninitialized) != FunctionCapabilities.None &&
                    TryGetFunctionsSharedInfo(unwrapped, out _, out _);
            case OperationKind.None:
                if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
                    TryGetPointerElementBase(unwrapped, state, out var baseOp))
                {
                    return IsGlobalPointerSource(baseOp, state) || IsSharedSource(baseOp, state);
                }
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } operand &&
                    (IsGlobalPointerSource(operand, state) || IsSharedSource(operand, state));
            default:
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } fallbackOperand &&
                    (IsGlobalPointerSource(fallbackOperand, state) || IsSharedSource(fallbackOperand, state));
        }
    }

    private static bool IsGlobalPointerSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped.Kind)
        {
            case OperationKind.ParameterReference:
                var paramType = ((IParameterReferenceOperation)unwrapped).Parameter.Type;
                return paramType is IPointerTypeSymbol || IsViewOrSpanType(paramType);
            case OperationKind.LocalReference:
                return state.IsGlobalLocal(((ILocalReferenceOperation)unwrapped).Local);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)unwrapped;
                return binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract &&
                    (IsGlobalPointerSource(binary.LeftOperand, state) || IsGlobalPointerSource(binary.RightOperand, state));
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)unwrapped;
                return field.Instance is { } instance &&
                    !CudaStorageAnalysis.IsPointerMember(field) &&
                    IsGlobalPointerSource(instance, state);
            case OperationKind.ObjectCreation:
                var creation = (IObjectCreationOperation)unwrapped;
                return creation.Arguments.Length >= 1 &&
                    IsViewOrSpanType(creation.Type) &&
                    IsGlobalPointerSource(creation.Arguments[0].Value, state);
            default:
                return false;
        }
    }

    private static bool IsSharedSource(IOperation operation, FunctionState state)
    {
        if ((state.Shared.Capabilities & FunctionCapabilities.Uninitialized) == FunctionCapabilities.None)
            return false;
        var unwrapped = UnwrapExpression(operation);
        switch (unwrapped.Kind)
        {
            case OperationKind.LocalReference:
                var local = ((ILocalReferenceOperation)unwrapped).Local;
                return state.IsSharedLocal(local) || state.IsSharedViewLocal(local);
            case OperationKind.Invocation:
                return TryGetFunctionsSharedInfo(unwrapped, out _, out _);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)unwrapped;
                return binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract &&
                    (IsSharedSource(binary.LeftOperand, state) || IsSharedSource(binary.RightOperand, state));
            default:
                return false;
        }
    }

    private bool IsAddressThreadVarying(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        switch (unwrapped.Kind)
        {
            case OperationKind.None:
                if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
                    TryGetPointerElementParts(unwrapped, state, out var baseOp, out var idxOp))
                {
                    return IsThreadVarying(baseOp, state) || IsThreadVarying(idxOp, state);
                }
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } operand &&
                    IsThreadVarying(operand, state);
            case OperationKind.ArrayElementReference:
                var arrayElement = (IArrayElementReferenceOperation)unwrapped;
                return IsThreadVarying(arrayElement.ArrayReference, state) ||
                    HasThreadVaryingOperation(arrayElement.Indices, state);
            case OperationKind.ImplicitIndexerReference:
                var indexer = (IImplicitIndexerReferenceOperation)unwrapped;
                return (indexer.Instance is not null && IsThreadVarying(indexer.Instance, state)) ||
                    IsThreadVarying(indexer.Argument, state);
            case OperationKind.PropertyReference:
                return unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true } propIndexer &&
                    ((propIndexer.Instance is not null && IsThreadVarying(propIndexer.Instance, state)) ||
                     HasThreadVaryingArgument(propIndexer.Arguments, state));
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)unwrapped;
                if (field.Instance is not { } instance)
                    return false;
                return CudaStorageAnalysis.IsPointerMember(field)
                    ? IsThreadVarying(instance, state)
                    : IsAddressThreadVarying(instance, state);
            default:
                return CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
                    GetFirstChild(unwrapped) is { } fallbackOperand &&
                    IsThreadVarying(fallbackOperand, state);
        }
    }

    private static bool HasThreadVaryingOperation(ImmutableArray<IOperation> operations, FunctionState state)
    {
        foreach (var operation in operations)
        {
            if (IsThreadVarying(operation, state))
                return true;
        }
        return false;
    }

    private static bool HasThreadVaryingArgument(ImmutableArray<IArgumentOperation> arguments, FunctionState state)
    {
        foreach (var argument in arguments)
        {
            if (IsThreadVarying(argument.Value, state))
                return true;
        }
        return false;
    }

    private static bool IsThreadVarying(IOperation operation, FunctionState state)
    {
        if (IsTrivialNonVaryingKind(operation.Kind))
            return false;
        switch (operation.Kind)
        {
            case OperationKind.LocalReference:
                return state.Shared.IsThreadVaryingLocal(((ILocalReferenceOperation)operation).Local);
            case OperationKind.Conversion:
                return IsThreadVarying(((IConversionOperation)operation).Operand, state);
            case OperationKind.Parenthesized:
                return IsThreadVarying(((IParenthesizedOperation)operation).Operand, state);
            case OperationKind.Unary:
                return IsThreadVarying(((IUnaryOperation)operation).Operand, state);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                return IsThreadVarying(binary.LeftOperand, state) || IsThreadVarying(binary.RightOperand, state);
            case OperationKind.Argument:
                return IsThreadVarying(((IArgumentOperation)operation).Value, state);
            default:
                return IsComplexThreadVarying(operation, state);
        }
    }

    private static bool IsComplexThreadVarying(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.PropertyReference:
                var property = (IPropertyReferenceOperation)operation;
                return CudaEmissionPlan.IsThreadCoordinateMember(property.Property, property.Instance) ||
                    (property.Instance is not null && IsThreadVarying(property.Instance, state)) ||
                    HasThreadVaryingArgument(property.Arguments, state);
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)operation;
                if (field.Instance is IPropertyReferenceOperation parent &&
                    CudaEmissionPlan.IsThreadCoordinateProperty(parent.Property))
                {
                    return true;
                }
                return field.Instance is not null && IsThreadVarying(field.Instance, state);
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)operation;
                if (CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                    functionCall.Name is "__lane_id" or "__warp_id")
                {
                    return true;
                }
                return (invocation.Instance is not null && IsThreadVarying(invocation.Instance, state)) ||
                    HasThreadVaryingArgument(invocation.Arguments, state);
            default:
                foreach (var child in operation.ChildOperations)
                {
                    if (IsThreadVarying(child, state))
                        return true;
                }
                return false;
        }
    }

    private bool IsIntraBlockThreadVarying(IOperation operation, FunctionState state)
    {
        if (IsTrivialNonVaryingKind(operation.Kind))
            return false;
        switch (operation.Kind)
        {
            case OperationKind.LocalReference:
                return IsLocalIntraBlockVarying(((ILocalReferenceOperation)operation).Local, state);
            case OperationKind.Conversion:
                return IsIntraBlockThreadVarying(((IConversionOperation)operation).Operand, state);
            case OperationKind.Parenthesized:
                return IsIntraBlockThreadVarying(((IParenthesizedOperation)operation).Operand, state);
            case OperationKind.Unary:
                return IsIntraBlockThreadVarying(((IUnaryOperation)operation).Operand, state);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                return IsIntraBlockThreadVarying(binary.LeftOperand, state) ||
                    IsIntraBlockThreadVarying(binary.RightOperand, state);
            case OperationKind.Argument:
                return IsIntraBlockThreadVarying(((IArgumentOperation)operation).Value, state);
            default:
                return IsComplexIntraBlockThreadVarying(operation, state);
        }
    }

    private bool IsComplexIntraBlockThreadVarying(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.PropertyReference:
                var property = (IPropertyReferenceOperation)operation;
                return CudaEmissionPlan.IsIntraBlockThreadMember(property.Property, property.Instance) ||
                    (property.Instance is not null && IsIntraBlockThreadVarying(property.Instance, state)) ||
                    HasIntraBlockVaryingArgument(property.Arguments, state);
            case OperationKind.FieldReference:
                var field = (IFieldReferenceOperation)operation;
                if (field.Instance is IPropertyReferenceOperation parent &&
                    CudaEmissionPlan.IsIntraBlockThreadProperty(parent.Property))
                {
                    return true;
                }
                return field.Instance is not null && IsIntraBlockThreadVarying(field.Instance, state);
            case OperationKind.Invocation:
                var invocation = (IInvocationOperation)operation;
                if (CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                    string.Equals(functionCall.Name, "__lane_id", StringComparison.Ordinal))
                {
                    return true;
                }
                return (invocation.Instance is not null && IsIntraBlockThreadVarying(invocation.Instance, state)) ||
                    HasIntraBlockVaryingArgument(invocation.Arguments, state);
            default:
                foreach (var child in operation.ChildOperations)
                {
                    if (IsIntraBlockThreadVarying(child, state))
                        return true;
                }
                return false;
        }
    }

    private bool HasIntraBlockVaryingArgument(ImmutableArray<IArgumentOperation> arguments, FunctionState state)
    {
        foreach (var argument in arguments)
        {
            if (IsIntraBlockThreadVarying(argument.Value, state))
                return true;
        }
        return false;
    }

    private bool IsLocalIntraBlockVarying(ILocalSymbol local, FunctionState state)
    {
        if ((state.Shared.Capabilities & FunctionCapabilities.KernelRace) != FunctionCapabilities.None &&
            !state.Shared.IsThreadVaryingLocal(local))
        {
            return false;
        }
        var cache = state.Shared.GetIntraBlockVaryingCache();
        if (cache.TryGetValue(local, out var cached))
            return cached;

        cache[local] = false;
        var result = false;
        foreach (var reference in local.DeclaringSyntaxReferences)
        {
            if (reference.GetSyntax() is VariableDeclaratorSyntax { Initializer.Value: { } init } &&
                GetCachedOperation(init, state) is { } op &&
                IsIntraBlockThreadVarying(op, state))
            {
                result = true;
                break;
            }
        }
        cache[local] = result;
        return result;
    }

    private bool IsSingleThreadGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped.Kind != OperationKind.Binary)
            return false;
        var binary = (IBinaryOperation)unwrapped;
        return binary.OperatorKind switch
        {
            BinaryOperatorKind.ConditionalAnd =>
                IsSingleThreadGuard(binary.LeftOperand, state) || IsSingleThreadGuard(binary.RightOperand, state),
            BinaryOperatorKind.Equals =>
                (IsCanonicalSingleThreadIndex(binary.LeftOperand, state) && TryGetConstantInt(binary.RightOperand, out _)) ||
                (IsCanonicalSingleThreadIndex(binary.RightOperand, state) && TryGetConstantInt(binary.LeftOperand, out _)),
            BinaryOperatorKind.LessThan =>
                IsCanonicalSingleThreadIndex(binary.LeftOperand, state) &&
                TryGetConstantInt(binary.RightOperand, out var ltBound) &&
                ltBound == 1,
            BinaryOperatorKind.LessThanOrEqual =>
                IsCanonicalSingleThreadIndex(binary.LeftOperand, state) &&
                TryGetConstantInt(binary.RightOperand, out var leBound) &&
                leBound == 0,
            _ => false
        };
    }

    private bool IsSingleThreadDisqualifyingGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped.Kind == OperationKind.Binary)
        {
            var binary = (IBinaryOperation)unwrapped;
            return binary.OperatorKind switch
            {
                BinaryOperatorKind.ConditionalOr =>
                    IsSingleThreadDisqualifyingGuard(binary.LeftOperand, state) ||
                    IsSingleThreadDisqualifyingGuard(binary.RightOperand, state),
                BinaryOperatorKind.NotEquals =>
                    (IsCanonicalSingleThreadIndex(binary.LeftOperand, state) && TryGetConstantInt(binary.RightOperand, out _)) ||
                    (IsCanonicalSingleThreadIndex(binary.RightOperand, state) && TryGetConstantInt(binary.LeftOperand, out _)),
                BinaryOperatorKind.GreaterThan =>
                    IsCanonicalSingleThreadIndex(binary.LeftOperand, state) &&
                    TryGetConstantInt(binary.RightOperand, out var gtBound) &&
                    gtBound == 0,
                BinaryOperatorKind.GreaterThanOrEqual =>
                    IsCanonicalSingleThreadIndex(binary.LeftOperand, state) &&
                    TryGetConstantInt(binary.RightOperand, out var geBound) &&
                    geBound == 1,
                _ => false
            };
        }
        return unwrapped.Kind == OperationKind.Unary &&
            ((IUnaryOperation)unwrapped).OperatorKind == UnaryOperatorKind.Not &&
            IsSingleThreadGuard(((IUnaryOperation)unwrapped).Operand, state);
    }

    private bool IsCanonicalSingleThreadIndex(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped.Kind switch
        {
            OperationKind.LocalReference => IsLocalCanonicalSingleThreadIndex(((ILocalReferenceOperation)unwrapped).Local, state),
            OperationKind.Binary => IsCanonicalSingleThreadBinary((IBinaryOperation)unwrapped, state),
            OperationKind.PropertyReference or OperationKind.FieldReference or OperationKind.Invocation =>
                IsDirectIntraBlockThreadCoordinate(unwrapped),
            _ => false
        };
    }

    private static bool IsDirectIntraBlockThreadCoordinate(IOperation operation) => operation.Kind switch
    {
        OperationKind.PropertyReference =>
            CudaEmissionPlan.IsIntraBlockThreadMember(
                ((IPropertyReferenceOperation)operation).Property,
                ((IPropertyReferenceOperation)operation).Instance),
        OperationKind.FieldReference =>
            ((IFieldReferenceOperation)operation).Instance is IPropertyReferenceOperation parent &&
            CudaEmissionPlan.IsIntraBlockThreadProperty(parent.Property),
        OperationKind.Invocation =>
            CudaFunctionsMetadata.TryGetMethodCallPlan(((IInvocationOperation)operation).TargetMethod, out var functionCall) &&
            string.Equals(functionCall.Name, "__lane_id", StringComparison.Ordinal),
        _ => false
    };

    private bool IsLocalCanonicalSingleThreadIndex(ILocalSymbol local, FunctionState state)
    {
        if ((state.Shared.Capabilities & FunctionCapabilities.KernelRace) != FunctionCapabilities.None &&
            !state.Shared.IsThreadVaryingLocal(local))
        {
            return false;
        }
        var cache = state.Shared.GetCanonicalSingleThreadIndexCache();
        if (cache.TryGetValue(local, out var cached))
            return cached;

        cache[local] = false;
        var result = local.DeclaringSyntaxReferences.Length == 1 &&
            local.DeclaringSyntaxReferences[0].GetSyntax() is VariableDeclaratorSyntax { Initializer.Value: { } init } &&
            GetCachedOperation(init, state) is { } op &&
            IsCanonicalSingleThreadIndex(op, state) &&
            !GetMutatedLocals(state).Contains(local);
        cache[local] = result;
        return result;
    }

    private static HashSet<ILocalSymbol> GetMutatedLocals(FunctionState state)
    {
        if (state.Shared.MutatedLocals is { } cached)
            return cached;

        var filter = (state.Shared.Capabilities & FunctionCapabilities.KernelRace) != FunctionCapabilities.None
            ? state.Shared.ThreadVaryingLocals
            : null;
        var soleFilter = filter is not null ? state.Shared.SoleThreadVaryingLocal : null;
        HashSet<ILocalSymbol>? mutated = null;
        var syntax = state.Function.Syntax;
        var model = state.Function.Model;
        if (!syntax.GetFeatures(model).HasClosureOrDelegate)
        {
            foreach (var current in syntax.GetBodyOperations(model))
            {
                CollectMutatedLocalOperation(current, filter, soleFilter, ref mutated);
                if (filter is not null && mutated is not null && mutated.Count >= filter.Count)
                    break;
            }
        }
        else if (syntax.GetBodyRoot(model) is { } root)
        {
            CollectMutatedLocalsWithClosures(root, filter, soleFilter, ref mutated);
        }
        var result = mutated ?? EmptyLocalSet;
        state.Shared.MutatedLocals = result;
        return result;
    }

    private static void CollectMutatedLocalsWithClosures(
        IOperation root,
        HashSet<ILocalSymbol>? filter,
        ILocalSymbol? soleFilter,
        ref HashSet<ILocalSymbol>? mutated)
    {
        var stack = new Stack<IOperation>(InitialWalkStackCapacity);
        stack.Push(root);
        while (stack.Count > 0)
        {
            var current = stack.Pop();
            CollectMutatedLocalOperation(current, filter, soleFilter, ref mutated);
            if (filter is not null && mutated is not null && mutated.Count >= filter.Count)
                break;
            if (IsLeafOperationKind(current.Kind))
                continue;
            foreach (var child in current.ChildOperations)
                stack.Push(child);
        }
    }

    private static void CollectMutatedLocalOperation(
        IOperation operation,
        HashSet<ILocalSymbol>? filter,
        ILocalSymbol? soleFilter,
        ref HashSet<ILocalSymbol>? mutated)
    {
        switch (operation.Kind)
        {
            case OperationKind.SimpleAssignment:
            case OperationKind.CompoundAssignment:
            case OperationKind.CoalesceAssignment:
            case OperationKind.DeconstructionAssignment:
                AddMutatedLocalTarget(((IAssignmentOperation)operation).Target, filter, soleFilter, ref mutated);
                break;
            case OperationKind.Increment:
            case OperationKind.Decrement:
                AddMutatedLocalTarget(((IIncrementOrDecrementOperation)operation).Target, filter, soleFilter, ref mutated);
                break;
            case OperationKind.AddressOf:
                AddMutatedLocalTarget(((IAddressOfOperation)operation).Reference, filter, soleFilter, ref mutated);
                break;
            case OperationKind.Argument:
                var argument = (IArgumentOperation)operation;
                if (argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out ||
                    (argument.Syntax is ArgumentSyntax argSyntax &&
                     argSyntax.RefKindKeyword.Kind() is SyntaxKind.RefKeyword or SyntaxKind.OutKeyword))
                {
                    AddMutatedLocalTarget(argument.Value, filter, soleFilter, ref mutated);
                }
                break;
            case OperationKind.LocalReference:
                var localRef = (ILocalReferenceOperation)operation;
                if (MatchesMutatedFilter(localRef.Local, filter, soleFilter) &&
                    IsRefExpressionOperand(localRef))
                {
                    mutated ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                    _ = mutated.Add(localRef.Local);
                }
                break;
        }
    }

    private static void AddMutatedLocalTarget(
        IOperation target,
        HashSet<ILocalSymbol>? filter,
        ILocalSymbol? soleFilter,
        ref HashSet<ILocalSymbol>? mutated)
    {
        while (target is IParenthesizedOperation parenthesized)
            target = parenthesized.Operand;
        if (target is ILocalReferenceOperation localRef &&
            MatchesMutatedFilter(localRef.Local, filter, soleFilter))
        {
            mutated ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
            _ = mutated.Add(localRef.Local);
        }
    }

    private static bool MatchesMutatedFilter(
        ILocalSymbol local,
        HashSet<ILocalSymbol>? filter,
        ILocalSymbol? soleFilter)
    {
        if (soleFilter is not null)
        {
            return ReferenceEquals(local, soleFilter) ||
                (string.Equals(local.Name, soleFilter.Name, StringComparison.Ordinal) &&
                 SymbolEqualityComparer.Default.Equals(local, soleFilter));
        }
        return filter is null || filter.Contains(local);
    }

    private static bool IsRefExpressionOperand(ILocalReferenceOperation localRef)
    {
        var syntax = localRef.Syntax;
        if (syntax is RefExpressionSyntax)
            return true;
        while (syntax.Parent is ParenthesizedExpressionSyntax parenthesized)
            syntax = parenthesized;
        return syntax.Parent is RefExpressionSyntax;
    }

    private bool IsCanonicalSingleThreadBinary(IBinaryOperation binary, FunctionState state)
    {
        if (binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
        {
            var leftCanonical = IsCanonicalSingleThreadIndex(binary.LeftOperand, state);
            var rightCanonical = IsCanonicalSingleThreadIndex(binary.RightOperand, state);
            if (leftCanonical && rightCanonical)
                return true;
            if (leftCanonical)
                return !IsIntraBlockThreadVarying(binary.RightOperand, state);
            if (rightCanonical)
                return !IsIntraBlockThreadVarying(binary.LeftOperand, state);
            return false;
        }
        if (binary.OperatorKind == BinaryOperatorKind.Multiply)
        {
            var leftCanonical = IsCanonicalSingleThreadIndex(binary.LeftOperand, state);
            var rightCanonical = IsCanonicalSingleThreadIndex(binary.RightOperand, state);
            if (leftCanonical && !rightCanonical)
                return !IsIntraBlockThreadVarying(binary.RightOperand, state) && !IsConstantZero(binary.RightOperand);
            if (rightCanonical && !leftCanonical)
                return !IsIntraBlockThreadVarying(binary.LeftOperand, state) && !IsConstantZero(binary.LeftOperand);
            return false;
        }
        return false;
    }

    private static bool IsConstantZero(IOperation operation) =>
        (TryGetConstantInt(operation, out var value) && value == 0) ||
        (TryGetConstantInt(UnwrapExpression(operation), out var unwrappedValue) && unwrappedValue == 0);

    private static bool HasOnlySingleValueClauses(ISwitchCaseOperation section)
    {
        if (section.Clauses.Length == 0)
            return false;
        foreach (var clause in section.Clauses)
        {
            if (clause is not ISingleValueCaseClauseOperation)
                return false;
        }
        return true;
    }

    private static string BuildRaceSuggestion(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (unwrapped is ILocalReferenceOperation localRef && state.IsSharedScalarLocal(localRef.Local))
            return "Let one thread write, or use a function such as atomicAdd";
        var indexExpression = state.Shared.GetUsesFunctionsSyntax(state.Function.Syntax.Node)
            ? "CudaCalls.threadIdx.x"
            : "threadIdx.x";
        if (target.Syntax is ElementAccessExpressionSyntax element)
            return $"Write to '{element.Expression}[{indexExpression}]', let one thread write, or use a function such as atomicAdd";
        if (target.Syntax is PrefixUnaryExpressionSyntax prefix && prefix.IsKind(SyntaxKind.PointerIndirectionExpression))
            return $"Write to '{prefix.Operand}[{indexExpression}]', let one thread write, or use a function such as atomicAdd";
        return $"Write to a per-thread element using {indexExpression}, let one thread write, or use a function such as atomicAdd";
    }

    private void CheckMisalignedCast(IOperation operation, FunctionState state)
    {
        if (operation is not IConversionOperation { Type: IPointerTypeSymbol targetPointer } conversion ||
            conversion.IsImplicit)
        {
            return;
        }
        if (!TryGetTypeLayout(targetPointer.PointedAtType, out _, out var targetAlign) || targetAlign <= 1)
            return;
        if (ResolvePointerAlignment(conversion.Operand, state) is not { } info)
            return;
        var remainder = ((info.Offset % targetAlign) + targetAlign) % targetAlign;
        if (remainder == 0 || !state.Shared.TryAddReportedMisaligned(conversion.Syntax.Span))
            return;

        state.Shared.AddDiagnostic(Diagnostic.Create(
            CudaDiagnostics.MisalignedPointerCast,
            conversion.Syntax.GetLocation(),
            conversion.Operand.Syntax.ToString().Trim(),
            targetPointer.ToDisplayString(SymbolDisplayFormat.MinimallyQualifiedFormat),
            targetAlign,
            info.Offset,
            info.BaseAlignment));
    }

    private AlignmentInfo? ResolvePointerAlignment(IOperation operation, FunctionState state)
    {
        switch (operation.Kind)
        {
            case OperationKind.Parenthesized:
                return ResolvePointerAlignment(((IParenthesizedOperation)operation).Operand, state);
            case OperationKind.Conversion:
                var conversion = (IConversionOperation)operation;
                return conversion.Type is IPointerTypeSymbol || conversion.Operand.Type is IPointerTypeSymbol
                    ? ResolvePointerAlignment(conversion.Operand, state)
                    : null;
            case OperationKind.LocalReference:
                return ResolveLocalAlignment(((ILocalReferenceOperation)operation).Local, state);
            case OperationKind.ParameterReference:
                return ((IParameterReferenceOperation)operation).Parameter.Type is IPointerTypeSymbol paramPtr &&
                    TryGetTypeLayout(paramPtr.PointedAtType, out _, out var paramAlign)
                    ? new AlignmentInfo(paramAlign, 0)
                    : null;
            case OperationKind.AddressOf:
                return ResolveAddressAlignment(((IAddressOfOperation)operation).Reference, state);
            case OperationKind.Binary:
                var binary = (IBinaryOperation)operation;
                return binary.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract
                    ? ResolveBinaryAlignment(binary, state)
                    : null;
            default:
                return null;
        }
    }

    private AlignmentInfo? ResolveLocalAlignment(ILocalSymbol local, FunctionState state)
    {
        if (state.TryGetAlignment(local, out var existing))
            return existing;
        if (local.Type is IPointerTypeSymbol localPtr &&
            TryGetTypeLayout(localPtr.PointedAtType, out _, out var localAlign))
        {
            return new AlignmentInfo(localAlign, 0);
        }
        return null;
    }

    private AlignmentInfo? ResolveAddressAlignment(IOperation reference, FunctionState state)
    {
        if (CudaStorageAnalysis.IsPointerElement(reference) &&
            TryGetPointerElementParts(reference, state, out var baseOp, out var idxOp) &&
            baseOp.Type is IPointerTypeSymbol basePtr &&
            TryGetTypeLayout(basePtr.PointedAtType, out var elemSize, out _) &&
            TryGetConstantInt(idxOp, out var index) &&
            ResolvePointerAlignment(baseOp, state) is { } baseInfo)
        {
            return baseInfo with { Offset = baseInfo.Offset + (index * elemSize) };
        }
        return null;
    }

    private AlignmentInfo? ResolveBinaryAlignment(IBinaryOperation binary, FunctionState state)
    {
        if (ResolvePointerAlignment(binary.LeftOperand, state) is { } leftInfo &&
            TryGetConstantInt(binary.RightOperand, out var rightOffset))
        {
            var scale = GetPointerStride(binary.LeftOperand);
            var delta = (binary.OperatorKind == BinaryOperatorKind.Subtract ? -rightOffset : rightOffset) * scale;
            return leftInfo with { Offset = leftInfo.Offset + delta };
        }
        if (binary.OperatorKind == BinaryOperatorKind.Add &&
            ResolvePointerAlignment(binary.RightOperand, state) is { } rightInfo &&
            TryGetConstantInt(binary.LeftOperand, out var leftOffset))
        {
            var scale = GetPointerStride(binary.RightOperand);
            return rightInfo with { Offset = rightInfo.Offset + (leftOffset * scale) };
        }
        return null;
    }

    private int GetPointerStride(IOperation operand)
    {
        while (operand is IParenthesizedOperation parenthesized)
            operand = parenthesized.Operand;
        if (operand.Type is IPointerTypeSymbol pointer &&
            TryGetTypeLayout(pointer.PointedAtType, out var size, out _))
        {
            return size;
        }
        return 1;
    }

    private static bool IsViewOrSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol { SpecialType: SpecialType.None } named &&
        named.Name is "Span" or "ReadOnlySpan";

    private sealed partial class FunctionState
    {
        public FunctionState Clone()
        {
            if (populatedMask == 0)
            {
                return new FunctionState(Shared)
                {
                    IsThreadGuarded = IsThreadGuarded,
                    ScopeDepth = ScopeDepth,
                    currentScope = currentScope,
                    version = version
                };
            }
            sharedMask |= populatedMask;
            return new FunctionState(Shared)
            {
                IsThreadGuarded = IsThreadGuarded,
                ScopeDepth = ScopeDepth,
                currentScope = currentScope,
                version = version,
                knownLengths = knownLengths,
                alignments = alignments,
                aliases = aliases,
                uninitializedKeys = uninitializedKeys,
                initializedKeys = initializedKeys,
                pendingBarrierInitKeys = pendingBarrierInitKeys,
                pointsTo = pointsTo,
                deadLocals = deadLocals,
                danglingLocals = danglingLocals,
                sharedLocals = sharedLocals,
                sharedScalarLocals = sharedScalarLocals,
                sharedViewLocals = sharedViewLocals,
                globalLocals = globalLocals,
                sharedMask = populatedMask,
                populatedMask = populatedMask
            };
        }

        public void Adopt(FunctionState other)
        {
            IsThreadGuarded = other.IsThreadGuarded;
            ScopeDepth = other.ScopeDepth;
            currentScope = other.currentScope;
            version = other.version;
            knownLengths = other.knownLengths;
            alignments = other.alignments;
            aliases = other.aliases;
            uninitializedKeys = other.uninitializedKeys;
            initializedKeys = other.initializedKeys;
            pendingBarrierInitKeys = other.pendingBarrierInitKeys;
            pointsTo = other.pointsTo;
            deadLocals = other.deadLocals;
            danglingLocals = other.danglingLocals;
            sharedLocals = other.sharedLocals;
            sharedScalarLocals = other.sharedScalarLocals;
            sharedViewLocals = other.sharedViewLocals;
            globalLocals = other.globalLocals;
            sharedMask = other.sharedMask;
            populatedMask = other.populatedMask;
            other.sharedMask = other.populatedMask;
        }

        public void JoinWith(FunctionState other)
        {
            IsThreadGuarded = IsThreadGuarded && other.IsThreadGuarded;
            ScopeDepth = Math.Min(ScopeDepth, other.ScopeDepth);
            currentScope = JoinScopeFrames(currentScope, other.currentScope);
            var unionMask = populatedMask | other.populatedMask;
            if (unionMask == 0)
                return;
            if (version == other.version)
            {
                sharedMask |= populatedMask;
                other.sharedMask |= other.populatedMask;
                return;
            }
            JoinCollections(this, other, this, unionMask);
        }

        public static FunctionState Join(FunctionState left, FunctionState right)
        {
            var unionMask = left.populatedMask | right.populatedMask;
            if (unionMask != 0 && left.version == right.version)
            {
                var cloned = left.Clone();
                cloned.IsThreadGuarded = left.IsThreadGuarded && right.IsThreadGuarded;
                cloned.ScopeDepth = Math.Min(left.ScopeDepth, right.ScopeDepth);
                cloned.currentScope = JoinScopeFrames(left.currentScope, right.currentScope);
                right.sharedMask |= right.populatedMask;
                return cloned;
            }
            var joined = new FunctionState(left.Shared)
            {
                IsThreadGuarded = left.IsThreadGuarded && right.IsThreadGuarded,
                ScopeDepth = Math.Min(left.ScopeDepth, right.ScopeDepth),
                currentScope = JoinScopeFrames(left.currentScope, right.currentScope)
            };
            if (unionMask != 0)
                JoinCollections(left, right, joined, unionMask);
            return joined;
        }

        private static void JoinCollections(
            FunctionState left,
            FunctionState right,
            FunctionState target,
            int unionMask)
        {
            var leftShared = left.sharedMask;
            var rightShared = right.sharedMask;
            var joinedShared = 0;
            var joinedPopulated = 0;

            JoinPointerMaps(left, right, target, unionMask, ref leftShared, ref rightShared, ref joinedShared, ref joinedPopulated);
            JoinInitializationMaps(left, right, target, unionMask, ref leftShared, ref rightShared, ref joinedShared, ref joinedPopulated);
            JoinLifetimeMaps(left, right, target, unionMask, ref leftShared, ref rightShared, ref joinedShared, ref joinedPopulated);
            JoinAddressSpaceSets(left, right, target, unionMask, ref leftShared, ref rightShared, ref joinedShared, ref joinedPopulated);

            if (!ReferenceEquals(left, target))
                left.sharedMask = leftShared;
            right.sharedMask = rightShared;
            target.sharedMask = joinedShared;
            target.populatedMask = joinedPopulated;
            target.version = target.Shared.NextStateVersion();
        }

        private static void JoinPointerMaps(
            FunctionState left,
            FunctionState right,
            FunctionState target,
            int unionMask,
            ref int leftShared,
            ref int rightShared,
            ref int joinedShared,
            ref int joinedPopulated)
        {
            if ((unionMask & SharedKnownLengths) != 0)
            {
                target.knownLengths = IntersectEqual(
                    left.knownLengths, right.knownLengths, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedKnownLengths, ref joinedShared);
                if (target.knownLengths is not null)
                    joinedPopulated |= SharedKnownLengths;
            }
            if ((unionMask & SharedAlignments) != 0)
            {
                target.alignments = IntersectEqual(
                    left.alignments, right.alignments, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedAlignments, ref joinedShared);
                if (target.alignments is not null)
                    joinedPopulated |= SharedAlignments;
            }
            if ((unionMask & SharedAliases) != 0)
            {
                target.aliases = IntersectEqual(
                    left.aliases, right.aliases, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedAliases, ref joinedShared);
                if (target.aliases is not null)
                    joinedPopulated |= SharedAliases;
            }
        }

        private static void JoinInitializationMaps(
            FunctionState left,
            FunctionState right,
            FunctionState target,
            int unionMask,
            ref int leftShared,
            ref int rightShared,
            ref int joinedShared,
            ref int joinedPopulated)
        {
            if ((unionMask & SharedUninitializedKeys) != 0)
            {
                target.uninitializedKeys = UnionDictionary(
                    left.uninitializedKeys, right.uninitializedKeys, null,
                    ref leftShared, ref rightShared, SharedUninitializedKeys, ref joinedShared);
                if (target.uninitializedKeys is not null)
                    joinedPopulated |= SharedUninitializedKeys;
            }
            if ((unionMask & SharedInitializedKeys) != 0)
            {
                target.initializedKeys = IntersectSet(
                    left.initializedKeys, right.initializedKeys,
                    ref leftShared, ref rightShared, SharedInitializedKeys, ref joinedShared);
                if (target.initializedKeys is not null)
                    joinedPopulated |= SharedInitializedKeys;
            }
            if ((unionMask & SharedPendingBarrierInitKeys) != 0)
            {
                target.pendingBarrierInitKeys = IntersectSet(
                    left.pendingBarrierInitKeys, right.pendingBarrierInitKeys,
                    ref leftShared, ref rightShared, SharedPendingBarrierInitKeys, ref joinedShared);
                if (target.pendingBarrierInitKeys is not null)
                    joinedPopulated |= SharedPendingBarrierInitKeys;
            }
        }

        private static void JoinLifetimeMaps(
            FunctionState left,
            FunctionState right,
            FunctionState target,
            int unionMask,
            ref int leftShared,
            ref int rightShared,
            ref int joinedShared,
            ref int joinedPopulated)
        {
            if ((unionMask & SharedPointsTo) != 0)
            {
                target.pointsTo = UnionTargetSets(
                    left.pointsTo, right.pointsTo,
                    ref leftShared, ref rightShared, SharedPointsTo, ref joinedShared);
                if (target.pointsTo is not null)
                    joinedPopulated |= SharedPointsTo;
            }
            if ((unionMask & SharedDeadLocals) != 0)
            {
                target.deadLocals = UnionSet(
                    left.deadLocals, right.deadLocals,
                    ref leftShared, ref rightShared, SharedDeadLocals, ref joinedShared);
                if (target.deadLocals is not null)
                    joinedPopulated |= SharedDeadLocals;
            }
            if ((unionMask & SharedDanglingLocals) != 0)
            {
                target.danglingLocals = UnionDictionary(
                    left.danglingLocals, right.danglingLocals, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedDanglingLocals, ref joinedShared);
                if (target.danglingLocals is not null)
                    joinedPopulated |= SharedDanglingLocals;
            }
        }

        private static void JoinAddressSpaceSets(
            FunctionState left,
            FunctionState right,
            FunctionState target,
            int unionMask,
            ref int leftShared,
            ref int rightShared,
            ref int joinedShared,
            ref int joinedPopulated)
        {
            if ((unionMask & SharedSharedLocals) != 0)
            {
                target.sharedLocals = UnionSet(
                    left.sharedLocals, right.sharedLocals,
                    ref leftShared, ref rightShared, SharedSharedLocals, ref joinedShared);
                if (target.sharedLocals is not null)
                    joinedPopulated |= SharedSharedLocals;
            }
            if ((unionMask & SharedSharedScalarLocals) != 0)
            {
                target.sharedScalarLocals = UnionSet(
                    left.sharedScalarLocals, right.sharedScalarLocals,
                    ref leftShared, ref rightShared, SharedSharedScalarLocals, ref joinedShared);
                if (target.sharedScalarLocals is not null)
                    joinedPopulated |= SharedSharedScalarLocals;
            }
            if ((unionMask & SharedSharedViewLocals) != 0)
            {
                target.sharedViewLocals = UnionSet(
                    left.sharedViewLocals, right.sharedViewLocals,
                    ref leftShared, ref rightShared, SharedSharedViewLocals, ref joinedShared);
                if (target.sharedViewLocals is not null)
                    joinedPopulated |= SharedSharedViewLocals;
            }
            if ((unionMask & SharedGlobalLocals) != 0)
            {
                target.globalLocals = UnionSet(
                    left.globalLocals, right.globalLocals,
                    ref leftShared, ref rightShared, SharedGlobalLocals, ref joinedShared);
                if (target.globalLocals is not null)
                    joinedPopulated |= SharedGlobalLocals;
            }
        }

        private static ScopeFrame? JoinScopeFrames(ScopeFrame? left, ScopeFrame? right)
        {
            if (ReferenceEquals(left, right))
                return left;
            while (left is not null && right is not null)
            {
                if (ReferenceEquals(left, right))
                    return left;
                if (left.Length > right.Length)
                    left = left.Parent;
                else if (right.Length > left.Length)
                    right = right.Parent;
                else
                {
                    left = left.Parent;
                    right = right.Parent;
                }
            }
            return null;
        }

        private static HashSet<object>? IntersectSet(
            HashSet<object>? left,
            HashSet<object>? right,
            ref int leftShared,
            ref int rightShared,
            int slot,
            ref int joinedShared)
        {
            if (ReferenceEquals(left, right))
            {
                if (left is not null)
                {
                    leftShared |= slot;
                    rightShared |= slot;
                    joinedShared |= slot;
                }
                return left;
            }
            if (left is null || left.Count == 0 || right is null || right.Count == 0)
                return null;
            HashSet<object>? result = null;
            var (smaller, larger) = left.Count <= right.Count ? (left, right) : (right, left);
            foreach (var item in smaller)
            {
                if (larger.Contains(item))
                {
                    result ??= new HashSet<object>(smaller.Count);
                    result.Add(item);
                }
            }
            return result;
        }

        private static Dictionary<TKey, TValue>? IntersectEqual<TKey, TValue>(
            Dictionary<TKey, TValue>? left,
            Dictionary<TKey, TValue>? right,
            IEqualityComparer<TKey> comparer,
            ref int leftShared,
            ref int rightShared,
            int slot,
            ref int joinedShared) where TKey : notnull
        {
            if (ReferenceEquals(left, right))
            {
                if (left is not null)
                {
                    leftShared |= slot;
                    rightShared |= slot;
                    joinedShared |= slot;
                }
                return left;
            }
            if (left is null || left.Count == 0 || right is null || right.Count == 0)
                return null;
            Dictionary<TKey, TValue>? result = null;
            foreach (var (key, value) in left)
            {
                if (right.TryGetValue(key, out var otherValue) &&
                    EqualityComparer<TValue>.Default.Equals(value, otherValue))
                {
                    result ??= new Dictionary<TKey, TValue>(comparer);
                    result[key] = value;
                }
            }
            return result;
        }

        private static Dictionary<TKey, TValue>? UnionDictionary<TKey, TValue>(
            Dictionary<TKey, TValue>? left,
            Dictionary<TKey, TValue>? right,
            IEqualityComparer<TKey>? comparer,
            ref int leftShared,
            ref int rightShared,
            int slot,
            ref int joinedShared) where TKey : notnull
        {
            if (ReferenceEquals(left, right))
            {
                if (left is not null)
                {
                    leftShared |= slot;
                    rightShared |= slot;
                    joinedShared |= slot;
                }
                return left;
            }
            if (left is null || left.Count == 0)
            {
                if (right is null || right.Count == 0)
                    return null;
                rightShared |= slot;
                joinedShared |= slot;
                return right;
            }
            if (right is null || right.Count == 0)
            {
                leftShared |= slot;
                joinedShared |= slot;
                return left;
            }
            var result = new Dictionary<TKey, TValue>(left, comparer);
            foreach (var (key, value) in right)
                result.TryAdd(key, value);
            return result;
        }

        private static HashSet<ILocalSymbol>? UnionSet(
            HashSet<ILocalSymbol>? left,
            HashSet<ILocalSymbol>? right,
            ref int leftShared,
            ref int rightShared,
            int slot,
            ref int joinedShared)
        {
            if (ReferenceEquals(left, right))
            {
                if (left is not null)
                {
                    leftShared |= slot;
                    rightShared |= slot;
                    joinedShared |= slot;
                }
                return left;
            }
            if (left is null || left.Count == 0)
            {
                if (right is null || right.Count == 0)
                    return null;
                rightShared |= slot;
                joinedShared |= slot;
                return right;
            }
            if (right is null || right.Count == 0)
            {
                leftShared |= slot;
                joinedShared |= slot;
                return left;
            }
            var result = new HashSet<ILocalSymbol>(left, SymbolEqualityComparer.Default);
            result.UnionWith(right);
            return result;
        }

        private static Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>? UnionTargetSets(
            Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>? left,
            Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>? right,
            ref int leftShared,
            ref int rightShared,
            int slot,
            ref int joinedShared)
        {
            if (ReferenceEquals(left, right))
            {
                if (left is not null)
                {
                    leftShared |= slot;
                    rightShared |= slot;
                    joinedShared |= slot;
                }
                return left;
            }
            if (left is null || left.Count == 0)
            {
                if (right is null || right.Count == 0)
                    return null;
                rightShared |= slot;
                joinedShared |= slot;
                return right;
            }
            if (right is null || right.Count == 0)
            {
                leftShared |= slot;
                joinedShared |= slot;
                return left;
            }
            var result = new Dictionary<ILocalSymbol, HashSet<ILocalSymbol>>(left, SymbolEqualityComparer.Default);
            foreach (var (key, targets) in right)
            {
                if (!result.TryGetValue(key, out var existing))
                {
                    result[key] = targets;
                }
                else if (!ReferenceEquals(existing, targets))
                {
                    var merged = new HashSet<ILocalSymbol>(existing, SymbolEqualityComparer.Default);
                    merged.UnionWith(targets);
                    result[key] = merged;
                }
            }
            return result;
        }
    }
}
