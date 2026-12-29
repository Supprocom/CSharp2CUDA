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

    private static void RecordThreadVaryingCandidate(IOperation node, ref List<ThreadVaryingCandidate>? candidates)
    {
        switch (node)
        {
            case IVariableDeclaratorOperation declarator when declarator.Initializer is { Value: { } init }:
                candidates ??= [];
                candidates.Add(new ThreadVaryingCandidate(declarator.Symbol, init));
                break;
            case IAssignmentOperation assignment when UnwrapExpression(assignment.Target) is ILocalReferenceOperation target:
                candidates ??= [];
                candidates.Add(new ThreadVaryingCandidate(target.Local, assignment.Value));
                break;
        }
    }

    private static void ResolveThreadVaryingLocals(
        List<ThreadVaryingCandidate> candidates,
        FunctionSharedContext shared)
    {
        var span = CollectionsMarshal.AsSpan(candidates);
        HashSet<ILocalSymbol>? varying = null;
        Queue<ILocalSymbol>? worklist = null;
        Dictionary<ILocalSymbol, List<ILocalSymbol>>? dependents = null;
        var traversalStack = new Stack<IOperation>(16);
        var candidateRefs = new List<ILocalSymbol>(8);

        foreach (ref readonly var candidate in span)
        {
            if (varying is not null && varying.Contains(candidate.Target))
                continue;
            candidateRefs.Clear();
            if (ScanCandidateValue(candidate.Value, candidate.Target, varying, traversalStack, candidateRefs))
            {
                varying ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                if (varying.Add(candidate.Target))
                {
                    worklist ??= new Queue<ILocalSymbol>();
                    worklist.Enqueue(candidate.Target);
                }
            }
            else if (candidateRefs.Count > 0)
            {
                dependents ??= new Dictionary<ILocalSymbol, List<ILocalSymbol>>(SymbolEqualityComparer.Default);
                RecordDependencyEdges(dependents, candidateRefs, candidate.Target);
            }
        }

        if (varying is null)
            return;
        if (worklist is not null && dependents is not null)
            PropagateThreadVaryingLocals(varying, worklist, dependents);
        shared.SetThreadVaryingLocals(varying);
    }

    private static bool ScanCandidateValue(
        IOperation root,
        ILocalSymbol target,
        HashSet<ILocalSymbol>? varying,
        Stack<IOperation> stack,
        List<ILocalSymbol> referencedLocals)
    {
        stack.Clear();
        stack.Push(root);
        while (stack.Count > 0)
        {
            var node = stack.Pop();
            if (IsDirectThreadVaryingNode(node))
                return true;
            if (node is ILocalReferenceOperation localRef)
            {
                if (varying is not null && varying.Contains(localRef.Local))
                    return true;
                if (!SymbolEqualityComparer.Default.Equals(localRef.Local, target))
                    referencedLocals.Add(localRef.Local);
            }
            foreach (var child in node.ChildOperations)
                stack.Push(child);
        }
        return false;
    }

    private static void RecordDependencyEdges(
        Dictionary<ILocalSymbol, List<ILocalSymbol>> dependents,
        List<ILocalSymbol> referencedLocals,
        ILocalSymbol target)
    {
        foreach (ref readonly var source in CollectionsMarshal.AsSpan(referencedLocals))
        {
            if (!dependents.TryGetValue(source, out var list))
            {
                list = [];
                dependents[source] = list;
            }
            list.Add(target);
        }
    }

    private static void PropagateThreadVaryingLocals(
        HashSet<ILocalSymbol> varying,
        Queue<ILocalSymbol> worklist,
        Dictionary<ILocalSymbol, List<ILocalSymbol>> dependents)
    {
        while (worklist.Count > 0)
        {
            var current = worklist.Dequeue();
            if (!dependents.TryGetValue(current, out var targets))
                continue;
            foreach (ref readonly var dependent in CollectionsMarshal.AsSpan(targets))
            {
                if (varying.Add(dependent))
                    worklist.Enqueue(dependent);
            }
        }
    }

    private static bool IsDirectThreadVaryingNode(IOperation node) => node switch
    {
        IPropertyReferenceOperation property
            when CudaEmissionPlan.IsThreadCoordinateMember(property.Property, property.Instance) => true,
        IFieldReferenceOperation field
            when field.Instance is IPropertyReferenceOperation parent &&
                 CudaEmissionPlan.IsThreadCoordinateProperty(parent.Property) => true,
        IInvocationOperation invocation
            when CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                 functionCall.Name is "__lane_id" or "__warp_id" => true,
        _ => false
    };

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
        if (!IsGlobalOrSharedWriteTarget(target, state))
            return;
        if (IsAddressThreadVarying(target, state))
            return;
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
        if (unwrapped is ILocalReferenceOperation localRef)
            return state.IsSharedScalarLocal(localRef.Local);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            TryGetPointerElementBase(unwrapped, state, out var baseOp))
        {
            return IsGlobalPointerSource(baseOp, state) || IsSharedSource(baseOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsGlobalPointerSource(arrayElement.ArrayReference, state) || IsSharedSource(arrayElement.ArrayReference, state);
        if (unwrapped is IImplicitIndexerReferenceOperation { Instance: { } indexerInstance })
            return IsGlobalPointerSource(indexerInstance, state) || IsSharedSource(indexerInstance, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true, Instance: { } propBase })
            return IsGlobalPointerSource(propBase, state) || IsSharedSource(propBase, state);
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            GetFirstChild(unwrapped) is { } operand)
        {
            return IsGlobalPointerSource(operand, state) || IsSharedSource(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field)
        {
            return CudaStorageAnalysis.IsPointerMember(field)
                ? IsGlobalPointerSource(instance, state) || IsSharedSource(instance, state)
                : IsGlobalOrSharedWriteTarget(instance, state);
        }
        return TryGetFunctionsSharedInfo(unwrapped, out _, out _);
    }

    private static bool IsGlobalPointerSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            IParameterReferenceOperation parameter =>
                parameter.Parameter.Type is IPointerTypeSymbol ||
                IsViewOrSpanType(parameter.Parameter.Type),
            ILocalReferenceOperation localRef => state.IsGlobalLocal(localRef.Local),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsGlobalPointerSource(binary.LeftOperand, state) || IsGlobalPointerSource(binary.RightOperand, state),
            IFieldReferenceOperation { Instance: { } instance } field when !CudaStorageAnalysis.IsPointerMember(field) =>
                IsGlobalPointerSource(instance, state),
            IObjectCreationOperation creation when creation.Arguments.Length >= 1 && IsViewOrSpanType(creation.Type) =>
                IsGlobalPointerSource(creation.Arguments[0].Value, state),
            _ => false
        };
    }

    private static bool IsSharedSource(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        return unwrapped switch
        {
            ILocalReferenceOperation localRef =>
                state.IsSharedLocal(localRef.Local) || state.IsSharedViewLocal(localRef.Local),
            IInvocationOperation invocation => TryGetFunctionsSharedInfo(invocation, out _, out _),
            IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
                IsSharedSource(binary.LeftOperand, state) || IsSharedSource(binary.RightOperand, state),
            _ => false
        };
    }

    private bool IsAddressThreadVarying(IOperation target, FunctionState state)
    {
        var unwrapped = UnwrapExpression(target);
        if (CudaStorageAnalysis.IsPointerElement(unwrapped) &&
            TryGetPointerElementParts(unwrapped, state, out var baseOp, out var idxOp))
        {
            return IsThreadVarying(baseOp, state) || IsThreadVarying(idxOp, state);
        }
        if (unwrapped is IArrayElementReferenceOperation arrayElement)
            return IsThreadVarying(arrayElement.ArrayReference, state) ||
                HasThreadVaryingOperation(arrayElement.Indices, state);
        if (unwrapped is IImplicitIndexerReferenceOperation indexer)
            return (indexer.Instance is not null && IsThreadVarying(indexer.Instance, state)) ||
                IsThreadVarying(indexer.Argument, state);
        if (unwrapped is IPropertyReferenceOperation { Property.IsIndexer: true } propIndexer)
            return (propIndexer.Instance is not null && IsThreadVarying(propIndexer.Instance, state)) ||
                HasThreadVaryingArgument(propIndexer.Arguments, state);
        if (CudaStorageAnalysis.IsPointerIndirection(unwrapped) &&
            GetFirstChild(unwrapped) is { } operand)
        {
            return IsThreadVarying(operand, state);
        }
        if (unwrapped is IFieldReferenceOperation { Instance: { } instance } field)
        {
            return CudaStorageAnalysis.IsPointerMember(field)
                ? IsThreadVarying(instance, state)
                : IsAddressThreadVarying(instance, state);
        }
        return false;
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
        if (IsDirectThreadVaryingNode(operation))
            return true;
        if (operation is ILocalReferenceOperation localRef &&
            state.Shared.IsThreadVaryingLocal(localRef.Local))
        {
            return true;
        }
        foreach (var child in operation.ChildOperations)
        {
            if (IsThreadVarying(child, state))
                return true;
        }
        return false;
    }

    private bool IsIntraBlockThreadVarying(IOperation operation, FunctionState state)
    {
        switch (operation)
        {
            case IPropertyReferenceOperation property
                when CudaEmissionPlan.IsIntraBlockThreadMember(property.Property, property.Instance):
                return true;
            case IFieldReferenceOperation field
                when field.Instance is IPropertyReferenceOperation parent &&
                     CudaEmissionPlan.IsIntraBlockThreadProperty(parent.Property):
                return true;
            case ILocalReferenceOperation localRef
                when IsLocalIntraBlockVarying(localRef.Local, state):
                return true;
            case IInvocationOperation invocation
                when CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                     string.Equals(functionCall.Name, "__lane_id", StringComparison.Ordinal):
                return true;
        }
        foreach (var child in operation.ChildOperations)
        {
            if (IsIntraBlockThreadVarying(child, state))
                return true;
        }
        return false;
    }

    private bool IsLocalIntraBlockVarying(ILocalSymbol local, FunctionState state)
    {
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
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalAnd } andOp)
            return IsSingleThreadGuard(andOp.LeftOperand, state) || IsSingleThreadGuard(andOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.Equals } eq)
        {
            return (IsCanonicalSingleThreadIndex(eq.LeftOperand, state) && TryGetConstantInt(eq.RightOperand, out _)) ||
                (IsCanonicalSingleThreadIndex(eq.RightOperand, state) && TryGetConstantInt(eq.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThan } lt)
            return IsCanonicalSingleThreadIndex(lt.LeftOperand, state) && TryGetConstantInt(lt.RightOperand, out var bound) && bound == 1;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.LessThanOrEqual } le)
            return IsCanonicalSingleThreadIndex(le.LeftOperand, state) && TryGetConstantInt(le.RightOperand, out var bound) && bound == 0;
        return false;
    }

    private bool IsSingleThreadDisqualifyingGuard(IOperation condition, FunctionState state)
    {
        var unwrapped = UnwrapExpression(condition);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalOr } orOp)
            return IsSingleThreadDisqualifyingGuard(orOp.LeftOperand, state) || IsSingleThreadDisqualifyingGuard(orOp.RightOperand, state);
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.NotEquals } ne)
        {
            return (IsCanonicalSingleThreadIndex(ne.LeftOperand, state) && TryGetConstantInt(ne.RightOperand, out _)) ||
                (IsCanonicalSingleThreadIndex(ne.RightOperand, state) && TryGetConstantInt(ne.LeftOperand, out _));
        }
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThan } gt)
            return IsCanonicalSingleThreadIndex(gt.LeftOperand, state) && TryGetConstantInt(gt.RightOperand, out var bound) && bound == 0;
        if (unwrapped is IBinaryOperation { OperatorKind: BinaryOperatorKind.GreaterThanOrEqual } ge)
            return IsCanonicalSingleThreadIndex(ge.LeftOperand, state) && TryGetConstantInt(ge.RightOperand, out var bound) && bound == 1;
        return unwrapped is IUnaryOperation { OperatorKind: UnaryOperatorKind.Not } notOp &&
            IsSingleThreadGuard(notOp.Operand, state);
    }

    private bool IsCanonicalSingleThreadIndex(IOperation operation, FunctionState state)
    {
        var unwrapped = UnwrapExpression(operation);
        if (IsDirectIntraBlockThreadCoordinate(unwrapped))
            return true;
        if (unwrapped is ILocalReferenceOperation localRef)
            return IsLocalCanonicalSingleThreadIndex(localRef.Local, state);
        if (unwrapped is IBinaryOperation binary)
            return IsCanonicalSingleThreadBinary(binary, state);
        return false;
    }

    private static bool IsDirectIntraBlockThreadCoordinate(IOperation operation) => operation switch
    {
        IPropertyReferenceOperation property
            when CudaEmissionPlan.IsIntraBlockThreadMember(property.Property, property.Instance) => true,
        IFieldReferenceOperation field
            when field.Instance is IPropertyReferenceOperation parent &&
                 CudaEmissionPlan.IsIntraBlockThreadProperty(parent.Property) => true,
        IInvocationOperation invocation
            when CudaFunctionsMetadata.TryGetMethodCallPlan(invocation.TargetMethod, out var functionCall) &&
                 string.Equals(functionCall.Name, "__lane_id", StringComparison.Ordinal) => true,
        _ => false
    };

    private bool IsLocalCanonicalSingleThreadIndex(ILocalSymbol local, FunctionState state)
    {
        var cache = state.Shared.GetCanonicalSingleThreadIndexCache();
        if (cache.TryGetValue(local, out var cached))
            return cached;

        cache[local] = false;
        var result = local.DeclaringSyntaxReferences.Length == 1 &&
            !GetMutatedLocals(state).Contains(local) &&
            local.DeclaringSyntaxReferences[0].GetSyntax() is VariableDeclaratorSyntax { Initializer.Value: { } init } &&
            GetCachedOperation(init, state) is { } op &&
            IsCanonicalSingleThreadIndex(op, state);
        cache[local] = result;
        return result;
    }

    private static HashSet<ILocalSymbol> GetMutatedLocals(FunctionState state)
    {
        if (state.Shared.MutatedLocals is { } cached)
            return cached;

        HashSet<ILocalSymbol>? mutated = null;
        var syntax = state.Function.Syntax;
        var model = state.Function.Model;
        if (!syntax.GetFeatures(model).HasClosureOrDelegate)
        {
            foreach (var current in syntax.GetBodyOperations(model))
                CollectMutatedLocalOperation(current, ref mutated);
        }
        else if (syntax.GetBodyRoot(model) is { } root)
        {
            var stack = new Stack<IOperation>(InitialWalkStackCapacity);
            stack.Push(root);
            while (stack.Count > 0)
            {
                var current = stack.Pop();
                CollectMutatedLocalOperation(current, ref mutated);
                foreach (var child in current.ChildOperations)
                    stack.Push(child);
            }
        }
        var result = mutated ?? EmptyLocalSet;
        state.Shared.MutatedLocals = result;
        return result;
    }

    private static void CollectMutatedLocalOperation(IOperation operation, ref HashSet<ILocalSymbol>? mutated)
    {
        switch (operation)
        {
            case IAssignmentOperation assignment:
                AddMutatedLocalTarget(assignment.Target, ref mutated);
                break;
            case IIncrementOrDecrementOperation increment:
                AddMutatedLocalTarget(increment.Target, ref mutated);
                break;
            case IAddressOfOperation addressOf:
                AddMutatedLocalTarget(addressOf.Reference, ref mutated);
                break;
            case IArgumentOperation argument
                when argument.Parameter?.RefKind is RefKind.Ref or RefKind.Out ||
                     (argument.Syntax is ArgumentSyntax argSyntax &&
                      argSyntax.RefKindKeyword.Kind() is SyntaxKind.RefKeyword or SyntaxKind.OutKeyword):
                AddMutatedLocalTarget(argument.Value, ref mutated);
                break;
            case ILocalReferenceOperation localRef when IsRefExpressionOperand(localRef):
                mutated ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                _ = mutated.Add(localRef.Local);
                break;
        }
    }

    private static void AddMutatedLocalTarget(IOperation target, ref HashSet<ILocalSymbol>? mutated)
    {
        while (target is IParenthesizedOperation parenthesized)
            target = parenthesized.Operand;
        if (target is ILocalReferenceOperation localRef)
        {
            mutated ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
            _ = mutated.Add(localRef.Local);
        }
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

    private AlignmentInfo? ResolvePointerAlignment(IOperation operation, FunctionState state) => operation switch
    {
        IParenthesizedOperation parenthesized => ResolvePointerAlignment(parenthesized.Operand, state),
        IConversionOperation { Type: IPointerTypeSymbol } cast => ResolvePointerAlignment(cast.Operand, state),
        IConversionOperation { Operand.Type: IPointerTypeSymbol } toInt => ResolvePointerAlignment(toInt.Operand, state),
        ILocalReferenceOperation localRef => ResolveLocalAlignment(localRef.Local, state),
        IParameterReferenceOperation paramRef
            when paramRef.Parameter.Type is IPointerTypeSymbol paramPtr &&
                 TryGetTypeLayout(paramPtr.PointedAtType, out _, out var paramAlign) =>
            new AlignmentInfo(paramAlign, 0),
        IAddressOfOperation address => ResolveAddressAlignment(address.Reference, state),
        IBinaryOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract } binary =>
            ResolveBinaryAlignment(binary, state),
        _ => null
    };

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
        type is INamedTypeSymbol named && named.Name is "Span" or "ReadOnlySpan";

    private sealed partial class FunctionState
    {
        public FunctionState Clone()
        {
            sharedMask = SharedAll;
            return new FunctionState(Shared)
            {
                IsThreadGuarded = IsThreadGuarded,
                ScopeDepth = ScopeDepth,
                currentScope = currentScope,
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
                sharedMask = SharedAll
            };
        }

        public void Adopt(FunctionState other)
        {
            IsThreadGuarded = other.IsThreadGuarded;
            ScopeDepth = other.ScopeDepth;
            currentScope = other.currentScope;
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
            other.sharedMask = SharedAll;
        }

        public static FunctionState Join(FunctionState left, FunctionState right)
        {
            var leftShared = left.sharedMask;
            var rightShared = right.sharedMask;
            var joinedShared = 0;
            var joined = new FunctionState(left.Shared)
            {
                IsThreadGuarded = left.IsThreadGuarded && right.IsThreadGuarded,
                ScopeDepth = Math.Min(left.ScopeDepth, right.ScopeDepth),
                currentScope = JoinScopeFrames(left.currentScope, right.currentScope),
                knownLengths = IntersectEqual(
                    left.knownLengths, right.knownLengths, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedKnownLengths, ref joinedShared),
                alignments = IntersectEqual(
                    left.alignments, right.alignments, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedAlignments, ref joinedShared),
                aliases = IntersectEqual(
                    left.aliases, right.aliases, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedAliases, ref joinedShared),
                uninitializedKeys = UnionDictionary(
                    left.uninitializedKeys, right.uninitializedKeys, null,
                    ref leftShared, ref rightShared, SharedUninitializedKeys, ref joinedShared),
                initializedKeys = IntersectSet(
                    left.initializedKeys, right.initializedKeys,
                    ref leftShared, ref rightShared, SharedInitializedKeys, ref joinedShared),
                pendingBarrierInitKeys = IntersectSet(
                    left.pendingBarrierInitKeys, right.pendingBarrierInitKeys,
                    ref leftShared, ref rightShared, SharedPendingBarrierInitKeys, ref joinedShared),
                pointsTo = UnionTargetSets(
                    left.pointsTo, right.pointsTo,
                    ref leftShared, ref rightShared, SharedPointsTo, ref joinedShared),
                deadLocals = UnionSet(
                    left.deadLocals, right.deadLocals,
                    ref leftShared, ref rightShared, SharedDeadLocals, ref joinedShared),
                danglingLocals = UnionDictionary(
                    left.danglingLocals, right.danglingLocals, SymbolEqualityComparer.Default,
                    ref leftShared, ref rightShared, SharedDanglingLocals, ref joinedShared),
                sharedLocals = UnionSet(
                    left.sharedLocals, right.sharedLocals,
                    ref leftShared, ref rightShared, SharedSharedLocals, ref joinedShared),
                sharedScalarLocals = UnionSet(
                    left.sharedScalarLocals, right.sharedScalarLocals,
                    ref leftShared, ref rightShared, SharedSharedScalarLocals, ref joinedShared),
                sharedViewLocals = UnionSet(
                    left.sharedViewLocals, right.sharedViewLocals,
                    ref leftShared, ref rightShared, SharedSharedViewLocals, ref joinedShared),
                globalLocals = UnionSet(
                    left.globalLocals, right.globalLocals,
                    ref leftShared, ref rightShared, SharedGlobalLocals, ref joinedShared),
                sharedMask = joinedShared
            };
            left.sharedMask = leftShared;
            right.sharedMask = rightShared;
            return joined;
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
