using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Tracks storage origins (local allocations, parameters, spans, swaps, and escapes) fail-closed so alias
/// and non-escape proofs never rely on stale or overwritten local origins.
/// </summary>
internal sealed class CudaOriginTracker
{
    private readonly Dictionary<ISymbol, CudaStorageOrigin> _origins = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ISymbol, HashSet<ISymbol>> _swapPartners = new(SymbolEqualityComparer.Default);
    private readonly HashSet<ISymbol> _nonSwappedReassignments = new(SymbolEqualityComparer.Default);
    private readonly HashSet<ISymbol> _mutatedInMethod = new(SymbolEqualityComparer.Default);
    private readonly HashSet<IOperation> _swapAssignmentOps = [];
    private readonly HashSet<ISymbol> _swapTempSymbols = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ILocalSymbol, IOperation> _refLocalTargets = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ILocalSymbol, int> _localRefCounts = new(SymbolEqualityComparer.Default);
    private readonly HashSet<int> _escapedAllocationIds = [];
    private int _nextAllocationId = 1;
    private int _nextSwapGroupId = 1;

    public static CudaOriginTracker Build(IMethodSymbol method, IOperation methodBody)
    {
        var tracker = new CudaOriginTracker();
        tracker.RegisterParameters(method);
        tracker.CollectSwapsAndMutations(methodBody);
        tracker.ScanOrigins(methodBody, insideLoopDepth: 0);
        tracker.ScanEscapes(methodBody, insideLoopDepth: 0);
        tracker.AssignSwapGroups();
        return tracker;
    }

    public bool IsSymbolMutatedInMethod(ISymbol? symbol) =>
        symbol is not null && _mutatedInMethod.Contains(symbol);

    public CudaStorageOrigin Resolve(ISymbol symbol, bool allocatedInsideCurrentLoop)
    {
        if (_origins.TryGetValue(symbol, out var existing))
        {
            var isEscaped = existing.IsEscaped ||
                (existing.AllocationId != 0 && _escapedAllocationIds.Contains(existing.AllocationId));
            var kind = allocatedInsideCurrentLoop &&
                existing.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop &&
                !isEscaped
                ? CudaStorageOriginKind.LocalAllocationInsideLoop
                : existing.Kind;
            return existing with { Kind = kind, IsEscaped = isEscaped };
        }

        var type = GetSymbolType(symbol);
        var defaultKind = symbol switch
        {
            IParameterSymbol p => ClassifyParameterKind(p.Type),
            IFieldSymbol => CudaStorageOriginKind.FieldOrStatic,
            IPropertySymbol => CudaStorageOriginKind.FieldOrStatic,
            _ => CudaStorageOriginKind.Unknown
        };

        return new CudaStorageOrigin(
            defaultKind, symbol, GetElementType(type), IsSpanType(type),
            IsMultiDimensionalArray(type), 0, null, null, null, IsEscaped: false);
    }

    public static bool CanOriginsAlias(CudaStorageOrigin a, CudaStorageOrigin b)
    {
        if (a.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop ||
            b.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop)
        {
            return false;
        }

        if (!a.IsEscaped && !b.IsEscaped &&
            a.SwapGroupId is not null && a.SwapGroupId == b.SwapGroupId &&
            !SymbolEqualityComparer.Default.Equals(a.RootSymbol, b.RootSymbol))
        {
            return false;
        }

        if (a.Kind == CudaStorageOriginKind.Unknown || b.Kind == CudaStorageOriginKind.Unknown)
            return true;

        if (a.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop &&
            b.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
        {
            if (a.AllocationId != 0 && a.AllocationId == b.AllocationId)
                return true;
            return a.IsEscaped && b.IsEscaped;
        }

        if (a.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
            return a.IsEscaped;
        if (b.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
            return b.IsEscaped;

        // Spans can alias across element types via MemoryMarshal.Cast or AsBytes.
        if (a.IsSpanView || b.IsSpanView ||
            a.Kind == CudaStorageOriginKind.SpanParameter ||
            b.Kind == CudaStorageOriginKind.SpanParameter)
        {
            return true;
        }

        if (a.Kind == CudaStorageOriginKind.Unknown || b.Kind == CudaStorageOriginKind.Unknown)
            return true;

        return AreElementTypesCompatible(a.ElementType, b.ElementType);
    }

    public static bool IsSpanType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System", StringComparison.Ordinal) &&
        (string.Equals(named.Name, "Span", StringComparison.Ordinal) ||
         string.Equals(named.Name, "ReadOnlySpan", StringComparison.Ordinal));

    public static bool IsListType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
        string.Equals(named.Name, "List", StringComparison.Ordinal);

    public static bool IsReadOnlyListType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
        string.Equals(named.Name, "IReadOnlyList", StringComparison.Ordinal);

    public static bool IsIListType(ITypeSymbol? type) =>
        type is INamedTypeSymbol named &&
        string.Equals(named.ContainingNamespace?.ToDisplayString(), "System.Collections.Generic", StringComparison.Ordinal) &&
        string.Equals(named.Name, "IList", StringComparison.Ordinal);

    public static ITypeSymbol? GetElementType(ITypeSymbol? type)
    {
        if (type is IArrayTypeSymbol arrayType)
            return arrayType.ElementType;
        if (type is INamedTypeSymbol named && named.TypeArguments.Length == 1)
            return named.TypeArguments[0];
        return null;
    }

    public static bool IsMultiDimensionalArray(ITypeSymbol? type) =>
        type is IArrayTypeSymbol { Rank: > 1 };

    private void RegisterParameters(IMethodSymbol method)
    {
        foreach (var parameter in method.Parameters)
        {
            _origins[parameter] = new CudaStorageOrigin(
                ClassifyParameterKind(parameter.Type), parameter, GetElementType(parameter.Type),
                IsSpanType(parameter.Type), IsMultiDimensionalArray(parameter.Type),
                0, null, null, null, IsEscaped: false);
        }
    }

    private void CollectSwapsAndMutations(IOperation methodBody)
    {
        var blocks = new List<IBlockOperation>();
        var mutations = new List<IOperation>();
        foreach (var node in methodBody.DescendantsAndSelf())
        {
            switch (node)
            {
                case IVariableDeclaratorOperation decl
                    when decl.Symbol.IsRef && decl.Initializer?.Value is { } init:
                    _refLocalTargets[decl.Symbol] = CudaLoopIndexAnalysis.UnwrapConversion(init);
                    break;
                case ILocalReferenceOperation localRef:
                    _localRefCounts[localRef.Local] = _localRefCounts.GetValueOrDefault(localRef.Local) + 1;
                    break;
                case IBlockOperation block:
                    blocks.Add(block);
                    break;
                case ISimpleAssignmentOperation or IDeconstructionAssignmentOperation
                    or ICompoundAssignmentOperation or IIncrementOrDecrementOperation
                    or IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out }:
                    mutations.Add(node);
                    break;
            }
        }

        foreach (ref readonly var block in CollectionsMarshal.AsSpan(blocks))
            RecordTempVariableSwaps(block);

        foreach (ref readonly var node in CollectionsMarshal.AsSpan(mutations))
            ProcessMutationNode(node);
    }

    private void ProcessMutationNode(IOperation node)
    {
        if (node is ISimpleAssignmentOperation assign)
        {
            if (_swapAssignmentOps.Contains(assign))
                return;
            if (TryRecordTupleSwap(assign.Target, assign.Value))
            {
                _swapAssignmentOps.Add(assign);
                return;
            }

            MarkNonSwappedTarget(assign.Target);
        }
        else if (node is IDeconstructionAssignmentOperation deconstruct)
        {
            if (TryRecordTupleSwap(deconstruct.Target, deconstruct.Value))
            {
                _swapAssignmentOps.Add(deconstruct);
                return;
            }

            MarkNonSwappedTarget(deconstruct.Target);
        }
        else if (node is ICompoundAssignmentOperation compound)
        {
            MarkNonSwappedTarget(compound.Target);
        }
        else if (node is IIncrementOrDecrementOperation incDec)
        {
            MarkNonSwappedTarget(incDec.Target);
        }
        else if (node is IArgumentOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out } arg)
        {
            MarkNonSwappedTarget(arg.Value);
        }
    }

    private void MarkNonSwappedTarget(IOperation target, HashSet<ILocalSymbol>? visitedRefs = null)
    {
        if (target is ITupleOperation tuple)
        {
            foreach (var elem in tuple.Elements)
                MarkNonSwappedTarget(elem, visitedRefs);
            return;
        }

        if (CudaLoopIndexAnalysis.TryGetRootSymbol(target) is { } sym)
        {
            _mutatedInMethod.Add(sym);
            _nonSwappedReassignments.Add(sym);
            if (sym is ILocalSymbol { IsRef: true } refLocal && _refLocalTargets.TryGetValue(refLocal, out var refTarget))
            {
                visitedRefs ??= new HashSet<ILocalSymbol>(SymbolEqualityComparer.Default);
                if (visitedRefs.Add(refLocal))
                    MarkNonSwappedTarget(refTarget, visitedRefs);
            }
        }
    }

    private void ScanOrigins(IOperation operation, int insideLoopDepth)
    {
        if (operation is IVariableDeclaratorOperation declarator &&
            declarator.Initializer?.Value is { } initValue)
        {
            RecordDeclarationOrAssignment(declarator.Symbol, initValue, insideLoopDepth);
        }
        else if (operation is ISimpleAssignmentOperation assignment &&
                 !_swapAssignmentOps.Contains(assignment) &&
                 CudaLoopIndexAnalysis.TryGetRootSymbol(assignment.Target) is ILocalSymbol local)
        {
            RecordDeclarationOrAssignment(local, assignment.Value, insideLoopDepth);
        }

        var nextDepth = operation is ILoopOperation ? insideLoopDepth + 1 : insideLoopDepth;
        foreach (var child in operation.ChildOperations)
            ScanOrigins(child, nextDepth);
    }

    private void RecordDeclarationOrAssignment(ISymbol target, IOperation rawValue, int insideLoopDepth)
    {
        if (_nonSwappedReassignments.Contains(target))
        {
            _origins[target] = UnknownOrigin(target);
            return;
        }

        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (IsFreshAllocation(value, out var lengthSymbol, out var lengthConst))
        {
            var kind = insideLoopDepth > 0
                ? CudaStorageOriginKind.LocalAllocationInsideLoop
                : CudaStorageOriginKind.LocalAllocationOutsideLoop;
            var type = GetSymbolType(target) ?? value.Type;
            _origins[target] = new CudaStorageOrigin(
                kind, target, GetElementType(type), IsSpanType(type),
                IsMultiDimensionalArray(type), _nextAllocationId++, null, lengthSymbol, lengthConst);
            return;
        }

        if (TryTraceViewSource(value, out var preservesLength) is { } sourceSymbol)
        {
            var sourceOrigin = Resolve(sourceSymbol, insideLoopDepth > 0);
            var targetType = GetSymbolType(target);
            _origins[target] = sourceOrigin with
            {
                IsSpanView = sourceOrigin.IsSpanView || IsSpanType(targetType),
                KnownLengthSymbol = preservesLength ? sourceOrigin.KnownLengthSymbol : null,
                KnownLengthConstant = preservesLength ? sourceOrigin.KnownLengthConstant : null
            };
            return;
        }

        _origins[target] = UnknownOrigin(target);
    }

    private void ScanEscapes(IOperation operation, int insideLoopDepth)
    {
        switch (operation)
        {
            case ISimpleAssignmentOperation assign:
                CheckAssignmentEscape(assign.Target, assign.Value);
                break;
            case IDeconstructionAssignmentOperation deconstruct:
                CheckAssignmentEscape(deconstruct.Target, deconstruct.Value);
                break;
            case IVariableDeclaratorOperation decl when decl.Initializer?.Value is { } initVal:
                CheckValueEscapeIfNonPlainView(initVal);
                break;
            case IObjectCreationOperation created:
                foreach (var arg in created.Arguments)
                    MarkValueEscaped(arg.Value);
                if (created.Initializer is not null)
                {
                    foreach (var init in created.Initializer.Initializers)
                        MarkValueEscaped(init);
                }

                break;
            case IInvocationOperation inv:
                CheckInvocationEscape(inv);
                break;
            case IThrowOperation throwOp when throwOp.Exception is not null:
                MarkValueEscaped(throwOp.Exception);
                break;
            case IReturnOperation ret when insideLoopDepth > 0 && ret.ReturnedValue is not null:
                MarkValueEscaped(ret.ReturnedValue);
                break;
            case IConditionalOperation { WhenFalse: { } whenFalse, Type.SpecialType: not SpecialType.System_Void } ternary:
                MarkValueEscaped(ternary.WhenTrue);
                MarkValueEscaped(whenFalse);
                break;
            case ISwitchExpressionOperation switchExpr:
                foreach (var arm in switchExpr.Arms)
                    MarkValueEscaped(arm.Value);
                break;
            case ICoalesceOperation coalesce:
                MarkValueEscaped(coalesce.Value);
                MarkValueEscaped(coalesce.WhenNull);
                break;
            case ICollectionExpressionOperation collection:
                foreach (var elem in collection.Elements)
                    MarkValueEscaped(elem);
                break;
        }

        var nextDepth = operation is ILoopOperation ? insideLoopDepth + 1 : insideLoopDepth;
        foreach (var child in operation.ChildOperations)
            ScanEscapes(child, nextDepth);
    }

    private void CheckAssignmentEscape(IOperation rawTarget, IOperation rawValue)
    {
        var target = CudaLoopIndexAnalysis.UnwrapConversion(rawTarget);
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (target is ITupleOperation targetTuple && value is ITupleOperation valueTuple)
        {
            if (IsTupleSwapPair(targetTuple, valueTuple))
                return;
            var count = Math.Min(targetTuple.Elements.Length, valueTuple.Elements.Length);
            for (var i = 0; i < count; i++)
                CheckAssignmentEscape(targetTuple.Elements[i], valueTuple.Elements[i]);
            return;
        }

        if (target is IFieldReferenceOperation or IPropertyReferenceOperation or IArrayElementReferenceOperation ||
            target is IParameterReferenceOperation { Parameter.RefKind: RefKind.Ref or RefKind.Out })
        {
            MarkValueEscaped(value);
        }
        else if (target is ILocalReferenceOperation local && local.Local.IsRef)
        {
            MarkValueEscaped(value);
        }
        else if (target is ILocalReferenceOperation or IParameterReferenceOperation &&
                 !IsKnownPlainAlias(rawTarget, rawValue))
        {
            MarkValueEscaped(value);
        }
        else
        {
            CheckValueEscapeIfNonPlainView(value);
        }
    }

    private static bool IsTupleSwapPair(ITupleOperation targetTuple, ITupleOperation valueTuple)
    {
        if (targetTuple.Elements is not [var t0Op, var t1Op] ||
            valueTuple.Elements is not [var v0Op, var v1Op])
        {
            return false;
        }
        var t0 = CudaLoopIndexAnalysis.TryGetRootSymbol(t0Op);
        var t1 = CudaLoopIndexAnalysis.TryGetRootSymbol(t1Op);
        var v0 = CudaLoopIndexAnalysis.TryGetRootSymbol(v0Op);
        var v1 = CudaLoopIndexAnalysis.TryGetRootSymbol(v1Op);
        return t0 is not null && t1 is not null &&
            !SymbolEqualityComparer.Default.Equals(t0, t1) &&
            SymbolEqualityComparer.Default.Equals(t0, v1) &&
            SymbolEqualityComparer.Default.Equals(t1, v0);
    }

    private bool IsKnownPlainAlias(IOperation rawTarget, IOperation rawValue)
    {
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (value is not ILocalReferenceOperation && value is not IParameterReferenceOperation)
            return false;
        return rawTarget.Parent is ISimpleAssignmentOperation assign && _swapAssignmentOps.Contains(assign);
    }

    private void CheckValueEscapeIfNonPlainView(IOperation rawValue)
    {
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (value is IInvocationOperation inv &&
            inv.TargetMethod.Name is "AsMemory" or "Cast" or "AsBytes")
        {
            if (inv.Instance is not null)
                MarkValueEscaped(inv.Instance);
            foreach (var arg in inv.Arguments)
                MarkValueEscaped(arg.Value);
        }
    }

    private void CheckInvocationEscape(IInvocationOperation inv)
    {
        if (IsNonEscapingViewMethod(inv.TargetMethod))
            return;

        if (inv.TargetMethod.ContainingType?.SpecialType == SpecialType.System_Array &&
            string.Equals(inv.TargetMethod.Name, "GetLength", StringComparison.Ordinal))
        {
            return;
        }

        if (CudaLoopBodyCollector.IsKnownPureMethod(inv.TargetMethod))
            return;

        if (inv.Instance is not null)
            MarkValueEscaped(inv.Instance);

        foreach (var arg in inv.Arguments)
            MarkValueEscaped(arg.Value);
    }

    private void MarkValueEscaped(IOperation rawValue)
    {
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (value.Syntax is SpreadElementSyntax && value.ChildOperations.FirstOrDefault() is { } spreadOperand)
            value = CudaLoopIndexAnalysis.UnwrapConversion(spreadOperand);
        var root = CudaLoopIndexAnalysis.TryGetRootSymbol(value);
        if (root is null && TryTraceViewSource(value, out _) is { } viewRoot)
            root = viewRoot;
        if (root is null)
            return;

        if (_origins.TryGetValue(root, out var origin) && origin.AllocationId != 0)
            _escapedAllocationIds.Add(origin.AllocationId);
    }

    private bool TryRecordTupleSwap(IOperation rawTarget, IOperation rawValue)
    {
        var target = CudaLoopIndexAnalysis.UnwrapConversion(rawTarget);
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (target is not ITupleOperation { Elements: [var t0Op, var t1Op] } ||
            value is not ITupleOperation { Elements: [var v0Op, var v1Op] })
        {
            return false;
        }

        var t0 = CudaLoopIndexAnalysis.TryGetRootSymbol(t0Op);
        var t1 = CudaLoopIndexAnalysis.TryGetRootSymbol(t1Op);
        var v0 = CudaLoopIndexAnalysis.TryGetRootSymbol(v0Op);
        var v1 = CudaLoopIndexAnalysis.TryGetRootSymbol(v1Op);
        if (t0 is null || t1 is null ||
            SymbolEqualityComparer.Default.Equals(t0, t1) ||
            !SymbolEqualityComparer.Default.Equals(t0, v1) ||
            !SymbolEqualityComparer.Default.Equals(t1, v0))
        {
            return false;
        }

        RegisterSwapPair(t0, t1);
        return true;
    }

    private void RecordTempVariableSwaps(IBlockOperation block)
    {
        var ops = block.Operations;
        for (var i = 0; i + 2 < ops.Length; i++)
        {
            if (TryGetTempInit(ops[i], out var temp, out var first) &&
                TryGetSimpleAssign(ops[i + 1], out var firstTarget, out var second) &&
                SymbolEqualityComparer.Default.Equals(first, firstTarget) &&
                TryGetSimpleAssign(ops[i + 2], out var secondTarget, out var tempRead) &&
                SymbolEqualityComparer.Default.Equals(second, secondTarget) &&
                SymbolEqualityComparer.Default.Equals(temp, tempRead) &&
                !SymbolEqualityComparer.Default.Equals(first, second))
            {
                RegisterSwapPair(first, second);
                if (ops[i + 1] is IExpressionStatementOperation { Operation: ISimpleAssignmentOperation swap1 })
                    _swapAssignmentOps.Add(swap1);
                if (ops[i + 2] is IExpressionStatementOperation { Operation: ISimpleAssignmentOperation swap2 })
                    _swapAssignmentOps.Add(swap2);
                if (temp is ILocalSymbol tempLocal &&
                    _localRefCounts.TryGetValue(tempLocal, out var tempRefCount) &&
                    tempRefCount == 1)
                {
                    _swapTempSymbols.Add(temp);
                }
            }
        }
    }

    private void RegisterSwapPair(ISymbol first, ISymbol second)
    {
        if (!_swapPartners.TryGetValue(first, out var firstSet))
        {
            firstSet = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            _swapPartners[first] = firstSet;
        }

        if (!_swapPartners.TryGetValue(second, out var secondSet))
        {
            secondSet = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
            _swapPartners[second] = secondSet;
        }

        firstSet.Add(second);
        secondSet.Add(first);
    }

    private void AssignSwapGroups()
    {
        var allocRefCounts = new Dictionary<int, int>();
        foreach (var (symbol, origin) in _origins)
        {
            if (origin.AllocationId != 0 && !_swapTempSymbols.Contains(symbol))
                allocRefCounts[origin.AllocationId] = allocRefCounts.GetValueOrDefault(origin.AllocationId) + 1;
        }

        foreach (var (symbol, partners) in _swapPartners)
        {
            if (partners.Count != 1 || _nonSwappedReassignments.Contains(symbol))
                continue;

            var partner = partners.First();
            if (_nonSwappedReassignments.Contains(partner) ||
                !_swapPartners.TryGetValue(partner, out var reverse) || reverse.Count != 1)
            {
                continue;
            }

            if (!_origins.TryGetValue(symbol, out var first) ||
                !_origins.TryGetValue(partner, out var second))
            {
                continue;
            }

            if (!IsEligibleSwapPair(first, second, allocRefCounts))
                continue;

            var groupId = _nextSwapGroupId++;
            _origins[symbol] = first with { SwapGroupId = groupId };
            _origins[partner] = second with { SwapGroupId = groupId };
        }

        // Any symbol in a disqualified swap may alias either side across loop iterations.
        foreach (var symbol in _swapPartners.Keys)
        {
            if (_origins.TryGetValue(symbol, out var origin) && origin.SwapGroupId is null)
            {
                if (origin.AllocationId != 0)
                    _escapedAllocationIds.Add(origin.AllocationId);
                _origins[symbol] = UnknownOrigin(symbol);
            }
        }
    }

    private bool IsEligibleSwapPair(
        CudaStorageOrigin first,
        CudaStorageOrigin second,
        IReadOnlyDictionary<int, int> allocRefCounts) =>
        first.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop &&
        second.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop &&
        first.AllocationId != 0 && second.AllocationId != 0 &&
        first.AllocationId != second.AllocationId &&
        first.SwapGroupId is null && second.SwapGroupId is null &&
        !_escapedAllocationIds.Contains(first.AllocationId) &&
        !_escapedAllocationIds.Contains(second.AllocationId) &&
        allocRefCounts.GetValueOrDefault(first.AllocationId) == 1 &&
        allocRefCounts.GetValueOrDefault(second.AllocationId) == 1;

    private static CudaStorageOrigin UnknownOrigin(ISymbol symbol)
    {
        var type = GetSymbolType(symbol);
        return new CudaStorageOrigin(
            CudaStorageOriginKind.Unknown, symbol, GetElementType(type),
            IsSpanType(type), IsMultiDimensionalArray(type), 0, null, null, null, IsEscaped: true);
    }

    private static bool TryGetTempInit(IOperation op, out ISymbol temp, out ISymbol source)
    {
        temp = null!;
        source = null!;
        if (op is not IVariableDeclarationGroupOperation { Declarations: [{ Declarators: [var decl] }] } ||
            decl.Initializer?.Value is null)
        {
            return false;
        }

        var rhs = CudaLoopIndexAnalysis.TryGetRootSymbol(decl.Initializer.Value);
        if (rhs is null)
            return false;

        temp = decl.Symbol;
        source = rhs;
        return true;
    }

    private static bool TryGetSimpleAssign(IOperation op, out ISymbol target, out ISymbol source)
    {
        target = null!;
        source = null!;
        if (op is not IExpressionStatementOperation { Operation: ISimpleAssignmentOperation assign })
            return false;

        var lhs = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target);
        var rhs = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Value);
        if (lhs is null || rhs is null)
            return false;

        target = lhs;
        source = rhs;
        return true;
    }

    private static bool IsFreshAllocation(IOperation value, out ISymbol? lengthSymbol, out long? lengthConst)
    {
        lengthSymbol = null;
        lengthConst = null;

        if (value is IArrayCreationOperation arrayCreation)
        {
            if (arrayCreation.DimensionSizes.Length == 1)
            {
                var dim = CudaLoopIndexAnalysis.UnwrapConversion(arrayCreation.DimensionSizes[0]);
                if (CudaLoopIndexAnalysis.TryGetConstantInt64(dim, out var constant))
                    lengthConst = constant;
                else if (TryExtractArrayLengthSource(dim) is { } lenSym)
                    lengthSymbol = lenSym;
                else
                    lengthSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(dim);
            }

            return true;
        }

        return value is IObjectCreationOperation obj && IsListType(obj.Type) ||
            value is ICollectionExpressionOperation;
    }

    private static ISymbol? TryExtractArrayLengthSource(IOperation dim) =>
        dim is IPropertyReferenceOperation prop &&
        (string.Equals(prop.Property.Name, "Length", StringComparison.Ordinal) ||
         string.Equals(prop.Property.Name, "Count", StringComparison.Ordinal))
            ? CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance)
            : null;

    private static ISymbol? TryTraceViewSource(IOperation value, out bool preservesLength)
    {
        preservesLength = true;
        if (CudaLoopIndexAnalysis.TryGetRootSymbol(value) is { } direct)
        {
            var type = GetSymbolType(direct);
            if (type is IArrayTypeSymbol || IsSpanType(type) || IsListType(type) || IsReadOnlyListType(type) || IsIListType(type))
                return direct;
        }

        if (value is IInvocationOperation inv && IsNonEscapingViewMethod(inv.TargetMethod))
        {
            if (string.Equals(inv.TargetMethod.Name, "Slice", StringComparison.Ordinal) && inv.Instance is not null)
            {
                preservesLength = false;
                return CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Instance);
            }

            if (string.Equals(inv.TargetMethod.Name, "AsSpan", StringComparison.Ordinal))
            {
                preservesLength = inv.Instance is not null
                    ? inv.Arguments.Length == 0
                    : inv.Arguments.Length == 1;
                if (inv.Instance is not null)
                    return CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Instance);
                if (inv.Arguments.Length > 0)
                    return CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Arguments[0].Value);
            }
        }

        return null;
    }

    private static bool IsNonEscapingViewMethod(IMethodSymbol method) =>
        method.Name is "AsSpan" or "Slice" &&
        (method.ContainingType?.SpecialType == SpecialType.System_Array ||
         string.Equals(method.ContainingType?.ToDisplayString(), "System.MemoryExtensions", StringComparison.Ordinal) ||
         IsSpanType(method.ContainingType));

    private static CudaStorageOriginKind ClassifyParameterKind(ITypeSymbol type)
    {
        if (type is IArrayTypeSymbol)
            return CudaStorageOriginKind.ArrayParameter;
        if (IsSpanType(type))
            return CudaStorageOriginKind.SpanParameter;
        if (IsListType(type) || IsReadOnlyListType(type) || IsIListType(type))
            return CudaStorageOriginKind.ListParameter;
        return CudaStorageOriginKind.Unknown;
    }

    private static bool AreElementTypesCompatible(ITypeSymbol? a, ITypeSymbol? b) =>
        a is null || b is null ||
        SymbolEqualityComparer.Default.Equals(a, b) ||
        (!a.IsValueType && !b.IsValueType);

    private static ITypeSymbol? GetSymbolType(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.Type,
        IParameterSymbol parameter => parameter.Type,
        IFieldSymbol field => field.Type,
        IPropertySymbol property => property.Type,
        _ => null
    };
}
