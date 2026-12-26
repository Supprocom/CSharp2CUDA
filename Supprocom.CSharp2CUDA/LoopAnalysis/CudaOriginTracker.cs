using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Tracks storage origins (local allocations, parameters, spans, and swap pairs such as <c>(now, next) = (next, now)</c>)
/// so alias analysis can prove distinctness without relying on flow-insensitive name equality.
/// </summary>
internal sealed class CudaOriginTracker
{
    private readonly Dictionary<ISymbol, CudaStorageOrigin> _origins = new(SymbolEqualityComparer.Default);
    private readonly Dictionary<ISymbol, HashSet<ISymbol>> _swapPartners = new(SymbolEqualityComparer.Default);
    private readonly HashSet<ISymbol> _nonSwappedReassignments = new(SymbolEqualityComparer.Default);
    private readonly HashSet<IOperation> _swapAssignmentOps = [];
    private int _nextAllocationId = 1;
    private int _nextSwapGroupId = 1;

    public static CudaOriginTracker Build(IMethodSymbol method, IOperation methodBody)
    {
        var tracker = new CudaOriginTracker();
        tracker.RegisterParameters(method);
        tracker.ScanBody(methodBody, insideLoopDepth: 0);
        tracker.AssignSwapGroups();
        return tracker;
    }

    public CudaStorageOrigin Resolve(ISymbol symbol, bool allocatedInsideCurrentLoop)
    {
        if (_origins.TryGetValue(symbol, out var existing))
        {
            if (allocatedInsideCurrentLoop && existing.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
                return existing with { Kind = CudaStorageOriginKind.LocalAllocationInsideLoop };
            return existing;
        }

        var type = GetSymbolType(symbol);
        var kind = symbol switch
        {
            IParameterSymbol p => ClassifyParameterKind(p.Type),
            IFieldSymbol => CudaStorageOriginKind.FieldOrStatic,
            IPropertySymbol => CudaStorageOriginKind.FieldOrStatic,
            _ => CudaStorageOriginKind.Unknown
        };

        return new CudaStorageOrigin(
            kind,
            symbol,
            GetElementType(type),
            IsSpanType(type),
            IsMultiDimensionalArray(type),
            0,
            null,
            null,
            null);
    }

    public static bool CanOriginsAlias(CudaStorageOrigin a, CudaStorageOrigin b)
    {
        if (a.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop ||
            b.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop)
        {
            return false;
        }

        if (a.SwapGroupId is not null && a.SwapGroupId == b.SwapGroupId &&
            !SymbolEqualityComparer.Default.Equals(a.RootSymbol, b.RootSymbol))
        {
            return false;
        }

        if (a.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop &&
            b.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
        {
            return a.AllocationId != 0 && a.AllocationId == b.AllocationId;
        }

        if (a.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop ||
            b.Kind == CudaStorageOriginKind.LocalAllocationOutsideLoop)
        {
            return false;
        }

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
                ClassifyParameterKind(parameter.Type),
                parameter,
                GetElementType(parameter.Type),
                IsSpanType(parameter.Type),
                IsMultiDimensionalArray(parameter.Type),
                0,
                null,
                null,
                null);
        }
    }

    private void ScanBody(IOperation operation, int insideLoopDepth)
    {
        if (operation is IVariableDeclaratorOperation declarator &&
            declarator.Initializer?.Value is { } initValue)
        {
            RecordAssignment(declarator.Symbol, initValue, insideLoopDepth);
        }
        else if (operation is ISimpleAssignmentOperation assignment)
        {
            if (!_swapAssignmentOps.Contains(assignment) && !TryRecordTupleSwap(assignment))
            {
                var targetSymbol = CudaLoopIndexAnalysis.TryGetRootSymbol(assignment.Target);
                if (targetSymbol is ILocalSymbol local)
                    RecordAssignment(local, assignment.Value, insideLoopDepth);
            }
        }
        else if (operation is IBlockOperation block)
        {
            RecordTempVariableSwaps(block);
        }

        var nextDepth = operation is ILoopOperation ? insideLoopDepth + 1 : insideLoopDepth;
        foreach (var child in operation.ChildOperations)
            ScanBody(child, nextDepth);
    }

    private void RecordAssignment(ISymbol target, IOperation rawValue, int insideLoopDepth)
    {
        var value = CudaLoopIndexAnalysis.UnwrapConversion(rawValue);
        if (IsFreshAllocation(value, out var lengthSymbol, out var lengthConst))
        {
            if (_origins.TryGetValue(target, out var prev) &&
                prev.Kind is not CudaStorageOriginKind.LocalAllocationOutsideLoop and not CudaStorageOriginKind.LocalAllocationInsideLoop)
            {
                _nonSwappedReassignments.Add(target);
                return;
            }

            if (_origins.ContainsKey(target))
            {
                _nonSwappedReassignments.Add(target);
                return;
            }

            var kind = insideLoopDepth > 0
                ? CudaStorageOriginKind.LocalAllocationInsideLoop
                : CudaStorageOriginKind.LocalAllocationOutsideLoop;
            var type = GetSymbolType(target) ?? value.Type;
            _origins[target] = new CudaStorageOrigin(
                kind,
                target,
                GetElementType(type),
                IsSpanType(type),
                IsMultiDimensionalArray(type),
                _nextAllocationId++,
                null,
                lengthSymbol,
                lengthConst);
            return;
        }

        if (TryTraceViewSource(value) is { } sourceSymbol)
        {
            if (_origins.ContainsKey(target))
            {
                _nonSwappedReassignments.Add(target);
                return;
            }

            var sourceOrigin = Resolve(sourceSymbol, insideLoopDepth > 0);
            _origins[target] = sourceOrigin with
            {
                IsSpanView = sourceOrigin.IsSpanView || IsSpanType(GetSymbolType(target))
            };
            return;
        }

        if (_origins.ContainsKey(target))
            _nonSwappedReassignments.Add(target);
    }

    private bool TryRecordTupleSwap(ISimpleAssignmentOperation assignment)
    {
        if (assignment.Target is not ITupleOperation { Elements: [var t0Op, var t1Op] } ||
            assignment.Value is not ITupleOperation { Elements: [var v0Op, var v1Op] })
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
                _nonSwappedReassignments.Remove(first);
                _nonSwappedReassignments.Remove(second);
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
        foreach (var (symbol, partners) in _swapPartners)
        {
            if (partners.Count != 1 || _nonSwappedReassignments.Contains(symbol))
                continue;

            var partner = partners.First();
            if (_nonSwappedReassignments.Contains(partner))
                continue;

            if (!_origins.TryGetValue(symbol, out var firstOrigin) ||
                !_origins.TryGetValue(partner, out var secondOrigin))
            {
                continue;
            }

            if (firstOrigin.Kind != CudaStorageOriginKind.LocalAllocationOutsideLoop ||
                secondOrigin.Kind != CudaStorageOriginKind.LocalAllocationOutsideLoop ||
                firstOrigin.AllocationId == secondOrigin.AllocationId)
            {
                continue;
            }

            if (firstOrigin.SwapGroupId is not null || secondOrigin.SwapGroupId is not null)
                continue;

            var groupId = _nextSwapGroupId++;
            _origins[symbol] = firstOrigin with { SwapGroupId = groupId };
            _origins[partner] = secondOrigin with { SwapGroupId = groupId };
        }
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

        if (value is IObjectCreationOperation objectCreation && IsListType(objectCreation.Type))
            return true;

        if (value is ICollectionExpressionOperation)
            return true;

        return false;
    }

    private static ISymbol? TryExtractArrayLengthSource(IOperation dim)
    {
        if (dim is IPropertyReferenceOperation prop &&
            (string.Equals(prop.Property.Name, "Length", StringComparison.Ordinal) ||
             string.Equals(prop.Property.Name, "Count", StringComparison.Ordinal)))
        {
            return CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance);
        }

        return null;
    }

    private static ISymbol? TryTraceViewSource(IOperation value)
    {
        if (CudaLoopIndexAnalysis.TryGetRootSymbol(value) is { } direct)
        {
            var type = GetSymbolType(direct);
            if (type is IArrayTypeSymbol || IsSpanType(type) || IsListType(type) || IsReadOnlyListType(type) || IsIListType(type))
                return direct;
        }

        if (value is IInvocationOperation inv &&
            string.Equals(inv.TargetMethod.Name, "AsSpan", StringComparison.Ordinal))
        {
            if (inv.Instance is not null)
                return CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Instance);
            if (inv.Arguments.Length > 0)
                return CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Arguments[0].Value);
        }

        if (value is IInvocationOperation slice &&
            string.Equals(slice.TargetMethod.Name, "Slice", StringComparison.Ordinal) &&
            slice.Instance is not null)
        {
            return CudaLoopIndexAnalysis.TryGetRootSymbol(slice.Instance);
        }

        return null;
    }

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

    private static bool AreElementTypesCompatible(ITypeSymbol? a, ITypeSymbol? b)
    {
        if (a is null || b is null)
            return true;

        if (SymbolEqualityComparer.Default.Equals(a, b))
            return true;

        return !a.IsValueType && !b.IsValueType;
    }

    private static ITypeSymbol? GetSymbolType(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.Type,
        IParameterSymbol parameter => parameter.Type,
        IFieldSymbol field => field.Type,
        IPropertySymbol property => property.Type,
        _ => null
    };
}
