using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal static class CudaLoopPatternAnalyzer
{
    public static ImmutableArray<CudaKnownPatternMatch> DetectPatterns(
        ILoopOperation loop,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        bool isInsideParallelOuterLoop)
    {
        var matches = ImmutableArray.CreateBuilder<CudaKnownPatternMatch>();
        var statements = FlattenStatements(loop.Body);
        var fpAssignedToArray = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var intAssignedToArray = new HashSet<ISymbol>(SymbolEqualityComparer.Default);

        CollectPrefixSumTargets(statements, induction, summary, fpAssignedToArray, intAssignedToArray);
        DetectScalarAccumulations(statements, summary, fpAssignedToArray, intAssignedToArray, isInsideParallelOuterLoop, matches);
        DetectMinMaxReductions(statements, summary, matches);
        DetectHistogramPatterns(loop.Body, induction, summary, matches);
        DetectFilterToList(summary, matches);
        DetectFirstMatchSearch(summary, induction, matches);
        DetectEarlyExitBreakWithWrites(summary, induction, matches);
        DetectInterlockedPatterns(loop.Body, matches);

        return matches.ToImmutable();
    }

    public static ImmutableArray<CudaLoopRewriteMatch> DetectLoopLocalRewrites(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyDictionary<ISymbol, ISymbol?> loopBoundsByVar)
    {
        var rewrites = ImmutableArray.CreateBuilder<CudaLoopRewriteMatch>();
        var statements = FlattenStatements(loop.Body);

        DetectLoopFission(statements, induction, summary, outerInductionVars, loopBoundsByVar, rewrites);
        DetectScratchPrivatization(loop, methodBody, induction, summary, originTracker, rewrites);
        DetectConditionalWrites(loop.Body, rewrites);

        return rewrites.ToImmutable();
    }

    public static ImmutableArray<CudaLoopRewriteMatch> DetectCrossLoopFusion(
        IOperation methodBody,
        IReadOnlyDictionary<ILoopOperation, (CudaLoopInductionInfo Induction, CudaLoopBodySummary Summary)> loopData)
    {
        var rewrites = ImmutableArray.CreateBuilder<CudaLoopRewriteMatch>();
        foreach (var block in methodBody.DescendantsAndSelf().OfType<IBlockOperation>())
        {
            var ops = block.Operations;
            for (var i = 0; i + 1 < ops.Length; i++)
            {
                if (ops[i] is not IForLoopOperation first || ops[i + 1] is not IForLoopOperation second)
                    continue;
                if (!loopData.TryGetValue(first, out var d1) || !loopData.TryGetValue(second, out var d2))
                    continue;
                if (!CanFuseLoops(d1.Induction, d1.Summary, d2.Induction, d2.Summary, out var sharedArray))
                    continue;

                rewrites.Add(new CudaLoopRewriteMatch(
                    CudaLoopRewriteKind.LoopFusion,
                    CudaLoopBodyCollector.GetLine(first),
                    sharedArray,
                    d2.Induction.VariableName,
                    CudaLoopBodyCollector.GetLine(second),
                    $"Consecutive loops over '{d1.Induction.VariableName}' and '{d2.Induction.VariableName}' share '{sharedArray}' with no backward dependence and can be fused."));
            }
        }

        return rewrites.ToImmutable();
    }

    public static ImmutableArray<CudaParallelIntent> DetectMethodParallelIntents(IOperation methodBody)
    {
        var intents = ImmutableArray.CreateBuilder<CudaParallelIntent>();
        foreach (var inv in methodBody.DescendantsAndSelf().OfType<IInvocationOperation>())
        {
            var typeName = inv.TargetMethod.ContainingType?.ToDisplayString();
            var line = CudaLoopBodyCollector.GetLine(inv);
            if (string.Equals(typeName, "System.Threading.Tasks.Parallel", StringComparison.Ordinal))
            {
                if (string.Equals(inv.TargetMethod.Name, "For", StringComparison.Ordinal))
                    intents.Add(new CudaParallelIntent(CudaParallelIntentKind.ParallelFor, line, "Parallel.For"));
                else if (string.Equals(inv.TargetMethod.Name, "ForEach", StringComparison.Ordinal))
                    intents.Add(new CudaParallelIntent(CudaParallelIntentKind.ParallelForEach, line, "Parallel.ForEach"));
            }
            else if (string.Equals(typeName, "System.Linq.ParallelEnumerable", StringComparison.Ordinal) &&
                     string.Equals(inv.TargetMethod.Name, "AsParallel", StringComparison.Ordinal))
            {
                intents.Add(new CudaParallelIntent(CudaParallelIntentKind.Plinq, line, "AsParallel"));
            }
        }

        return intents.ToImmutable();
    }

    public static ImmutableArray<CudaKnownPatternMatch> DetectLinqSumPatterns(IOperation methodBody)
    {
        var matches = ImmutableArray.CreateBuilder<CudaKnownPatternMatch>();
        foreach (var inv in methodBody.DescendantsAndSelf().OfType<IInvocationOperation>())
        {
            if (!string.Equals(inv.TargetMethod.ContainingType?.ToDisplayString(), "System.Linq.Enumerable", StringComparison.Ordinal))
                continue;
            if (inv.TargetMethod.Name is not ("Sum" or "Average"))
                continue;

            var line = CudaLoopBodyCollector.GetLine(inv);
            if (IsWholeNumberType(inv.TargetMethod.ReturnType))
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.CheckedIntegerSum,
                    line,
                    inv.TargetMethod,
                    inv.TargetMethod.Name,
                    ShouldEmitCs2Cuda062: false,
                    $"LINQ '{inv.TargetMethod.Name}' on whole numbers uses checked overflow semantics."));
            }
            else if (IsFloatingPointType(inv.TargetMethod.ReturnType))
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.FloatingPointSum,
                    line,
                    inv.TargetMethod,
                    inv.TargetMethod.Name,
                    ShouldEmitCs2Cuda062: true,
                    $"LINQ '{inv.TargetMethod.Name}' adds floating-point values in sequence order."));
            }
        }

        return matches.ToImmutable();
    }

    public static ImmutableArray<CudaKnownPatternMatch> UpdateCs2Cuda062Flag(
        ImmutableArray<CudaKnownPatternMatch> patterns,
        bool shouldEmit062)
    {
        var updated = ImmutableArray.CreateBuilder<CudaKnownPatternMatch>(patterns.Length);
        foreach (var pattern in patterns)
        {
            var isFpSum = pattern.Kind is CudaKnownPatternKind.FloatingPointSum or
                CudaKnownPatternKind.FloatingPointDotProduct or
                CudaKnownPatternKind.FloatingPointRunningTotal;
            updated.Add(isFpSum ? pattern with { ShouldEmitCs2Cuda062 = shouldEmit062 } : pattern);
        }

        return updated.ToImmutable();
    }

    private static void CollectPrefixSumTargets(
        List<IOperation> statements,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        HashSet<ISymbol> fpAssignedToArray,
        HashSet<ISymbol> intAssignedToArray)
    {
        for (var i = 0; i < statements.Count; i++)
        {
            if (UnwrapStatement(statements[i]) is not ISimpleAssignmentOperation assign)
                continue;
            if (assign.Target is not IArrayElementReferenceOperation and not IPropertyReferenceOperation { Property.IsIndexer: true })
                continue;
            var rhsSym = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Value);
            if (rhsSym is null || summary.DeclaredInsideLoop.Contains(rhsSym))
                continue;
            if (induction.VariableSymbol is null)
                continue;
            var type = GetSymbolType(rhsSym);
            if (IsFloatingPointType(type))
                fpAssignedToArray.Add(rhsSym);
            else if (IsWholeNumberType(type))
                intAssignedToArray.Add(rhsSym);
        }
    }

    private static void DetectScalarAccumulations(
        List<IOperation> statements,
        CudaLoopBodySummary summary,
        HashSet<ISymbol> fpAssignedToArray,
        HashSet<ISymbol> intAssignedToArray,
        bool isInsideParallelOuterLoop,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        var readCounts = CountSymbolReferencesOutsideUpdate(statements);
        foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
        {
            var inner = UnwrapPossibleIfSingleBody(stmt, out _);
            if (inner is null)
                continue;

            if (TryMatchScalarAccumulation(inner, out var target, out var rhs, out var opKind, out var isChecked, out var line))
            {
                if (target is null || summary.DeclaredInsideLoop.Contains(target))
                    continue;
                if (rhs is not null && ReferencesSymbol(rhs, target))
                    continue;
                var allowedExtraReads = (fpAssignedToArray.Contains(target) || intAssignedToArray.Contains(target)) ? 1 : 0;
                if (readCounts.GetValueOrDefault(target) > allowedExtraReads)
                    continue;

                var type = GetSymbolType(target);
                ClassifyAccumulation(
                    target, type, rhs, opKind, isChecked, line,
                    fpAssignedToArray.Contains(target),
                    intAssignedToArray.Contains(target),
                    isInsideParallelOuterLoop,
                    matches);
            }
        }
    }

    private static void ClassifyAccumulation(
        ISymbol target,
        ITypeSymbol? type,
        IOperation? rhs,
        BinaryOperatorKind opKind,
        bool isChecked,
        int line,
        bool isFpRunningTotal,
        bool isIntPrefixSum,
        bool isInsideParallelOuterLoop,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        if (IsWholeNumberType(type) && opKind is BinaryOperatorKind.Add or BinaryOperatorKind.Subtract)
        {
            if (isIntPrefixSum)
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.IntegerPrefixSum, line, target, target.Name, false,
                    $"Integer prefix sum on '{target.Name}'."));
            }
            else if (isChecked)
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.CheckedIntegerSum, line, target, target.Name, false,
                    $"Checked whole-number sum on '{target.Name}'."));
            }
            else
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.CountOrUncheckedIntegerSum, line, target, target.Name, false,
                    $"Unchecked count or whole-number sum on '{target.Name}'."));
            }

            return;
        }

        if (!IsFloatingPointType(type))
            return;

        if (opKind is BinaryOperatorKind.Multiply or BinaryOperatorKind.Divide)
        {
            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.FloatingPointProduct, line, target, target.Name, false,
                $"Floating-point product on '{target.Name}' must stay sequential."));
            return;
        }

        if (opKind is not (BinaryOperatorKind.Add or BinaryOperatorKind.Subtract))
            return;

        var shouldEmit062 = !isInsideParallelOuterLoop;
        if (isFpRunningTotal)
        {
            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.FloatingPointRunningTotal, line, target, target.Name, shouldEmit062,
                $"Floating-point running total on '{target.Name}'."));
        }
        else if (rhs is not null && CudaLoopIndexAnalysis.UnwrapConversion(rhs) is IBinaryOperation { OperatorKind: BinaryOperatorKind.Multiply })
        {
            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.FloatingPointDotProduct, line, target, target.Name, shouldEmit062,
                $"Floating-point dot product accumulated into '{target.Name}'."));
        }
        else
        {
            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.FloatingPointSum, line, target, target.Name, shouldEmit062,
                $"Floating-point sum accumulated into '{target.Name}'."));
        }
    }

    private static void DetectMinMaxReductions(
        List<IOperation> statements,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
        {
            if (stmt is IConditionalOperation { WhenFalse: null } cond &&
                UnwrapStatement(cond.WhenTrue) is ISimpleAssignmentOperation assign &&
                cond.Condition is IBinaryOperation cmp &&
                cmp.OperatorKind is BinaryOperatorKind.GreaterThan or BinaryOperatorKind.GreaterThanOrEqual or
                    BinaryOperatorKind.LessThan or BinaryOperatorKind.LessThanOrEqual)
            {
                var target = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target);
                if (target is null || summary.DeclaredInsideLoop.Contains(target))
                    continue;
                var lhs = CudaLoopIndexAnalysis.TryGetRootSymbol(cmp.LeftOperand);
                var rhs = CudaLoopIndexAnalysis.TryGetRootSymbol(cmp.RightOperand);
                var valSym = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Value);
                var matchesCmp = (SymbolEqualityComparer.Default.Equals(target, rhs) && lhs is not null && SymbolEqualityComparer.Default.Equals(lhs, valSym)) ||
                    (SymbolEqualityComparer.Default.Equals(target, lhs) && rhs is not null && SymbolEqualityComparer.Default.Equals(rhs, valSym));
                if (matchesCmp)
                {
                    matches.Add(new CudaKnownPatternMatch(
                        CudaKnownPatternKind.MinMaxReduction, CudaLoopBodyCollector.GetLine(cond), target, target.Name, false,
                        $"Min/max reduction on '{target.Name}'."));
                }
            }
            else if (UnwrapStatement(stmt) is ISimpleAssignmentOperation callAssign &&
                     CudaLoopIndexAnalysis.UnwrapConversion(callAssign.Value) is IInvocationOperation inv &&
                     inv.TargetMethod.Name is "Min" or "Max" &&
                     inv.Arguments.Length == 2)
            {
                var target = CudaLoopIndexAnalysis.TryGetRootSymbol(callAssign.Target);
                if (target is null || summary.DeclaredInsideLoop.Contains(target))
                    continue;
                var a0 = CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Arguments[0].Value);
                var a1 = CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Arguments[1].Value);
                if (SymbolEqualityComparer.Default.Equals(target, a0) && !ReferencesSymbol(inv.Arguments[1].Value, target) ||
                    SymbolEqualityComparer.Default.Equals(target, a1) && !ReferencesSymbol(inv.Arguments[0].Value, target))
                {
                    matches.Add(new CudaKnownPatternMatch(
                        CudaKnownPatternKind.MinMaxReduction, CudaLoopBodyCollector.GetLine(callAssign), target, target.Name, false,
                        $"Min/max reduction on '{target.Name}' via {inv.TargetMethod.Name}."));
                }
            }
        }
    }

    private static void DetectHistogramPatterns(
        IOperation body,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        foreach (ref var access in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            if (!access.IsWrite || !access.IsReadAndWrite)
                continue;
            if (!IsWholeNumberType(access.Origin.ElementType))
                continue;
            if (!access.Indices.Any(static i => i.Kind == CudaLoopIndexKind.Indirect))
                continue;

            if (access.Operation.Parent is IIncrementOrDecrementOperation or ICompoundAssignmentOperation { OperatorKind: BinaryOperatorKind.Add or BinaryOperatorKind.Subtract })
            {
                matches.Add(new CudaKnownPatternMatch(
                    CudaKnownPatternKind.Histogram, access.SourceLine, access.BaseSymbol, access.BaseSymbol.Name, false,
                    $"Histogram update on '{access.BaseSymbol.Name}' with indirect index."));
            }
        }
    }

    private static void DetectFilterToList(
        CudaLoopBodySummary summary,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        foreach (ref var listTargetRef in CollectionsMarshal.AsSpan(summary.ListAddTargets))
        {
            var listTarget = listTargetRef;
            var hasConflictingIndex = summary.MemoryAccesses.Any(a =>
                SymbolEqualityComparer.Default.Equals(a.BaseSymbol, listTarget));
            if (hasConflictingIndex)
                continue;

            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.FilterToList,
                summary.FirstMutationLine.GetValueOrDefault(listTarget),
                listTarget,
                listTarget.Name,
                false,
                $"Filter/append into list '{listTarget.Name}'."));
        }
    }

    private static void DetectFirstMatchSearch(
        CudaLoopBodySummary summary,
        CudaLoopInductionInfo induction,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        if (!summary.HasReturn)
            return;

        var hasCallerWrites = summary.MemoryAccesses.Any(static a =>
            a.IsWrite && a.Origin.Kind is not CudaStorageOriginKind.LocalAllocationInsideLoop);
        var hasExternalScalarWrites = summary.Scalars.Values.Any(static s =>
            s.HasWrite && (s.IsRefOrOutParameter || s.IsFieldOrStatic || s.IsLiveOutAfterLoop));
        if (hasCallerWrites || hasExternalScalarWrites || summary.ListMutatedTargets.Count > 0)
            return;

        matches.Add(new CudaKnownPatternMatch(
            CudaKnownPatternKind.FirstMatchSearch,
            induction.VariableLine,
            induction.VariableSymbol,
            induction.VariableName,
            false,
            $"Early-return first-match search over '{induction.VariableName}'."));
    }

    private static void DetectEarlyExitBreakWithWrites(
        CudaLoopBodySummary summary,
        CudaLoopInductionInfo induction,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        if (!summary.HasBreak)
            return;

        var hasWrites = summary.MemoryAccesses.Any(static a => a.IsWrite) ||
            summary.Scalars.Values.Any(static s => s.HasWrite) ||
            summary.ListMutatedTargets.Count > 0;
        if (!hasWrites)
            return;

        matches.Add(new CudaKnownPatternMatch(
            CudaKnownPatternKind.EarlyExitBreakWithWrites,
            induction.VariableLine,
            induction.VariableSymbol,
            induction.VariableName,
            false,
            $"Loop over '{induction.VariableName}' exits early with 'break' and performs writes."));
    }

    private static void DetectInterlockedPatterns(
        IOperation body,
        ImmutableArray<CudaKnownPatternMatch>.Builder matches)
    {
        foreach (var inv in body.DescendantsAndSelf().OfType<IInvocationOperation>())
        {
            if (!string.Equals(inv.TargetMethod.ContainingType?.ToDisplayString(), "System.Threading.Interlocked", StringComparison.Ordinal))
                continue;
            if (inv.TargetMethod.Name is not ("Increment" or "Decrement" or "Add"))
                continue;
            var target = inv.Arguments.Length > 0 ? CudaLoopIndexAnalysis.TryGetRootSymbol(inv.Arguments[0].Value) : null;
            matches.Add(new CudaKnownPatternMatch(
                CudaKnownPatternKind.CountOrUncheckedIntegerSum,
                CudaLoopBodyCollector.GetLine(inv),
                target,
                target?.Name,
                false,
                $"Interlocked.{inv.TargetMethod.Name} reduction on '{target?.Name}'."));
        }
    }

    private static void DetectLoopFission(
        List<IOperation> statements,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyDictionary<ISymbol, ISymbol?> loopBoundsByVar,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        if (statements.Count < 2 || summary.HasBreak || summary.HasReturn || summary.HasGotoOutOfLoop)
            return;

        var carriedScalars = summary.Scalars.Values
            .Where(static s => s.HasWrite && (s.ReadBeforeWrite || s.IsRefOrOutParameter || s.IsFieldOrStatic))
            .Select(static s => s.Symbol)
            .ToHashSet(SymbolEqualityComparer.Default);
        if (carriedScalars.Count == 0)
            return;

        int? firstIndependentWriteIndex = null;
        string? writeArrayName = null;
        for (var i = 0; i < statements.Count; i++)
        {
            if (!TryUnwrapFissionStatement(statements[i], out var targetOp, out var valueOp, out var lhsSym))
                continue;

            if (lhsSym is not null && carriedScalars.Contains(lhsSym))
            {
                if (firstIndependentWriteIndex is not null && i > firstIndependentWriteIndex.Value)
                {
                    rewrites.Add(new CudaLoopRewriteMatch(
                        CudaLoopRewriteKind.LoopFission,
                        CudaLoopBodyCollector.GetLine(statements[firstIndependentWriteIndex.Value]),
                        writeArrayName,
                        lhsSym.Name,
                        CudaLoopBodyCollector.GetLine(statements[i]),
                        $"Array write to '{writeArrayName}' can split into a parallel loop before updating '{lhsSym.Name}'."));
                    return;
                }

                // A carried scalar written before the array write blocks splitting a[i] ahead of it.
                return;
            }

            if (targetOp is IArrayElementReferenceOperation or IPropertyReferenceOperation { Property.IsIndexer: true })
            {
                var access = summary.MemoryAccesses.FirstOrDefault(a => ReferenceEquals(a.Operation, targetOp));
                var readsCarried = valueOp is not null && carriedScalars.Any(s => ReferencesSymbol(valueOp, s));
                if (access is not null && !readsCarried &&
                    CudaLoopIndexAnalysis.IsWriteInjective(access.Indices, induction.VariableSymbol, outerInductionVars, loopBoundsByVar))
                {
                    firstIndependentWriteIndex ??= i;
                    writeArrayName ??= access.BaseSymbol.Name;
                }
            }
        }
    }

    private static bool TryUnwrapFissionStatement(
        IOperation statement,
        out IOperation? targetOp,
        out IOperation? valueOp,
        out ISymbol? lhsSym)
    {
        targetOp = null;
        valueOp = null;
        lhsSym = null;

        switch (UnwrapStatement(statement))
        {
            case ISimpleAssignmentOperation assign:
                targetOp = assign.Target;
                valueOp = assign.Value;
                lhsSym = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target);
                return true;
            case ICompoundAssignmentOperation compound:
                targetOp = compound.Target;
                valueOp = compound.Value;
                lhsSym = CudaLoopIndexAnalysis.TryGetRootSymbol(compound.Target);
                return true;
            case IIncrementOrDecrementOperation incDec:
                targetOp = incDec.Target;
                lhsSym = CudaLoopIndexAnalysis.TryGetRootSymbol(incDec.Target);
                return true;
            default:
                return false;
        }
    }

    private static void DetectScratchPrivatization(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        var candidateSymbols = summary.MemoryAccesses
            .Select(static a => a.BaseSymbol)
            .Distinct(SymbolEqualityComparer.Default)
            .Where(s => originTracker.Resolve(s, summary.DeclaredInsideLoop.Contains(s)).Kind ==
                CudaStorageOriginKind.LocalAllocationOutsideLoop);

        foreach (var scratch in candidateSymbols)
        {
            var accesses = summary.MemoryAccesses
                .Where(a => SymbolEqualityComparer.Default.Equals(a.BaseSymbol, scratch))
                .OrderBy(static a => a.SourceLine)
                .ToList();
            if (accesses.Count < 2)
                continue;

            if (CudaLoopAnalyzer.IsSymbolReadOutsideLoop(scratch, loop, methodBody))
                continue;

            var firstWriteLine = accesses.FirstOrDefault(static a => a.IsWrite)?.SourceLine;
            var firstReadLine = accesses.FirstOrDefault(static a => !a.IsWrite)?.SourceLine;
            if (firstWriteLine is null || firstReadLine is null)
                continue;

            var innerFillLoop = summary.DirectChildLoops.FirstOrDefault(child =>
                child.Body.DescendantsAndSelf().Any(node =>
                    node is IArrayElementReferenceOperation arr &&
                    SymbolEqualityComparer.Default.Equals(CudaLoopIndexAnalysis.TryGetRootSymbol(arr.ArrayReference), scratch)));
            var firstAccessIsWrite = accesses[0].IsWrite && !accesses[0].IsReadAndWrite &&
                (!accesses[0].IsConditional || innerFillLoop is not null);
            if (!firstAccessIsWrite)
                continue;
            if (innerFillLoop is null && firstWriteLine > firstReadLine)
                continue;

            if (innerFillLoop is not null &&
                CudaLoopBodyCollector.GetLine(innerFillLoop) > firstReadLine)
            {
                continue;
            }

            rewrites.Add(new CudaLoopRewriteMatch(
                CudaLoopRewriteKind.ScratchPrivatization,
                firstWriteLine.Value,
                scratch.Name,
                induction.VariableName,
                null,
                $"Local buffer '{scratch.Name}' is refilled before read in each iteration and unread after the loop; each thread can own a private copy."));
        }
    }

    private static void DetectConditionalWrites(
        IOperation body,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        foreach (var assign in body.DescendantsAndSelf().OfType<ISimpleAssignmentOperation>())
        {
            if (assign.Target is not IArrayElementReferenceOperation and not IPropertyReferenceOperation { Property.IsIndexer: true })
                continue;

            if (CudaLoopIndexAnalysis.UnwrapConversion(assign.Value) is not IConditionalOperation { WhenFalse: { } whenFalse } ternary)
                continue;

            var targetText = assign.Target.Syntax.ToString();
            var trueText = CudaLoopIndexAnalysis.UnwrapConversion(ternary.WhenTrue).Syntax.ToString();
            var falseText = CudaLoopIndexAnalysis.UnwrapConversion(whenFalse).Syntax.ToString();
            if (!string.Equals(targetText, trueText, StringComparison.Ordinal) &&
                !string.Equals(targetText, falseText, StringComparison.Ordinal))
            {
                continue;
            }

            var targetBase = assign.Target is IArrayElementReferenceOperation arr
                ? CudaLoopIndexAnalysis.TryGetRootSymbol(arr.ArrayReference)?.Name
                : assign.Target is IPropertyReferenceOperation prop
                    ? CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance)?.Name
                    : targetText;

            rewrites.Add(new CudaLoopRewriteMatch(
                CudaLoopRewriteKind.ConditionalWrite,
                CudaLoopBodyCollector.GetLine(assign),
                targetBase,
                null,
                null,
                $"Assignment '{assign.Syntax}' keeps '{targetText}' unchanged on one branch and can become a conditional write."));
        }
    }

    private static bool CanFuseLoops(
        CudaLoopInductionInfo first,
        CudaLoopBodySummary firstSummary,
        CudaLoopInductionInfo second,
        CudaLoopBodySummary secondSummary,
        out string sharedArrayName)
    {
        sharedArrayName = string.Empty;
        if (!first.IsCanonical || !second.IsCanonical ||
            first.VariableSymbol is null || second.VariableSymbol is null)
        {
            return false;
        }

        if (first.StartConstant != second.StartConstant ||
            !string.Equals(first.StartText, second.StartText, StringComparison.Ordinal) ||
            first.BoundKind != second.BoundKind ||
            first.StepConstant != second.StepConstant ||
            first.StepDirection != second.StepDirection)
        {
            return false;
        }

        var boundsMatch = (first.BoundConstant is not null && first.BoundConstant == second.BoundConstant) ||
            string.Equals(first.BoundText, second.BoundText, StringComparison.Ordinal);
        if (!boundsMatch)
            return false;

        if (firstSummary.HasBreak || firstSummary.HasReturn || firstSummary.HasGotoOutOfLoop ||
            secondSummary.HasBreak || secondSummary.HasReturn || secondSummary.HasGotoOutOfLoop)
        {
            return false;
        }

        var firstWrites = firstSummary.MemoryAccesses.Where(static a => a.IsWrite).ToList();
        var sharedFound = false;
        foreach (ref var write in CollectionsMarshal.AsSpan(firstWrites))
        {
            foreach (ref var read in CollectionsMarshal.AsSpan(secondSummary.MemoryAccesses))
            {
                if (!SymbolEqualityComparer.Default.Equals(write.BaseSymbol, read.BaseSymbol))
                    continue;
                sharedFound = true;
                sharedArrayName = write.BaseSymbol.Name;
                if (CudaLoopIndexAnalysis.ReadsLaterStep(
                        write.Indices, read.Indices, first.VariableSymbol, second.VariableSymbol, first.StepDirection))
                {
                    return false;
                }
            }
        }

        return sharedFound;
    }

    private static bool TryMatchScalarAccumulation(
        IOperation inner,
        out ISymbol? target,
        out IOperation? rhs,
        out BinaryOperatorKind opKind,
        out bool isChecked,
        out int line)
    {
        target = null;
        rhs = null;
        opKind = BinaryOperatorKind.None;
        isChecked = false;
        line = CudaLoopBodyCollector.GetLine(inner);

        if (inner is IIncrementOrDecrementOperation incDec)
        {
            if (incDec.Target is not ILocalReferenceOperation and not IParameterReferenceOperation and not IFieldReferenceOperation)
                return false;
            target = CudaLoopIndexAnalysis.TryGetRootSymbol(incDec.Target);
            opKind = incDec.Kind == OperationKind.Increment ? BinaryOperatorKind.Add : BinaryOperatorKind.Subtract;
            isChecked = incDec.IsChecked;
            return target is not null;
        }

        if (inner is ICompoundAssignmentOperation compound)
        {
            if (compound.Target is not ILocalReferenceOperation and not IParameterReferenceOperation and not IFieldReferenceOperation)
                return false;
            target = CudaLoopIndexAnalysis.TryGetRootSymbol(compound.Target);
            rhs = compound.Value;
            opKind = compound.OperatorKind;
            isChecked = compound.IsChecked;
            return target is not null;
        }

        if (inner is ISimpleAssignmentOperation assign &&
            CudaLoopIndexAnalysis.UnwrapConversion(assign.Value) is IBinaryOperation bin)
        {
            if (assign.Target is not ILocalReferenceOperation and not IParameterReferenceOperation and not IFieldReferenceOperation)
                return false;
            target = CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target);
            if (target is null)
                return false;
            var leftSym = CudaLoopIndexAnalysis.TryGetRootSymbol(bin.LeftOperand);
            var rightSym = CudaLoopIndexAnalysis.TryGetRootSymbol(bin.RightOperand);
            if (SymbolEqualityComparer.Default.Equals(leftSym, target))
            {
                rhs = bin.RightOperand;
                opKind = bin.OperatorKind;
                isChecked = bin.IsChecked;
                return true;
            }

            if (bin.OperatorKind is BinaryOperatorKind.Add or BinaryOperatorKind.Multiply &&
                SymbolEqualityComparer.Default.Equals(rightSym, target))
            {
                rhs = bin.LeftOperand;
                opKind = bin.OperatorKind;
                isChecked = bin.IsChecked;
                return true;
            }
        }

        return false;
    }

    private static Dictionary<ISymbol, int> CountSymbolReferencesOutsideUpdate(List<IOperation> statements)
    {
        var counts = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
        {
            var inner = UnwrapPossibleIfSingleBody(stmt, out var cond);
            if (cond is not null)
                CountReads(cond, counts);

            if (inner is null)
                continue;

            if (TryMatchScalarAccumulation(inner, out var target, out var rhs, out _, out _, out _) && target is not null)
            {
                if (rhs is not null)
                    CountReads(rhs, counts);
                continue;
            }

            CountReads(inner, counts);
        }

        return counts;
    }

    private static void CountReads(IOperation op, Dictionary<ISymbol, int> counts)
    {
        foreach (var node in op.DescendantsAndSelf())
        {
            if (node is ILocalReferenceOperation or IParameterReferenceOperation or IFieldReferenceOperation)
            {
                var sym = CudaLoopIndexAnalysis.TryGetRootSymbol(node);
                if (sym is not null)
                    counts[sym] = counts.GetValueOrDefault(sym) + 1;
            }
        }
    }

    private static bool ReferencesSymbol(IOperation op, ISymbol target) =>
        op.DescendantsAndSelf().Any(node =>
            SymbolEqualityComparer.Default.Equals(CudaLoopIndexAnalysis.TryGetRootSymbol(node), target));

    private static List<IOperation> FlattenStatements(IOperation body) =>
        body is IBlockOperation block
            ? [.. block.Operations]
            : [body];

    private static IOperation? UnwrapStatement(IOperation op) =>
        op is IExpressionStatementOperation stmt ? stmt.Operation : op;

    private static IOperation? UnwrapPossibleIfSingleBody(IOperation stmt, out IOperation? cond)
    {
        cond = null;
        if (stmt is IConditionalOperation { WhenFalse: null } ifOp)
        {
            cond = ifOp.Condition;
            var body = ifOp.WhenTrue is IBlockOperation { Operations: [var single] } ? single : ifOp.WhenTrue;
            return UnwrapStatement(body);
        }

        return UnwrapStatement(stmt);
    }

    private static bool IsWholeNumberType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_SByte or SpecialType.System_Byte or SpecialType.System_Int16 or
            SpecialType.System_UInt16 or SpecialType.System_Int32 or SpecialType.System_UInt32 or
            SpecialType.System_Int64 or SpecialType.System_UInt64 or SpecialType.System_IntPtr or SpecialType.System_UIntPtr;

    private static bool IsFloatingPointType(ITypeSymbol? type) =>
        type?.SpecialType is SpecialType.System_Single or SpecialType.System_Double;

    private static ITypeSymbol? GetSymbolType(ISymbol symbol) => symbol switch
    {
        ILocalSymbol local => local.Type,
        IParameterSymbol parameter => parameter.Type,
        IFieldSymbol field => field.Type,
        IPropertySymbol property => property.Type,
        _ => null
    };
}
