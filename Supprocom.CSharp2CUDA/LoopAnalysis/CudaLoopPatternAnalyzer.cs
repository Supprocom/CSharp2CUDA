using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;
using Microsoft.CodeAnalysis.Text;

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
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar) =>
        DetectLoopLocalRewrites(
            loop, methodBody, induction, summary, originTracker, loopRangesByVar, symbolReadSpans: null);

    internal static ImmutableArray<CudaLoopRewriteMatch> DetectLoopLocalRewrites(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar,
        IReadOnlyDictionary<ISymbol, List<TextSpan>>? symbolReadSpans)
    {
        var rewrites = ImmutableArray.CreateBuilder<CudaLoopRewriteMatch>();
        var statements = FlattenStatements(loop.Body);

        DetectLoopFission(statements, induction, summary, loopRangesByVar, rewrites);
        DetectScratchPrivatization(loop, methodBody, induction, summary, originTracker, symbolReadSpans, rewrites);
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
        var readCounts = CountSymbolReferencesOutsideUpdate(statements, out var updateCounts);
        foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
        {
            var inner = UnwrapPossibleIfSingleBody(stmt, out _);
            if (inner is null)
                continue;

            if (TryMatchScalarAccumulation(inner, out var target, out var rhs, out var opKind, out var isChecked, out var line))
            {
                if (target is null || summary.DeclaredInsideLoop.Contains(target))
                    continue;
                if (updateCounts.GetValueOrDefault(target) != 1)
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
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        if (statements.Count < 2 || summary.HasBreak || summary.HasReturn || summary.HasGotoOutOfLoop ||
            summary.HasThrow || summary.HasTryCatchInsideLoop || summary.HasUnresolvedMemoryWrite ||
            summary.RandomAccesses.Count > 0 || summary.Calls.Any(static c => !c.IsAnalyzedPure) ||
            summary.ExceptionSources.Any(static e => !e.IsLimitComputable))
        {
            return;
        }

        var carriedScalars = summary.Scalars.Values
            .Where(static s => s.HasWrite && (s.ReadBeforeWrite || s.IsRefOrOutParameter || s.IsFieldOrStatic))
            .Select(static s => s.Symbol)
            .ToHashSet(SymbolEqualityComparer.Default);
        if (carriedScalars.Count == 0)
            return;

        var taintedLocals = ComputeTaintedLocals(statements, carriedScalars);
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
                var readsTainted = valueOp is not null && taintedLocals.Any(s => ReferencesSymbol(valueOp, s));
                if (access is not null && !readsTainted &&
                    IsSelfIndependentWrite(access, summary) &&
                    CudaLoopIndexAnalysis.IsWriteInjective(access.Indices, induction.VariableSymbol, loopRangesByVar))
                {
                    firstIndependentWriteIndex ??= i;
                    writeArrayName ??= access.BaseSymbol.Name;
                }
            }
        }
    }

    private static HashSet<ISymbol> ComputeTaintedLocals(List<IOperation> statements, HashSet<ISymbol> carriedScalars)
    {
        var tainted = new HashSet<ISymbol>(carriedScalars, SymbolEqualityComparer.Default);
        var changed = true;
        while (changed)
        {
            changed = false;
            foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
            {
                foreach (var node in stmt.DescendantsAndSelf())
                {
                    if (node is IVariableDeclaratorOperation { Initializer.Value: { } init } decl &&
                        tainted.Any(t => ReferencesSymbol(init, t)) &&
                        tainted.Add(decl.Symbol))
                    {
                        changed = true;
                    }
                    else if (node is ISimpleAssignmentOperation assign &&
                             CudaLoopIndexAnalysis.TryGetRootSymbol(assign.Target) is ILocalSymbol local &&
                             tainted.Any(t => ReferencesSymbol(assign.Value, t)) &&
                             tainted.Add(local))
                    {
                        changed = true;
                    }
                }
            }
        }

        return tainted;
    }

    private static bool IsSelfIndependentWrite(CudaMemoryAccess write, CudaLoopBodySummary summary)
    {
        foreach (ref var other in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            if (ReferenceEquals(write, other))
                continue;

            var sameStorage = SymbolEqualityComparer.Default.Equals(write.BaseSymbol, other.BaseSymbol);
            if (!sameStorage && !CudaOriginTracker.CanOriginsAlias(write.Origin, other.Origin))
                continue;

            if (!CudaLoopIndexAnalysis.AreProvablyIdentical(write.Indices, other.Indices))
                return false;
        }

        return true;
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
        IReadOnlyDictionary<ISymbol, List<TextSpan>>? symbolReadSpans,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        var byScratch = GroupScratchAccesses(summary, originTracker);
        if (byScratch is null)
            return;

        foreach (var (scratch, accesses) in byScratch)
        {
            if (accesses.Count < 2 ||
                CudaLoopAnalyzer.IsSymbolReadOutsideLoop(scratch, loop, methodBody, symbolReadSpans))
            {
                continue;
            }

            EnsureSortedBySequence(accesses);
            var firstRead = FindFirstRead(accesses);
            if (firstRead is null || !accesses[0].IsWrite || accesses[0].IsReadAndWrite)
                continue;

            var fillLoop = FindFillLoop(summary, scratch, firstRead.SequenceIndex);
            var directOverwriteCoversAllReads = !accesses[0].IsConditional &&
                DoDirectOverwritesCoverAllReads(accesses);
            if (fillLoop is null && !directOverwriteCoversAllReads)
                continue;

            rewrites.Add(new CudaLoopRewriteMatch(
                CudaLoopRewriteKind.ScratchPrivatization,
                accesses[0].SourceLine,
                scratch.Name,
                induction.VariableName,
                null,
                $"Local buffer '{scratch.Name}' is refilled before read in each iteration and unread after the loop; each thread can own a private copy."));
        }
    }

    private static Dictionary<ISymbol, List<CudaMemoryAccess>>? GroupScratchAccesses(
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker)
    {
        Dictionary<ISymbol, List<CudaMemoryAccess>>? byScratch = null;
        foreach (ref readonly var access in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            var symbol = access.BaseSymbol;
            if (byScratch is not null && byScratch.TryGetValue(symbol, out var existing))
            {
                existing.Add(access);
                continue;
            }
            if (originTracker.Resolve(symbol, summary.DeclaredInsideLoop.Contains(symbol)) is not
                { Kind: CudaStorageOriginKind.LocalAllocationOutsideLoop, IsEscaped: false })
            {
                continue;
            }
            byScratch ??= new Dictionary<ISymbol, List<CudaMemoryAccess>>(SymbolEqualityComparer.Default);
            byScratch[symbol] = [access];
        }
        return byScratch;
    }

    private static void EnsureSortedBySequence(List<CudaMemoryAccess> accesses)
    {
        for (var i = 1; i < accesses.Count; i++)
        {
            if (accesses[i].SequenceIndex < accesses[i - 1].SequenceIndex)
            {
                accesses.Sort(static (left, right) => left.SequenceIndex.CompareTo(right.SequenceIndex));
                return;
            }
        }
    }

    private static CudaMemoryAccess? FindFirstRead(List<CudaMemoryAccess> accesses)
    {
        foreach (ref readonly var access in CollectionsMarshal.AsSpan(accesses))
        {
            if (!access.IsWrite)
                return access;
        }
        return null;
    }

    private static ILoopOperation? FindFillLoop(
        CudaLoopBodySummary summary,
        ISymbol scratch,
        int firstReadSequence)
    {
        foreach (ref readonly var child in CollectionsMarshal.AsSpan(summary.DirectChildLoops))
        {
            if (summary.UnconditionalDirectChildLoops.Contains(child) &&
                summary.DirectChildLoopWrittenArrays.TryGetValue(child, out var written) &&
                written.Contains(scratch) &&
                summary.DirectChildLoopSeq.GetValueOrDefault(child, int.MaxValue) < firstReadSequence)
            {
                return child;
            }
        }
        return null;
    }

    private static bool DoDirectOverwritesCoverAllReads(List<CudaMemoryAccess> accesses)
    {
        foreach (ref readonly var read in CollectionsMarshal.AsSpan(accesses))
        {
            if (read.IsWrite)
                continue;
            var covered = false;
            foreach (ref readonly var write in CollectionsMarshal.AsSpan(accesses))
            {
                if (write.IsWrite && !write.IsReadAndWrite && !write.IsConditional &&
                    write.SequenceIndex < read.SequenceIndex &&
                    CudaLoopIndexAnalysis.AreProvablyIdentical(write.Indices, read.Indices))
                {
                    covered = true;
                    break;
                }
            }
            if (!covered)
                return false;
        }
        return true;
    }

    private static void DetectConditionalWrites(
        IOperation body,
        ImmutableArray<CudaLoopRewriteMatch>.Builder rewrites)
    {
        foreach (var assign in body.DescendantsAndSelf().OfType<ISimpleAssignmentOperation>())
        {
            if (!IsBuiltInPureIndexedPlace(assign.Target))
                continue;

            if (CudaLoopIndexAnalysis.UnwrapConversion(assign.Value) is not IConditionalOperation { WhenFalse: { } whenFalse } ternary)
                continue;

            var trueExpr = CudaLoopIndexAnalysis.UnwrapConversion(ternary.WhenTrue);
            var falseExpr = CudaLoopIndexAnalysis.UnwrapConversion(whenFalse);
            if (!ArePureEquivalentPlaces(assign.Target, trueExpr) &&
                !ArePureEquivalentPlaces(assign.Target, falseExpr))
            {
                continue;
            }

            var targetBase = assign.Target is IArrayElementReferenceOperation arr
                ? CudaLoopIndexAnalysis.TryGetRootSymbol(arr.ArrayReference)?.Name
                : assign.Target is IPropertyReferenceOperation prop
                    ? CudaLoopIndexAnalysis.TryGetRootSymbol(prop.Instance)?.Name
                    : assign.Target.Syntax.ToString();

            rewrites.Add(new CudaLoopRewriteMatch(
                CudaLoopRewriteKind.ConditionalWrite,
                CudaLoopBodyCollector.GetLine(assign),
                targetBase,
                null,
                null,
                $"Assignment '{assign.Syntax}' keeps '{assign.Target.Syntax}' unchanged on one branch and can become a conditional write."));
        }
    }

    private static bool IsBuiltInPureIndexedPlace(IOperation op)
    {
        if (op is IArrayElementReferenceOperation arr)
            return arr.Indices.All(IsSideEffectFreeExpression);

        if (op is IPropertyReferenceOperation { Property.IsIndexer: true } prop)
        {
            var type = prop.Instance?.Type;
            var builtIn = CudaOriginTracker.IsSpanType(type) || CudaOriginTracker.IsListType(type) ||
                type?.SpecialType == SpecialType.System_String;
            return builtIn && prop.Arguments.All(static a => IsSideEffectFreeExpression(a.Value));
        }

        return false;
    }

    private static bool ArePureEquivalentPlaces(IOperation left, IOperation right)
    {
        if (left is IArrayElementReferenceOperation la && right is IArrayElementReferenceOperation ra)
        {
            var ls = CudaLoopIndexAnalysis.TryGetRootSymbol(la.ArrayReference);
            var rs = CudaLoopIndexAnalysis.TryGetRootSymbol(ra.ArrayReference);
            return ls is not null && SymbolEqualityComparer.Default.Equals(ls, rs) &&
                la.Indices.Length == ra.Indices.Length &&
                IndicesEquivalent(la.Indices, ra.Indices);
        }

        if (left is IPropertyReferenceOperation { Property.IsIndexer: true } lp &&
            right is IPropertyReferenceOperation { Property.IsIndexer: true } rp)
        {
            var ls = CudaLoopIndexAnalysis.TryGetRootSymbol(lp.Instance);
            var rs = CudaLoopIndexAnalysis.TryGetRootSymbol(rp.Instance);
            return ls is not null && SymbolEqualityComparer.Default.Equals(ls, rs) &&
                lp.Arguments.Length == rp.Arguments.Length &&
                IndicesEquivalent(lp.Arguments.Select(static a => a.Value).ToImmutableArray(),
                    rp.Arguments.Select(static a => a.Value).ToImmutableArray());
        }

        return false;
    }

    private static bool IndicesEquivalent(ImmutableArray<IOperation> left, ImmutableArray<IOperation> right)
    {
        for (var i = 0; i < left.Length; i++)
        {
            if (!ArePureExpressionsEqual(left[i], right[i]))
                return false;
        }

        return true;
    }

    private static bool ArePureExpressionsEqual(IOperation rawA, IOperation rawB)
    {
        var a = CudaLoopIndexAnalysis.UnwrapConversion(rawA);
        var b = CudaLoopIndexAnalysis.UnwrapConversion(rawB);
        if (!IsSideEffectFreeExpression(a) || !IsSideEffectFreeExpression(b))
            return false;

        if (CudaLoopIndexAnalysis.TryGetConstantInt64(a, out var ca) &&
            CudaLoopIndexAnalysis.TryGetConstantInt64(b, out var cb))
        {
            return ca == cb;
        }

        var sa = CudaLoopIndexAnalysis.TryGetRootSymbol(a);
        var sb = CudaLoopIndexAnalysis.TryGetRootSymbol(b);
        if (sa is not null && sb is not null)
            return SymbolEqualityComparer.Default.Equals(sa, sb);

        if (a is IBinaryOperation ba && b is IBinaryOperation bb && ba.OperatorKind == bb.OperatorKind)
        {
            return ArePureExpressionsEqual(ba.LeftOperand, bb.LeftOperand) &&
                ArePureExpressionsEqual(ba.RightOperand, bb.RightOperand);
        }

        return false;
    }

    private static bool IsSideEffectFreeExpression(IOperation rawOp)
    {
        foreach (var node in rawOp.DescendantsAndSelf())
        {
            if (node is IInvocationOperation or IAssignmentOperation or IIncrementOrDecrementOperation or
                IObjectCreationOperation or IThrowOperation)
            {
                return false;
            }

            if (node is IPropertyReferenceOperation prop && !prop.Property.IsIndexer &&
                prop.Property.Name is not ("Length" or "LongLength" or "Count" or "Rank"))
            {
                return false;
            }
        }

        return true;
    }

    private static bool CanFuseLoops(
        CudaLoopInductionInfo first,
        CudaLoopBodySummary firstSummary,
        CudaLoopInductionInfo second,
        CudaLoopBodySummary secondSummary,
        out string sharedArrayName)
    {
        sharedArrayName = string.Empty;
        if (!AreFusionHeadersCompatible(first, firstSummary, second, secondSummary))
            return false;

        if (HasCrossLoopScalarOrEffectConflict(firstSummary, secondSummary))
            return false;

        return CheckFusionMemoryPairs(first, firstSummary, second, secondSummary, out sharedArrayName);
    }

    private static bool AreFusionHeadersCompatible(
        CudaLoopInductionInfo first,
        CudaLoopBodySummary firstSummary,
        CudaLoopInductionInfo second,
        CudaLoopBodySummary secondSummary)
    {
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
        return boundsMatch &&
            !firstSummary.HasBreak && !firstSummary.HasReturn && !firstSummary.HasGotoOutOfLoop &&
            !secondSummary.HasBreak && !secondSummary.HasReturn && !secondSummary.HasGotoOutOfLoop;
    }

    private static bool HasCrossLoopScalarOrEffectConflict(
        CudaLoopBodySummary firstSummary,
        CudaLoopBodySummary secondSummary)
    {
        if (firstSummary.HasUnresolvedMemoryWrite || secondSummary.HasUnresolvedMemoryWrite ||
            firstSummary.HasThrow || secondSummary.HasThrow ||
            firstSummary.HasTryCatchInsideLoop || secondSummary.HasTryCatchInsideLoop ||
            firstSummary.RandomAccesses.Count > 0 || secondSummary.RandomAccesses.Count > 0 ||
            firstSummary.ListMutatedTargets.Count > 0 || secondSummary.ListMutatedTargets.Count > 0 ||
            firstSummary.Calls.Any(static c => !c.IsAnalyzedPure) ||
            secondSummary.Calls.Any(static c => !c.IsAnalyzedPure))
        {
            return true;
        }

        if (firstSummary.ExceptionSources.Count > 0 &&
            (secondSummary.ExceptionSources.Count > 0 ||
             secondSummary.MemoryAccesses.Any(static a => a.IsWrite) ||
             secondSummary.Scalars.Values.Any(static s => s.HasWrite)))
        {
            return true;
        }

        foreach (var (sym, s1) in firstSummary.Scalars)
        {
            if (secondSummary.Scalars.TryGetValue(sym, out var s2) && (s1.HasWrite || s2.HasWrite))
                return true;
        }

        return false;
    }

    private static bool CheckFusionMemoryPairs(
        CudaLoopInductionInfo first,
        CudaLoopBodySummary firstSummary,
        CudaLoopInductionInfo second,
        CudaLoopBodySummary secondSummary,
        out string sharedArrayName)
    {
        sharedArrayName = string.Empty;
        var sharedFound = false;

        foreach (ref var a1 in CollectionsMarshal.AsSpan(firstSummary.MemoryAccesses))
        {
            foreach (ref var a2 in CollectionsMarshal.AsSpan(secondSummary.MemoryAccesses))
            {
                if (!a1.IsWrite && !a2.IsWrite)
                    continue;

                var sameStorage = SymbolEqualityComparer.Default.Equals(a1.BaseSymbol, a2.BaseSymbol);
                var mayAlias = sameStorage || CudaOriginTracker.CanOriginsAlias(a1.Origin, a2.Origin);
                if (!mayAlias)
                    continue;

                if (sameStorage)
                {
                    sharedFound = true;
                    sharedArrayName = a1.BaseSymbol.Name;
                }

                if (a1.IsWrite && !a2.IsWrite && CudaLoopIndexAnalysis.ReadsLaterStep(
                        a1.Indices, a2.Indices, first.VariableSymbol!, second.VariableSymbol!, first.StepDirection))
                {
                    return false;
                }

                if (!a1.IsWrite && a2.IsWrite && CudaLoopIndexAnalysis.ReadsEarlierStep(
                        a1.Indices, a2.Indices, first.VariableSymbol!, second.VariableSymbol!, first.StepDirection))
                {
                    return false;
                }

                if (a1.IsWrite && a2.IsWrite && CudaLoopIndexAnalysis.HasDifferentFusionOffset(
                        a1.Indices, a2.Indices, first.VariableSymbol!, second.VariableSymbol!))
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

    private static Dictionary<ISymbol, int> CountSymbolReferencesOutsideUpdate(
        List<IOperation> statements,
        out Dictionary<ISymbol, int> updateCounts)
    {
        var counts = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        updateCounts = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        foreach (ref var stmt in CollectionsMarshal.AsSpan(statements))
        {
            var inner = UnwrapPossibleIfSingleBody(stmt, out var cond);
            if (cond is not null)
                CountReads(cond, counts);

            if (inner is null)
                continue;

            if (TryMatchScalarAccumulation(inner, out var target, out var rhs, out _, out _, out _) && target is not null)
            {
                updateCounts[target] = updateCounts.GetValueOrDefault(target) + 1;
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
