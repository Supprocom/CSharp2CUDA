using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal static class CudaLoopDependenceAnalyzer
{
    public static CudaLoopDependenceResult Analyze(
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar,
        ImmutableArray<CudaKnownPatternMatch> patterns,
        CudaLoopOrderKind requestedOrder,
        bool hasDuplicateVariableConflict,
        bool isInsideParallelOuterLoop)
    {
        var reasons = ImmutableArray.CreateBuilder<CudaLoopDependencyReason>();

        CheckInductionAndExits(induction, summary, reasons);
        CheckRandomAccesses(summary, reasons);
        CheckScalarDependencies(induction, summary, reasons);
        CheckMemoryAccesses(induction, summary, outerInductionVars, loopRangesByVar, reasons);
        CheckUnresolvedAccesses(induction, summary, reasons);
        CheckCalls(summary, reasons);

        var reasonList = reasons.ToImmutable();
        var verdict = ComputeVerdict(reasonList);
        return EvaluateOverride(
            induction,
            reasonList,
            verdict,
            patterns,
            requestedOrder,
            hasDuplicateVariableConflict,
            isInsideParallelOuterLoop);
    }

    public static CudaLoopDependenceResult EvaluateOverride(
        CudaLoopInductionInfo induction,
        ImmutableArray<CudaLoopDependencyReason> reasons,
        CudaLoopVerdict verdict,
        ImmutableArray<CudaKnownPatternMatch> patterns,
        CudaLoopOrderKind requestedOrder,
        bool hasDuplicateVariableConflict,
        bool isInsideParallelOuterLoop)
    {
        var loopVar = induction.VariableName ?? "<loop>";
        if (hasDuplicateVariableConflict)
        {
            return new CudaLoopDependenceResult(
                verdict,
                requestedOrder,
                CudaLoopExecutionMode.SequentialWithFinding,
                CudaLoopDiagnosticKind.DuplicateLoopVariableConflict,
                $"Multiple loops use variable '{loopVar}'. Rename one of the loops before applying [CudaLoop(\"{loopVar}\", ...)].",
                AllowsFreeOrderFloatingPointSum: false,
                reasons);
        }

        var isPureFpSum = IsPureFloatingPointSumLoop(patterns, reasons, induction);
        var shouldEmit062 = isPureFpSum && !isInsideParallelOuterLoop;

        return verdict switch
        {
            CudaLoopVerdict.ProvenIndependent => EvaluateIndependent(requestedOrder, reasons),
            CudaLoopVerdict.PossibleNotProven => EvaluatePossible(loopVar, requestedOrder, reasons),
            _ => EvaluateCarried(loopVar, requestedOrder, reasons, isPureFpSum, shouldEmit062)
        };
    }

    private static CudaLoopDependenceResult EvaluateIndependent(
        CudaLoopOrderKind order,
        ImmutableArray<CudaLoopDependencyReason> reasons) =>
        new(
            CudaLoopVerdict.ProvenIndependent,
            order,
            order == CudaLoopOrderKind.AsWritten
                ? CudaLoopExecutionMode.SequentialQuiet
                : CudaLoopExecutionMode.Parallel,
            CudaLoopDiagnosticKind.None,
            null,
            AllowsFreeOrderFloatingPointSum: false,
            reasons);

    private static CudaLoopDependenceResult EvaluatePossible(
        string loopVar,
        CudaLoopOrderKind order,
        ImmutableArray<CudaLoopDependencyReason> reasons)
    {
        if (order == CudaLoopOrderKind.AsWritten)
        {
            return new CudaLoopDependenceResult(
                CudaLoopVerdict.PossibleNotProven,
                order,
                CudaLoopExecutionMode.SequentialQuiet,
                CudaLoopDiagnosticKind.None,
                null,
                AllowsFreeOrderFloatingPointSum: false,
                reasons);
        }

        if (order == CudaLoopOrderKind.Any)
        {
            return new CudaLoopDependenceResult(
                CudaLoopVerdict.PossibleNotProven,
                order,
                CudaLoopExecutionMode.ParallelAssumed,
                CudaLoopDiagnosticKind.None,
                null,
                AllowsFreeOrderFloatingPointSum: false,
                reasons);
        }

        var primary = reasons.FirstOrDefault(static r => r.VerdictContribution == CudaLoopVerdict.PossibleNotProven)
            ?? reasons.FirstOrDefault();
        var message = primary?.Message
            ?? $"The loop over '{loopVar}' runs in order, because independence could not be proven. Add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] if safe, or CudaLoopOrder.AsWritten to silence this finding.";
        return new CudaLoopDependenceResult(
            CudaLoopVerdict.PossibleNotProven,
            order,
            CudaLoopExecutionMode.SequentialWithFinding,
            CudaLoopDiagnosticKind.Cs2Cuda052PossibleNotProven,
            message,
            AllowsFreeOrderFloatingPointSum: false,
            reasons);
    }

    private static CudaLoopDependenceResult EvaluateCarried(
        string loopVar,
        CudaLoopOrderKind order,
        ImmutableArray<CudaLoopDependencyReason> reasons,
        bool isPureFpSum,
        bool shouldEmit062)
    {
        if (order == CudaLoopOrderKind.AsWritten)
        {
            return new CudaLoopDependenceResult(
                CudaLoopVerdict.LoopCarriedDependency,
                order,
                CudaLoopExecutionMode.SequentialQuiet,
                CudaLoopDiagnosticKind.None,
                null,
                AllowsFreeOrderFloatingPointSum: false,
                reasons);
        }

        if (order == CudaLoopOrderKind.Any)
            return EvaluateCarriedAny(loopVar, order, reasons, isPureFpSum);

        if (isPureFpSum)
            return EvaluatePureFpSumDefault(loopVar, order, reasons, shouldEmit062);

        var primary = reasons.FirstOrDefault(static r => r.VerdictContribution == CudaLoopVerdict.LoopCarriedDependency)
            ?? reasons.FirstOrDefault();
        return new CudaLoopDependenceResult(
            CudaLoopVerdict.LoopCarriedDependency,
            order,
            CudaLoopExecutionMode.SequentialWithFinding,
            CudaLoopDiagnosticKind.Cs2Cuda053LoopCarriedDependency,
            primary?.Message ?? $"The loop over '{loopVar}' runs in order because each step depends on the one before.",
            AllowsFreeOrderFloatingPointSum: false,
            reasons);
    }

    private static CudaLoopDependenceResult EvaluateCarriedAny(
        string loopVar,
        CudaLoopOrderKind order,
        ImmutableArray<CudaLoopDependencyReason> reasons,
        bool isPureFpSum)
    {
        if (isPureFpSum)
        {
            return new CudaLoopDependenceResult(
                CudaLoopVerdict.LoopCarriedDependency,
                order,
                CudaLoopExecutionMode.ParallelAssumed,
                CudaLoopDiagnosticKind.None,
                null,
                AllowsFreeOrderFloatingPointSum: true,
                reasons);
        }

        var conflict = reasons.FirstOrDefault(static r => r.VerdictContribution == CudaLoopVerdict.LoopCarriedDependency)
            ?? reasons.FirstOrDefault();
        var symName = conflict?.SymbolNames.FirstOrDefault() ?? loopVar;
        var line = conflict?.SourceLine ?? 0;
        var conflictMsg = $"'{symName}' needs its value from the step before (line {line}), so the loop over '{loopVar}' can't run in any order. Remove [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)].";
        return new CudaLoopDependenceResult(
            CudaLoopVerdict.LoopCarriedDependency,
            order,
            CudaLoopExecutionMode.SequentialWithFinding,
            CudaLoopDiagnosticKind.Cs2Cuda054OverrideConflict,
            conflictMsg,
            AllowsFreeOrderFloatingPointSum: false,
            reasons);
    }

    private static CudaLoopDependenceResult EvaluatePureFpSumDefault(
        string loopVar,
        CudaLoopOrderKind order,
        ImmutableArray<CudaLoopDependencyReason> reasons,
        bool shouldEmit062)
    {
        var sumName = reasons.FirstOrDefault(static r => r.VerdictContribution == CudaLoopVerdict.LoopCarriedDependency)
            ?.SymbolNames.FirstOrDefault() ?? "sum";
        return new CudaLoopDependenceResult(
            CudaLoopVerdict.LoopCarriedDependency,
            order,
            shouldEmit062 ? CudaLoopExecutionMode.SequentialWithFinding : CudaLoopExecutionMode.SequentialQuiet,
            shouldEmit062 ? CudaLoopDiagnosticKind.Cs2Cuda062FloatingPointSumOrder : CudaLoopDiagnosticKind.None,
            shouldEmit062
                ? $"The loop over '{loopVar}' adds '{sumName}' in C#'s order, which is slower than a free order. [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] allows a free order: the last digits can then differ from C#. CudaLoopOrder.AsWritten keeps C#'s order without this finding."
                : null,
            AllowsFreeOrderFloatingPointSum: false,
            reasons);
    }

    private static bool IsPureFloatingPointSumLoop(
        ImmutableArray<CudaKnownPatternMatch> patterns,
        ImmutableArray<CudaLoopDependencyReason> reasons,
        CudaLoopInductionInfo induction)
    {
        if (!induction.IsCanonical)
            return false;

        var fpSumSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        var fpSumCounts = new Dictionary<ISymbol, int>(SymbolEqualityComparer.Default);
        var disqualifiedSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (var pattern in patterns)
        {
            if (pattern.TargetSymbol is null)
                continue;

            if (pattern.Kind is CudaKnownPatternKind.FloatingPointSum or
                CudaKnownPatternKind.FloatingPointDotProduct or
                CudaKnownPatternKind.FloatingPointRunningTotal)
            {
                fpSumSymbols.Add(pattern.TargetSymbol);
                fpSumCounts[pattern.TargetSymbol] = fpSumCounts.GetValueOrDefault(pattern.TargetSymbol) + 1;
            }
            else if (pattern.Kind == CudaKnownPatternKind.FloatingPointProduct)
            {
                disqualifiedSymbols.Add(pattern.TargetSymbol);
            }
        }

        if (fpSumSymbols.Count == 0)
            return false;

        foreach (var sym in fpSumSymbols)
        {
            if (disqualifiedSymbols.Contains(sym) || fpSumCounts.GetValueOrDefault(sym) != 1)
                return false;
        }

        var hasOtherDependency = false;
        foreach (var reason in reasons)
        {
            if (reason.VerdictContribution != CudaLoopVerdict.LoopCarriedDependency)
                continue;

            var onlyFpSumSymbol = reason.Kind is CudaLoopReasonKind.ScalarReadBeforeWrite or
                CudaLoopReasonKind.ScalarLiveOutWrite or
                CudaLoopReasonKind.ParameterOrFieldWrite &&
                reason.Symbols.Length == 1 &&
                fpSumSymbols.Contains(reason.Symbols[0]);
            if (!onlyFpSumSymbol)
            {
                hasOtherDependency = true;
                break;
            }
        }

        return !hasOtherDependency;
    }

    private static void CheckInductionAndExits(
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var loopVar = induction.VariableName ?? "<loop>";
        if (induction.IsInductionVariableMutated && induction.VariableSymbol is not null)
        {
            var line = summary.FirstMutationLine.GetValueOrDefault(induction.VariableSymbol, induction.VariableLine);
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.InductionVariableMutated,
                CudaLoopVerdict.LoopCarriedDependency,
                [induction.VariableSymbol],
                [loopVar],
                line,
                $"The loop over '{loopVar}' runs in order, because the body modifies '{loopVar}' (line {line}).",
                $"Do not modify '{loopVar}' inside the loop body."));
        }

        if (induction.MutatesLimit)
        {
            var limit = induction.MutatedLimitName ?? "limit";
            var line = induction.MutatedLimitLine ?? induction.VariableLine;
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.MutatedLimit,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                [limit],
                line,
                $"The loop over '{loopVar}' runs in order, because '{limit}' is modified inside the loop (line {line}).",
                $"Keep '{limit}' constant across iterations."));
        }

        if (!induction.IsCanonical && !induction.IsInductionVariableMutated && !induction.MutatesLimit)
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.NonCanonicalLoop,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                [loopVar],
                induction.VariableLine,
                $"The loop over '{loopVar}' runs in order, because it is not a canonical counted or collection loop.",
                "Rewrite as a canonical for/foreach loop with invariant bounds and constant step."));
        }

        CheckNonLocalExits(induction, loopVar, summary, reasons);
    }

    private static void CheckNonLocalExits(
        CudaLoopInductionInfo induction,
        string loopVar,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        if (summary.HasBreak)
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.NonLocalExit,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                ["break"],
                induction.VariableLine,
                $"The loop over '{loopVar}' runs in order, because 'break' decides whether later steps run.",
                "Remove 'break' or compute the stopping index first."));
        }

        if (summary.HasReturn)
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.NonLocalExit,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                ["return"],
                induction.VariableLine,
                $"The loop over '{loopVar}' runs in order, because 'return' exits before later steps run.",
                "Return after the loop or use a search pattern."));
        }

        if (summary.HasGotoOutOfLoop)
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.NonLocalExit,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                ["goto"],
                induction.VariableLine,
                $"The loop over '{loopVar}' runs in order, because 'goto' jumps out of the loop.",
                "Replace 'goto' with structured control flow."));
        }
    }

    private static void CheckRandomAccesses(
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var seen = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        foreach (ref var random in CollectionsMarshal.AsSpan(summary.RandomAccesses))
        {
            if (!seen.Add(random.RandomSymbol))
                continue;

            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.SharedRandom,
                CudaLoopVerdict.LoopCarriedDependency,
                [random.RandomSymbol],
                [random.Name],
                random.SourceLine,
                $"The loop runs in order, because '{random.Name}' is a shared Random instance (line {random.SourceLine}); each step gets the next number.",
                $"Create a deterministic per-step value instead of sharing '{random.Name}'."));
        }
    }

    private static void CheckScalarDependencies(
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var loopVar = induction.VariableName ?? "<loop>";
        var readArrayHint = summary.MemoryAccesses.FirstOrDefault(static a => !a.IsWrite)?.BaseSymbol.Name;
        var suggest = readArrayHint is not null
            ? $"It can become threads if each step calculates from '{readArrayHint}' alone."
            : "Give each step its own local value.";

        foreach (var scalar in summary.Scalars.Values)
        {
            if (!scalar.HasWrite)
                continue;

            if (scalar.IsRefOrOutParameter || scalar.IsFieldOrStatic)
            {
                var line = scalar.FirstReadBeforeWriteLine ?? scalar.FirstWriteLine ?? scalar.FirstLine;
                reasons.Add(new CudaLoopDependencyReason(
                    CudaLoopReasonKind.ParameterOrFieldWrite,
                    CudaLoopVerdict.LoopCarriedDependency,
                    [scalar.Symbol],
                    [scalar.Symbol.Name],
                    line,
                    $"The loop over '{loopVar}' runs in order, because '{scalar.Symbol.Name}' needs its value from the step before (line {line}). {suggest}",
                    suggest));
                continue;
            }

            if (scalar.ReadBeforeWrite)
            {
                var line = scalar.FirstReadBeforeWriteLine ?? scalar.FirstWriteLine ?? scalar.FirstLine;
                reasons.Add(new CudaLoopDependencyReason(
                    CudaLoopReasonKind.ScalarReadBeforeWrite,
                    CudaLoopVerdict.LoopCarriedDependency,
                    [scalar.Symbol],
                    [scalar.Symbol.Name],
                    line,
                    $"The loop over '{loopVar}' runs in order, because '{scalar.Symbol.Name}' needs its value from the step before (line {line}). {suggest}",
                    suggest));
                continue;
            }

            if (scalar.IsLocalDeclaredOutside && scalar.IsLiveOutAfterLoop)
            {
                var line = scalar.FirstWriteLine ?? scalar.FirstLine;
                reasons.Add(new CudaLoopDependencyReason(
                    CudaLoopReasonKind.ScalarLiveOutWrite,
                    CudaLoopVerdict.LoopCarriedDependency,
                    [scalar.Symbol],
                    [scalar.Symbol.Name],
                    line,
                    $"The loop over '{loopVar}' runs in order, because '{scalar.Symbol.Name}' is read after the loop (line {line}).",
                    $"Keep '{scalar.Symbol.Name}' local to each step or compute the final value directly."));
            }
        }
    }

    private static void CheckMemoryAccesses(
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var loopVar = induction.VariableName ?? "<loop>";

        foreach (ref readonly var write in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            if (!write.IsWrite || write.Origin.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop)
                continue;

            CheckSingleWriteInjectivity(induction, loopVar, write, loopRangesByVar, reasons);

            foreach (ref readonly var other in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
            {
                if (ReferenceEquals(write, other))
                    continue;
                if (other.Origin.Kind == CudaStorageOriginKind.LocalAllocationInsideLoop)
                    continue;

                if (SymbolEqualityComparer.Default.Equals(write.BaseSymbol, other.BaseSymbol) ||
                    (write.Origin.RootSymbol is not null && !write.Origin.IsSpanView && !other.Origin.IsSpanView &&
                     SymbolEqualityComparer.Default.Equals(write.Origin.RootSymbol, other.Origin.RootSymbol)))
                {
                    CheckSameStoragePair(induction, loopVar, write, other, outerInductionVars, reasons);
                    continue;
                }

                CheckDistinctStorageAliasPair(loopVar, write, other, reasons);
            }
        }

        foreach (ref var listTarget in CollectionsMarshal.AsSpan(summary.ListMutatedTargets))
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.SelfArrayDependence,
                CudaLoopVerdict.LoopCarriedDependency,
                [listTarget],
                [listTarget.Name],
                induction.VariableLine,
                $"The loop over '{loopVar}' runs in order, because mutating '{listTarget.Name}' depends on step order.",
                $"Write to a pre-sized array indexed by '{loopVar}' instead."));
        }
    }

    private static void CheckSingleWriteInjectivity(
        CudaLoopInductionInfo induction,
        string loopVar,
        CudaMemoryAccess write,
        IReadOnlyDictionary<ISymbol, CudaLoopRangeInfo> loopRangesByVar,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        if (CudaLoopIndexAnalysis.IsWriteInjective(write.Indices, induction.VariableSymbol, loopRangesByVar))
            return;

        CudaLoopIndexExpression? indirectIndex = null;
        foreach (var index in write.Indices)
        {
            if (index.Kind == CudaLoopIndexKind.Indirect)
            {
                indirectIndex = index;
                break;
            }
        }
        if (indirectIndex is not null)
        {
            ReportIndirectWrite(loopVar, write, indirectIndex, reasons);
            return;
        }

        var allInvariant = true;
        foreach (var index in write.Indices)
        {
            if (!index.IsInvariantIn(induction.VariableSymbol))
            {
                allInvariant = false;
                break;
            }
        }
        reasons.Add(new CudaLoopDependencyReason(
            CudaLoopReasonKind.SelfArrayDependence,
            allInvariant ? CudaLoopVerdict.LoopCarriedDependency : CudaLoopVerdict.PossibleNotProven,
            [write.BaseSymbol],
            [write.BaseSymbol.Name],
            write.SourceLine,
            $"The loop over '{loopVar}' runs in order, because multiple steps write the same place in '{write.BaseSymbol.Name}' (line {write.SourceLine}).",
            $"Index '{write.BaseSymbol.Name}' uniquely by '{loopVar}'."));
    }

    private static void ReportIndirectWrite(
        string loopVar,
        CudaMemoryAccess write,
        CudaLoopIndexExpression indirectIndex,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var idxCount = indirectIndex.IndirectSources.Length;
        var idxNames = idxCount > 0 ? new string[idxCount] : [];
        var symbols = ImmutableArray.CreateBuilder<ISymbol>(idxCount + 1);
        symbols.Add(write.BaseSymbol);
        var names = ImmutableArray.CreateBuilder<string>(idxCount + 1);
        names.Add(write.BaseSymbol.Name);
        var sourceIndex = 0;
        foreach (var source in indirectIndex.IndirectSources)
        {
            idxNames[sourceIndex++] = source.Name;
            symbols.Add(source);
            names.Add(source.Name);
        }
        var idxLabel = idxNames.Length > 0 ? string.Join(", ", idxNames) : "index";

        var isCompoundRmw = write.IsReadAndWrite && write.Operation.Parent is not Microsoft.CodeAnalysis.Operations.IIncrementOrDecrementOperation;
        reasons.Add(new CudaLoopDependencyReason(
            isCompoundRmw ? CudaLoopReasonKind.SelfArrayDependence : CudaLoopReasonKind.IndirectWrite,
            isCompoundRmw ? CudaLoopVerdict.LoopCarriedDependency : CudaLoopVerdict.PossibleNotProven,
            symbols.MoveToImmutable(),
            names.MoveToImmutable(),
            write.SourceLine,
            isCompoundRmw
                ? $"The loop over '{loopVar}' runs in order, because '{write.BaseSymbol.Name}' is read and written at indirect index '{idxLabel}' (line {write.SourceLine})."
                : $"The loop over '{loopVar}' runs in order, because two steps may write the same place in '{write.BaseSymbol.Name}'. Give each step its own place, or, if '{idxLabel}' never holds a number twice, add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)]. To keep the order without this finding, use CudaLoopOrder.AsWritten.",
            isCompoundRmw
                ? $"Give each step its own slot in '{write.BaseSymbol.Name}' instead of updating '{idxLabel}'."
                : $"Add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] if '{idxLabel}' has unique indices."));
    }

    private static void CheckSameStoragePair(
        CudaLoopInductionInfo induction,
        string loopVar,
        CudaMemoryAccess write,
        CudaMemoryAccess other,
        IReadOnlyCollection<ISymbol> outerInductionVars,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var hasIndirect = HasIndirectIndex(write.Indices) || HasIndirectIndex(other.Indices);
        if (!hasIndirect && CudaLoopIndexAnalysis.AreProvablyIdentical(write.Indices, other.Indices))
            return;

        if (!other.IsWrite &&
            CudaLoopIndexAnalysis.IsPivotSliceRead(write.Indices, other.Indices, induction.VariableSymbol, outerInductionVars))
        {
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.PivotSliceAlias,
                CudaLoopVerdict.PossibleNotProven,
                [write.BaseSymbol],
                [write.BaseSymbol.Name],
                other.SourceLine,
                $"The loop over '{loopVar}' runs in order, because steps read pivot slices of '{write.BaseSymbol.Name}' that other steps may write. Add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] if the data guarantees safety.",
                $"Add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] if pivot updates do not affect results."));
            return;
        }

        reasons.Add(new CudaLoopDependencyReason(
            CudaLoopReasonKind.SelfArrayDependence,
            CudaLoopVerdict.LoopCarriedDependency,
            [write.BaseSymbol],
            [write.BaseSymbol.Name],
            other.SourceLine,
            $"The loop over '{loopVar}' runs in order, because '{write.BaseSymbol.Name}' is accessed at different or indirect indices across steps (line {other.SourceLine}).",
            $"Write to a separate output buffer instead of reading and writing '{write.BaseSymbol.Name}' at different indices."));
    }

    private static void CheckDistinctStorageAliasPair(
        string loopVar,
        CudaMemoryAccess write,
        CudaMemoryAccess other,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        if (!CudaOriginTracker.CanOriginsAlias(write.Origin, other.Origin))
            return;

        var eitherSpan = write.Origin.IsSpanView || other.Origin.IsSpanView ||
            write.Origin.Kind == CudaStorageOriginKind.SpanParameter ||
            other.Origin.Kind == CudaStorageOriginKind.SpanParameter;

        if (!eitherSpan && CudaLoopIndexAnalysis.AreProvablyIdentical(write.Indices, other.Indices))
            return;

        var reasonKind = eitherSpan
            ? CudaLoopReasonKind.SpanMayOverlap
            : CudaLoopReasonKind.ArrayAliasDifferentIndex;
        var detail = eitherSpan
            ? $"'{write.BaseSymbol.Name}' and '{other.BaseSymbol.Name}' are spans that may partially overlap"
            : $"'{write.BaseSymbol.Name}' and '{other.BaseSymbol.Name}' may be the same array accessed at different indices";

        reasons.Add(new CudaLoopDependencyReason(
            reasonKind,
            CudaLoopVerdict.PossibleNotProven,
            [write.BaseSymbol, other.BaseSymbol],
            [write.BaseSymbol.Name, other.BaseSymbol.Name],
            other.SourceLine,
            $"The loop over '{loopVar}' runs in order, because {detail}. Add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)] if they cannot overlap, or CudaLoopOrder.AsWritten to silence this finding.",
            $"Use separate buffers for '{write.BaseSymbol.Name}' and '{other.BaseSymbol.Name}', or add [CudaLoop(\"{loopVar}\", CudaLoopOrder.Any)]."));
    }

    private static void CheckUnresolvedAccesses(
        CudaLoopInductionInfo induction,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        var loopVar = induction.VariableName ?? "<loop>";
        foreach (ref var access in CollectionsMarshal.AsSpan(summary.UnresolvedAccesses))
        {
            if (!access.IsWrite)
                continue;

            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.UnresolvedMemoryAccess,
                CudaLoopVerdict.LoopCarriedDependency,
                [],
                [access.SyntaxText],
                access.SourceLine,
                $"The loop over '{loopVar}' runs in order, because '{access.SyntaxText}' (line {access.SourceLine}) writes through an unresolved reference, pointer, field array, or jagged array.",
                $"Write directly to a uniquely indexed local or parameter array instead of '{access.SyntaxText}'."));
        }
    }

    private static void CheckCalls(
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason>.Builder reasons)
    {
        foreach (ref var call in CollectionsMarshal.AsSpan(summary.Calls))
        {
            if (call.IsAnalyzedPure)
                continue;

            var conflictsWithBody = CallWritesAccessedStorage(call.WrittenSymbols, summary.MemoryAccesses);
            var contribution = (call.WritesScalarOrGlobal || call.WritesNonInjectiveParam || conflictsWithBody)
                ? CudaLoopVerdict.LoopCarriedDependency
                : CudaLoopVerdict.PossibleNotProven;

            var writtenList = BuildCallSymbolsAndNames(call, out var symbols, out var names);
            reasons.Add(new CudaLoopDependencyReason(
                CudaLoopReasonKind.UnanalyzedCall,
                contribution,
                symbols,
                names,
                call.SourceLine,
                $"The loop runs in order, because '{call.DisplayName}' (line {call.SourceLine}) is unanalyzed or may write {writtenList}.",
                $"Inline or mark '{call.DisplayName}' pure, or override with CudaLoopOrder if safe."));
        }
    }

    private static bool CallWritesAccessedStorage(
        ImmutableArray<ISymbol> writtenSymbols,
        List<CudaMemoryAccess> accesses)
    {
        foreach (var written in writtenSymbols)
        {
            foreach (ref readonly var access in CollectionsMarshal.AsSpan(accesses))
            {
                if (SymbolEqualityComparer.Default.Equals(access.BaseSymbol, written))
                    return true;
            }
        }
        return false;
    }

    private static string BuildCallSymbolsAndNames(
        CudaCallAccess call,
        out ImmutableArray<ISymbol> symbols,
        out ImmutableArray<string> names)
    {
        var writtenCount = call.WrittenSymbols.Length;
        var symbolBuilder = ImmutableArray.CreateBuilder<ISymbol>(writtenCount + 1);
        symbolBuilder.Add(call.Method);
        var nameBuilder = ImmutableArray.CreateBuilder<string>(writtenCount + 1);
        nameBuilder.Add(call.DisplayName);
        if (writtenCount == 0)
        {
            symbols = symbolBuilder.MoveToImmutable();
            names = nameBuilder.MoveToImmutable();
            return "caller-visible state";
        }
        var quoted = new string[writtenCount];
        var index = 0;
        foreach (var written in call.WrittenSymbols)
        {
            symbolBuilder.Add(written);
            nameBuilder.Add(written.Name);
            quoted[index++] = $"'{written.Name}'";
        }
        symbols = symbolBuilder.MoveToImmutable();
        names = nameBuilder.MoveToImmutable();
        return string.Join(", ", quoted);
    }

    private static bool HasIndirectIndex(ImmutableArray<CudaLoopIndexExpression> indices)
    {
        foreach (var index in indices)
        {
            if (index.Kind == CudaLoopIndexKind.Indirect)
                return true;
        }
        return false;
    }

    private static CudaLoopVerdict ComputeVerdict(ImmutableArray<CudaLoopDependencyReason> reasons)
    {
        var verdict = CudaLoopVerdict.ProvenIndependent;
        foreach (var reason in reasons)
        {
            if (reason.VerdictContribution > verdict)
                verdict = reason.VerdictContribution;
        }

        return verdict;
    }
}
