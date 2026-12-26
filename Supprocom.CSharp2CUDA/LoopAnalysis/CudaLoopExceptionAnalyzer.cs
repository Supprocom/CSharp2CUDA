using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>
/// Classifies a loop's exception handling round requirement according to design section 3:
/// None, LimitComputable, OneRoundNonEscapingWrites, TwoRoundDataDependent, or SequentialRequired.
/// </summary>
internal static class CudaLoopExceptionAnalyzer
{
    public static CudaExceptionRoundKind Classify(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopBodySummary summary,
        CudaLoopVerdict verdict,
        CudaOriginTracker originTracker,
        ImmutableArray<CudaLoopDependencyReason> reasons)
    {
        var sources = summary.ExceptionSources;
        if (sources.Count == 0)
            return CudaExceptionRoundKind.None;

        var hasDataDependentFault = sources.Any(static s => !s.IsLimitComputable);
        var hasUnanalyzedEffectfulCall = summary.Calls.Any(static c => !c.IsAnalyzedPure && c.MayWriteCallerVisibleState);
        var hasCarriedNonFpDependency = HasCarriedStateOrExit(verdict, summary, reasons);

        if (hasUnanalyzedEffectfulCall || summary.HasTryCatchInsideLoop)
            return CudaExceptionRoundKind.SequentialRequired;

        if (hasCarriedNonFpDependency && HasAnyWrites(summary))
            return CudaExceptionRoundKind.SequentialRequired;

        if (!hasDataDependentFault)
            return CudaExceptionRoundKind.LimitComputable;

        if (WritesOnlyNonEscapingLocalArrays(loop, methodBody, summary, originTracker))
            return CudaExceptionRoundKind.OneRoundNonEscapingWrites;

        if (verdict == CudaLoopVerdict.LoopCarriedDependency)
            return CudaExceptionRoundKind.SequentialRequired;

        return CudaExceptionRoundKind.TwoRoundDataDependent;
    }

    private static bool HasCarriedStateOrExit(
        CudaLoopVerdict verdict,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopDependencyReason> reasons)
    {
        if (verdict != CudaLoopVerdict.LoopCarriedDependency)
            return false;

        if (summary.HasBreak || summary.HasReturn || summary.HasGotoOutOfLoop)
            return true;

        return reasons.Any(static r => r.VerdictContribution == CudaLoopVerdict.LoopCarriedDependency);
    }

    private static bool HasAnyWrites(CudaLoopBodySummary summary) =>
        summary.MemoryAccesses.Any(static a => a.IsWrite) ||
        summary.Scalars.Values.Any(static s => s.HasWrite) ||
        summary.ListMutatedTargets.Count > 0;

    private static bool WritesOnlyNonEscapingLocalArrays(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker)
    {
        if (summary.Scalars.Values.Any(static s => s.HasWrite && (s.IsRefOrOutParameter || s.IsFieldOrStatic || s.IsLiveOutAfterLoop)))
            return false;

        if (summary.ListMutatedTargets.Count > 0)
            return false;

        var escapedInSet = new HashSet<ISymbol>(summary.EscapedLocalArrays, SymbolEqualityComparer.Default);
        var enclosingHandlerReads = CollectEnclosingCatchFinallyReads(loop, methodBody);
        var wroteAtLeastOneLocal = false;

        foreach (ref var write in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            if (!write.IsWrite)
                continue;

            var origin = originTracker.Resolve(write.BaseSymbol, summary.DeclaredInsideLoop.Contains(write.BaseSymbol));
            if (origin.Kind is not CudaStorageOriginKind.LocalAllocationOutsideLoop and not CudaStorageOriginKind.LocalAllocationInsideLoop)
                return false;

            if (escapedInSet.Contains(write.BaseSymbol) || enclosingHandlerReads.Contains(write.BaseSymbol))
                return false;

            wroteAtLeastOneLocal = true;
        }

        return wroteAtLeastOneLocal || !HasAnyWrites(summary);
    }

    private static HashSet<ISymbol> CollectEnclosingCatchFinallyReads(ILoopOperation loop, IOperation methodBody)
    {
        var result = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        for (var current = loop.Parent; current is not null && !ReferenceEquals(current, methodBody.Parent); current = current.Parent)
        {
            if (current is not ITryOperation tryOp)
                continue;

            foreach (var clause in tryOp.Catches)
            {
                CollectReadSymbols(clause.Filter, result);
                CollectReadSymbols(clause.Handler, result);
            }

            CollectReadSymbols(tryOp.Finally, result);
        }

        return result;
    }

    private static void CollectReadSymbols(IOperation? root, HashSet<ISymbol> target)
    {
        if (root is null)
            return;

        foreach (var node in root.DescendantsAndSelf())
        {
            if (CudaLoopIndexAnalysis.TryGetRootSymbol(node) is { } symbol)
                target.Add(symbol);
        }
    }
}
