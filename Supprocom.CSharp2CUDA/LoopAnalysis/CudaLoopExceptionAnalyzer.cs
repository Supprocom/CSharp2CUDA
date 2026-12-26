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

        if (hasUnanalyzedEffectfulCall || summary.HasTryCatchInsideLoop || summary.HasUnresolvedMemoryWrite)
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
        ImmutableArray<CudaLoopDependencyReason> reasons) =>
        verdict == CudaLoopVerdict.LoopCarriedDependency &&
        (summary.HasBreak || summary.HasReturn || summary.HasGotoOutOfLoop ||
         reasons.Any(static r => r.VerdictContribution == CudaLoopVerdict.LoopCarriedDependency));

    private static bool HasAnyWrites(CudaLoopBodySummary summary) =>
        summary.MemoryAccesses.Any(static a => a.IsWrite) ||
        summary.Scalars.Values.Any(static s => s.HasWrite) ||
        summary.ListMutatedTargets.Count > 0 ||
        summary.HasUnresolvedMemoryWrite;

    private static bool WritesOnlyNonEscapingLocalArrays(
        ILoopOperation loop,
        IOperation methodBody,
        CudaLoopBodySummary summary,
        CudaOriginTracker originTracker)
    {
        if (summary.Scalars.Values.Any(static s => s.HasWrite && (s.IsRefOrOutParameter || s.IsFieldOrStatic || s.IsLiveOutAfterLoop)))
            return false;

        if (summary.ListMutatedTargets.Count > 0 || summary.HasUnresolvedMemoryWrite)
            return false;

        var escapedInSet = new HashSet<ISymbol>(summary.EscapedLocalArrays, SymbolEqualityComparer.Default);
        CollectEnclosingHandlerTargets(loop, methodBody, originTracker, out var handlerSymbols, out var handlerAllocIds, out var handlerHasImpureCall);
        if (handlerHasImpureCall)
            return false;

        var wroteAtLeastOneLocal = false;
        foreach (ref var write in CollectionsMarshal.AsSpan(summary.MemoryAccesses))
        {
            if (!write.IsWrite)
                continue;

            var origin = originTracker.Resolve(write.BaseSymbol, summary.DeclaredInsideLoop.Contains(write.BaseSymbol));
            if (origin.Kind is not CudaStorageOriginKind.LocalAllocationOutsideLoop and not CudaStorageOriginKind.LocalAllocationInsideLoop)
                return false;

            if (origin.IsEscaped || escapedInSet.Contains(write.BaseSymbol) || handlerSymbols.Contains(write.BaseSymbol))
                return false;

            if (origin.AllocationId != 0 && handlerAllocIds.Contains(origin.AllocationId))
                return false;

            wroteAtLeastOneLocal = true;
        }

        return wroteAtLeastOneLocal || !HasAnyWrites(summary);
    }

    private static void CollectEnclosingHandlerTargets(
        ILoopOperation loop,
        IOperation methodBody,
        CudaOriginTracker originTracker,
        out HashSet<ISymbol> handlerSymbols,
        out HashSet<int> handlerAllocIds,
        out bool handlerHasImpureCall)
    {
        handlerSymbols = new HashSet<ISymbol>(SymbolEqualityComparer.Default);
        handlerAllocIds = [];
        handlerHasImpureCall = false;

        for (var current = loop.Parent; current is not null && !ReferenceEquals(current, methodBody.Parent); current = current.Parent)
        {
            if (current is not ITryOperation tryOp)
                continue;

            foreach (var clause in tryOp.Catches)
            {
                CollectHandlerOps(clause.Filter, originTracker, handlerSymbols, handlerAllocIds, ref handlerHasImpureCall);
                CollectHandlerOps(clause.Handler, originTracker, handlerSymbols, handlerAllocIds, ref handlerHasImpureCall);
            }

            CollectHandlerOps(tryOp.Finally, originTracker, handlerSymbols, handlerAllocIds, ref handlerHasImpureCall);
        }
    }

    private static void CollectHandlerOps(
        IOperation? root,
        CudaOriginTracker originTracker,
        HashSet<ISymbol> symbols,
        HashSet<int> allocIds,
        ref bool hasImpureCall)
    {
        if (root is null)
            return;

        foreach (var node in root.DescendantsAndSelf())
        {
            if (node is IInvocationOperation inv && !CudaLoopBodyCollector.IsKnownPureMethod(inv.TargetMethod))
                hasImpureCall = true;

            if (CudaLoopIndexAnalysis.TryGetRootSymbol(node) is not { } symbol)
                continue;

            symbols.Add(symbol);
            var origin = originTracker.Resolve(symbol, allocatedInsideCurrentLoop: false);
            if (origin.AllocationId != 0)
                allocIds.Add(origin.AllocationId);
        }
    }
}
