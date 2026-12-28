using System.Collections.Immutable;
using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal static class CudaLoopNestingAnalyzer
{
    public static CudaLoopInfo FinalizeTree(
        CudaLoopInfo loop,
        ILoopOperation loopOp,
        CudaLoopBodySummary summary,
        int depth,
        string? parentVariableName,
        bool isInsideParallelOuterLoop,
        IReadOnlyDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var runsParallel = loop.ExecutionMode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;
        var nextInsideParallel = isInsideParallelOuterLoop || runsParallel;

        var finalizedChildren = ImmutableArray.CreateBuilder<CudaLoopInfo>(loop.ChildLoops.Length);
        for (var i = 0; i < loop.ChildLoops.Length; i++)
        {
            var childInfo = loop.ChildLoops[i];
            var childOp = i < summary.DirectChildLoops.Count ? summary.DirectChildLoops[i] : null;
            var childSummary = childOp is not null && summariesByOp.TryGetValue(childOp, out var found)
                ? found
                : new CudaLoopBodySummary();
            finalizedChildren.Add(FinalizeTree(
                childInfo,
                childOp ?? loopOp,
                childSummary,
                depth + 1,
                loop.Induction.VariableName,
                nextInsideParallel,
                summariesByOp));
        }

        var children = finalizedChildren.ToImmutable();
        var reevaluated = ReevaluateForOuterParallelism(loop, isInsideParallelOuterLoop);
        var collapsibleChain = ComputeCollapsibleChain(reevaluated, loopOp, summary, children);
        var requiresWait = !runsParallel && HasParallelDescendant(children);
        var interchangeHint = ComputeInterchangeHint(reevaluated, loopOp, summary, children, summariesByOp);

        return reevaluated with
        {
            ChildLoops = children,
            Nesting = new CudaLoopNestingInfo(
                depth,
                parentVariableName,
                collapsibleChain,
                requiresWait,
                isInsideParallelOuterLoop,
                interchangeHint)
        };
    }

    private static CudaLoopInfo ReevaluateForOuterParallelism(CudaLoopInfo loop, bool isInsideParallelOuterLoop)
    {
        if (!isInsideParallelOuterLoop)
            return loop;

        var updatedPatterns = CudaLoopPatternAnalyzer.UpdateCs2Cuda062Flag(loop.KnownPatterns, shouldEmit062: false);
        var depResult = CudaLoopDependenceAnalyzer.EvaluateOverride(
            loop.Induction,
            loop.Reasons,
            loop.Verdict,
            updatedPatterns,
            loop.AppliedOrder,
            loop.HasDuplicateVariableNameConflict,
            isInsideParallelOuterLoop: true);

        return loop with
        {
            KnownPatterns = updatedPatterns,
            ExecutionMode = depResult.ExecutionMode,
            DiagnosticKind = depResult.DiagnosticKind,
            DiagnosticMessage = depResult.DiagnosticMessage,
            AllowsFreeOrderFloatingPointSum = depResult.AllowsFreeOrderFloatingPointSum
        };
    }

    private static ImmutableArray<string> ComputeCollapsibleChain(
        CudaLoopInfo loop,
        ILoopOperation loopOp,
        CudaLoopBodySummary summary,
        ImmutableArray<CudaLoopInfo> children)
    {
        var runsParallel = loop.ExecutionMode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;
        if (!runsParallel || loop.Induction.VariableName is null)
            return [];

        var chain = ImmutableArray.CreateBuilder<string>();
        chain.Add(loop.Induction.VariableName);

        if (children.Length == 1 && IsPerfectlyNested(loopOp))
        {
            var child = children[0];
            var childParallel = child.ExecutionMode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;
            var childBoundsIndependent = child.Induction.IsCanonical &&
                !BoundsReferenceVariable(child.Induction, loop.Induction.VariableSymbol);
            if (childParallel && childBoundsIndependent && child.Nesting.CollapsibleChain.Length > 0)
            {
                chain.AddRange(child.Nesting.CollapsibleChain);
            }
            else if (childParallel && childBoundsIndependent && child.Induction.VariableName is not null)
            {
                chain.Add(child.Induction.VariableName);
            }
        }

        return chain.ToImmutable();
    }

    private static bool HasParallelDescendant(ImmutableArray<CudaLoopInfo> children)
    {
        foreach (var child in children)
        {
            if (child.ExecutionMode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed)
                return true;
            if (HasParallelDescendant(child.ChildLoops))
                return true;
        }

        return false;
    }

    private static CudaLoopInterchangeHint? ComputeInterchangeHint(
        CudaLoopInfo outer,
        ILoopOperation outerOp,
        CudaLoopBodySummary outerSummary,
        ImmutableArray<CudaLoopInfo> children,
        IReadOnlyDictionary<ILoopOperation, CudaLoopBodySummary> summariesByOp)
    {
        var outerSequential = outer.ExecutionMode is CudaLoopExecutionMode.SequentialQuiet or CudaLoopExecutionMode.SequentialWithFinding;
        if (!outerSequential || children.Length != 1 || !IsPerfectlyNested(outerOp))
            return null;

        var inner = children[0];
        var innerParallel = inner.ExecutionMode is CudaLoopExecutionMode.Parallel or CudaLoopExecutionMode.ParallelAssumed;
        if (!innerParallel || !outer.Induction.IsCanonical || !inner.Induction.IsCanonical)
            return null;

        if (BoundsReferenceVariable(inner.Induction, outer.Induction.VariableSymbol))
            return null;

        if (outerSummary.DirectChildLoops.Count != 1 ||
            !summariesByOp.TryGetValue(outerSummary.DirectChildLoops[0], out var innerSummary))
        {
            return null;
        }

        if (!IsSafeToInterchange(inner, innerSummary))
            return null;

        return new CudaLoopInterchangeHint(
            CanInterchangeWithChild: true,
            InterchangeReducesWaits: true,
            SuggestedOuterVariable: inner.Induction.VariableName,
            SuggestedInnerVariable: outer.Induction.VariableName,
            Reason: $"Swapping outer '{outer.Induction.VariableName}' and inner '{inner.Induction.VariableName}' removes cooperative waits between outer steps.");
    }

    private static bool IsSafeToInterchange(CudaLoopInfo inner, CudaLoopBodySummary innerSummary)
    {
        if (inner.Induction.VariableSymbol is null || inner.ExceptionRound != CudaExceptionRoundKind.None)
            return false;

        if (innerSummary.HasBreak || innerSummary.HasReturn || innerSummary.HasGotoOutOfLoop ||
            innerSummary.HasThrow || innerSummary.HasTryCatchInsideLoop || innerSummary.HasUnresolvedMemoryWrite ||
            innerSummary.RandomAccesses.Count > 0 || innerSummary.ListMutatedTargets.Count > 0)
        {
            return false;
        }

        if (innerSummary.Scalars.Values.Any(static s => s.HasWrite) ||
            innerSummary.Calls.Any(static c => !c.IsAnalyzedPure))
        {
            return false;
        }

        var writes = innerSummary.MemoryAccesses.Where(static a => a.IsWrite).ToList();
        if (writes.Count == 0)
            return false;

        foreach (ref var write in CollectionsMarshal.AsSpan(writes))
        {
            if (write.Indices.Any(static i => i.Kind is CudaLoopIndexKind.Indirect or CudaLoopIndexKind.Unknown))
                return false;

            foreach (ref var read in CollectionsMarshal.AsSpan(innerSummary.MemoryAccesses))
            {
                if (!SymbolEqualityComparer.Default.Equals(write.BaseSymbol, read.BaseSymbol))
                    continue;
                if (!CudaLoopIndexAnalysis.AreProvablyIdentical(write.Indices, read.Indices))
                    return false;
            }
        }

        return true;
    }

    private static bool IsPerfectlyNested(ILoopOperation outerOp)
    {
        if (outerOp.Body is ILoopOperation)
            return true;
        if (outerOp.Body is not IBlockOperation { Operations: { Length: > 0 } ops })
            return false;
        if (ops[^1] is not ILoopOperation)
            return false;
        var lastIndex = ops.Length - 1;
        var index = 0;
        foreach (var op in ops)
        {
            if (index++ < lastIndex && !IsCudaLoopDirectiveOperation(op))
                return false;
        }

        return true;
    }

    private static bool IsCudaLoopDirectiveOperation(IOperation operation) =>
        operation is IExpressionStatementOperation { Operation: IInvocationOperation { TargetMethod: { } method } } &&
        string.Equals(method.ContainingType?.Name, "Cuda", StringComparison.Ordinal) &&
        method.ContainingType?.ContainingNamespace is
        {
            Name: "CSharp2CUDA",
            ContainingNamespace: { Name: "Supprocom", ContainingNamespace.IsGlobalNamespace: true }
        } &&
        method.Name is "AnyOrder" or "Unroll";

    private static bool BoundsReferenceVariable(CudaLoopInductionInfo inner, ISymbol? outerVar)
    {
        if (outerVar is null)
            return false;
        if (ReferencesVariable(inner.StartOperation, outerVar) || ReferencesVariable(inner.BoundOperation, outerVar))
            return true;
        return SymbolEqualityComparer.Default.Equals(inner.BoundSymbol, outerVar);
    }

    private static bool ReferencesVariable(IOperation? root, ISymbol target)
    {
        if (root is null)
            return false;

        foreach (var node in root.DescendantsAndSelf())
        {
            if (node is ILocalReferenceOperation local && SymbolEqualityComparer.Default.Equals(local.Local, target))
                return true;
            if (node is IParameterReferenceOperation param && SymbolEqualityComparer.Default.Equals(param.Parameter, target))
                return true;
        }

        return false;
    }
}
