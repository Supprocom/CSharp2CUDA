using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopInfo(
    int SourceLine,
    CudaLoopInductionInfo Induction,
    bool HasBreak,
    bool HasContinue,
    bool HasReturn,
    bool HasGoto,
    bool HasGotoOutOfLoop,
    bool HasThrow,
    CudaLoopVerdict Verdict,
    CudaLoopOrderKind AppliedOrder,
    CudaLoopExecutionMode ExecutionMode,
    CudaLoopDiagnosticKind DiagnosticKind,
    string? DiagnosticMessage,
    bool HasDuplicateVariableName,
    bool HasDuplicateVariableNameConflict,
    bool AllowsFreeOrderFloatingPointSum,
    CudaExceptionRoundKind ExceptionRound,
    ImmutableArray<CudaExceptionSource> ExceptionSources,
    ImmutableArray<CudaLoopDependencyReason> Reasons,
    ImmutableArray<CudaKnownPatternMatch> KnownPatterns,
    ImmutableArray<CudaLoopRewriteMatch> Rewrites,
    CudaLoopNestingInfo Nesting,
    ImmutableArray<CudaLoopInfo> ChildLoops);
