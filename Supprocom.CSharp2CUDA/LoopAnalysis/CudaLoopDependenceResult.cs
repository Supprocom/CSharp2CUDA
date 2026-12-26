using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopDependenceResult(
    CudaLoopVerdict Verdict,
    CudaLoopOrderKind AppliedOrder,
    CudaLoopExecutionMode ExecutionMode,
    CudaLoopDiagnosticKind DiagnosticKind,
    string? DiagnosticMessage,
    bool AllowsFreeOrderFloatingPointSum,
    ImmutableArray<CudaLoopDependencyReason> Reasons);
