using System.Collections.Immutable;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal sealed record CudaLoopAnalysisResult(
    IMethodSymbol Method,
    ImmutableArray<CudaLoopInfo> TopLevelLoops,
    ImmutableArray<CudaLoopInfo> AllLoops,
    ImmutableArray<CudaLoopOrderRequest> DuplicateVariableNameConflicts,
    ImmutableArray<CudaLoopRewriteMatch> CrossLoopRewrites,
    ImmutableArray<CudaParallelIntent> ParallelIntents,
    bool NeedsCooperativeKernel);
