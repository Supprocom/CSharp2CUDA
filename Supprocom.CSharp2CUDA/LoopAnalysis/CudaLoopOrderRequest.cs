using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Loop order override request keyed by loop syntax node or induction variable name.</summary>
internal sealed record CudaLoopOrderRequest(
    string VariableName,
    CudaLoopOrderKind Order,
    int? SourceLine = null,
    SyntaxNode? LoopSyntax = null);
