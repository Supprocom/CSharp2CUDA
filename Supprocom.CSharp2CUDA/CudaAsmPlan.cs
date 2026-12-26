using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA;

internal sealed record CudaAsmPlan(
    string Template,
    bool Volatile,
    ImmutableArray<string> Clobbers,
    ImmutableArray<CudaAsmOperandPlan> Operands);
