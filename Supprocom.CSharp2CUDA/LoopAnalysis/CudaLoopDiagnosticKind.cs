namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Diagnostic mapping corresponding to CS2CUDA052, CS2CUDA053, CS2CUDA054, and CS2CUDA062.</summary>
internal enum CudaLoopDiagnosticKind
{
    None = 0,
    Cs2Cuda052PossibleNotProven = 1,
    Cs2Cuda053LoopCarriedDependency = 2,
    Cs2Cuda054OverrideConflict = 3,
    Cs2Cuda062FloatingPointSumOrder = 4,
    DuplicateLoopVariableConflict = 5
}
