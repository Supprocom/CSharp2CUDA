namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Three-way independence verdict for a loop as written.</summary>
internal enum CudaLoopVerdict
{
    ProvenIndependent = 0,
    PossibleNotProven = 1,
    LoopCarriedDependency = 2
}
