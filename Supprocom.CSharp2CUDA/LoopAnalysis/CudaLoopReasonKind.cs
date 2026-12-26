namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopReasonKind
{
    ScalarReadBeforeWrite = 0,
    ScalarLiveOutWrite = 1,
    ParameterOrFieldWrite = 2,
    SharedRandom = 3,
    MutatedLimit = 4,
    InductionVariableMutated = 5,
    NonLocalExit = 6,
    ArrayAliasDifferentIndex = 7,
    SpanMayOverlap = 8,
    IndirectWrite = 9,
    PivotSliceAlias = 10,
    UnanalyzedCall = 11,
    SelfArrayDependence = 12,
    NonCanonicalLoop = 13,
    DuplicateLoopVariable = 14,
    UnresolvedMemoryAccess = 15
}
