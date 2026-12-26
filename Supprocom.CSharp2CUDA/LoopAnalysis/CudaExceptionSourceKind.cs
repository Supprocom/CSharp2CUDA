namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaExceptionSourceKind
{
    BoundsCheck = 0,
    NullCheck = 1,
    DivisionOrRemainder = 2,
    CheckedArithmetic = 3,
    ExplicitThrow = 4,
    ConditionalBoundsCheck = 5,
    IndirectBoundsCheck = 6,
    UnanalyzedCall = 7,
    TryCatchInsideLoop = 8
}
