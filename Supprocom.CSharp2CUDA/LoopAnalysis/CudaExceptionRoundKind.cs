namespace Supprocom.CSharp2CUDA.LoopAnalysis;

/// <summary>Exception-round classification for a loop body (design section 3).</summary>
internal enum CudaExceptionRoundKind
{
    None = 0,
    LimitComputable = 1,
    OneRoundNonEscapingWrites = 2,
    TwoRoundDataDependent = 3,
    SequentialRequired = 4
}
