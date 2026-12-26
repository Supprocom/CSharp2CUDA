namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaKnownPatternKind
{
    None = 0,
    CountOrUncheckedIntegerSum = 1,
    CheckedIntegerSum = 2,
    MinMaxReduction = 3,
    FloatingPointSum = 4,
    FloatingPointDotProduct = 5,
    FloatingPointRunningTotal = 6,
    FloatingPointProduct = 7,
    IntegerPrefixSum = 8,
    Histogram = 9,
    FilterToList = 10,
    FirstMatchSearch = 11,
    EarlyExitBreakWithWrites = 12,
    ParallelForIntent = 13,
    PlinqIntent = 14
}
