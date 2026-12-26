namespace Supprocom.CSharp2CUDA.LoopAnalysis;

internal enum CudaLoopExecutionMode
{
    Parallel = 0,
    ParallelAssumed = 1,
    SequentialQuiet = 2,
    SequentialWithFinding = 3
}
