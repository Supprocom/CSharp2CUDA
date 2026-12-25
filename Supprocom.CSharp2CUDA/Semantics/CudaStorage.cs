namespace Supprocom.CSharp2CUDA.Semantics;

// What C# makes of an expression: a value, or a variable that keeps its place in memory.
internal enum CudaStorage
{
    // A copy. A write through it reaches nothing else.
    Value,

    // The original, which every member and reference works on.
    Variable,

    // The original, which a member that may write works on through a copy.
    ReadOnlyVariable
}
