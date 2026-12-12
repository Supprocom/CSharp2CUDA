namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>What a chunk 2 parameter is: a primitive (or enum), an array, or a struct of primitive fields.</summary>
public enum ShapeKind
{
    Scalar,
    Array,
    Struct,
}
