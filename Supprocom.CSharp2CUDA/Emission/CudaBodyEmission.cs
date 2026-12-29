namespace Supprocom.CSharp2CUDA.Emission;

internal readonly record struct CudaBodyEmission(
    ReadOnlyMemory<char> Source,
    bool UsesArrayViews);
