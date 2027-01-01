namespace Supprocom.CSharp2CUDA.Emission;

internal readonly record struct CudaBodyEmission(
    string Source,
    bool UsesArrayViews);
