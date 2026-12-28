namespace Supprocom.CSharp2CUDA;

internal readonly record struct CudaCutileHint(
    int Arch,
    int NumCtaInCga,
    int Occupancy,
    int NumWorkerWarpsPerCta,
    int Latency,
    bool AllowTma,
    bool HasAllowTma);
