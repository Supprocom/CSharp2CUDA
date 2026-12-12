namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>What the CPU produced for every input row of a chunk 2 case.</summary>
internal sealed class ShapeCpuRun
{
    /// <summary>Per row: the return components, then the final contents of each mutable array. Null where the CPU threw.</summary>
    public required ulong[]?[] Outputs { get; init; }

    /// <summary>Per row, per parameter: the bits of the arguments the CPU method was called with, read before the call.</summary>
    public required ulong[][][] Called { get; init; }

    public int ThrewCount { get; init; }

    public string? ThrewType { get; init; }
}
