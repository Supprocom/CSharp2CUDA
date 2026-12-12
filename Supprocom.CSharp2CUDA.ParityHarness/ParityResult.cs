using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>The outcome of one case. One JSON line per case is written from this.</summary>
public sealed record ParityResult
{
    public required string CaseId { get; init; }

    public required string Category { get; init; }

    public required string Signature { get; init; }

    /// <summary>The inputs generated for the case.</summary>
    public required int Inputs { get; init; }

    /// <summary>The inputs both sides ran: the generated inputs minus those on which the CPU threw.</summary>
    public required int Compared { get; init; }

    /// <summary>Compared inputs whose results differ in their bits, not counting results that are NaN on both sides.</summary>
    public required int Mismatches { get; init; }

    /// <summary>Compared inputs where both sides returned NaN but with different bits.</summary>
    public required int BothNaNPayloadDiffers { get; init; }

    /// <summary>The largest ulp distance among float and double mismatches, or null.</summary>
    public ulong? MaxUlp { get; init; }

    public ImmutableArray<ParityMismatch> FirstMismatches { get; init; } = [];

    public ImmutableArray<ParityMismatch> FirstNaNPayloadDifferences { get; init; } = [];

    /// <summary>Inputs on which the CPU threw (divide by zero, overflow, a bad argument).</summary>
    public int CpuThrew { get; init; }

    public string? CpuThrewType { get; init; }

    /// <summary>True when the device trapped on the full input list (only probed in the child process).</summary>
    public bool Trapped { get; init; }

    public string? TrapDetail { get; init; }

    /// <summary>The SHA-256 of the generated input list.</summary>
    public required string InputSha256 { get; init; }

    /// <summary>The SHA-256 of the inputs the CPU side actually ran on, packed as the device receives them.</summary>
    public string? CpuInputSha256 { get; init; }

    /// <summary>The SHA-256 of the bytes uploaded to the device.</summary>
    public string? GpuInputSha256 { get; init; }

    public bool InputShaAgrees => CpuInputSha256 is null || GpuInputSha256 is null || string.Equals(CpuInputSha256, GpuInputSha256, StringComparison.Ordinal);

    public bool InChild { get; init; }

    public string? Device { get; init; }

    public string? MathMode { get; init; }

    /// <summary>Set when the case could not run (translation, compilation or launch failed).</summary>
    public string? Error { get; init; }

    public bool Ran => Error is null;
}
