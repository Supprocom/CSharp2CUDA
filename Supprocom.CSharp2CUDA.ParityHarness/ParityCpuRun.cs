namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>What the CPU returned for each input: the result bits, or the exception that stopped the call.</summary>
internal sealed class ParityCpuRun
{
    public required ulong[] Results { get; init; }

    public required bool[] Threw { get; init; }

    public int ThrewCount { get; init; }

    public string? ThrewType { get; init; }

    /// <summary>For each parameter, the bits of the boxed argument the CPU method was called with, per input.</summary>
    public required ulong[][] Called { get; init; }

    /// <summary>The indices of the inputs on which the CPU returned a value.</summary>
    public List<int> SafeIndices()
    {
        var safe = new List<int>(Results.Length);
        for (var index = 0; index < Threw.Length; index++)
        {
            if (!Threw[index])
                safe.Add(index);
        }
        return safe;
    }
}
