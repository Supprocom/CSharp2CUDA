namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>Limits the generated inputs of one integral parameter to an inclusive range (for example, a loop count).</summary>
public sealed record ParityDomain(long Min, long Max);
