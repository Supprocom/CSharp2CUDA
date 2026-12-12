namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>What the parent sends the child on standard input.</summary>
public sealed record ParityChildRequest(ParityCase Case, ParityOptions Options);
