using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>One input on which the two sides disagree.</summary>
/// <param name="InputBits">The raw bits of each parameter.</param>
/// <param name="InputText">Each parameter as text (value and hex bits).</param>
/// <param name="CpuBits">The raw bits the CPU returned.</param>
/// <param name="GpuBits">The raw bits the GPU returned.</param>
/// <param name="CpuText">The CPU result as text.</param>
/// <param name="GpuText">The GPU result as text.</param>
/// <param name="UlpDistance">The distance in representable values, for float and double results that are not NaN.</param>
public sealed record ParityMismatch(
    ImmutableArray<ulong> InputBits,
    ImmutableArray<string> InputText,
    ulong CpuBits,
    ulong GpuBits,
    string CpuText,
    string GpuText,
    ulong? UlpDistance);
