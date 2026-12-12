using System.Collections.Immutable;
using Supprocom.CSharp2CUDA.Runtime;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>How a run generates inputs and builds the device module. This type is serialized to the child process.</summary>
public sealed class ParityOptions
{
    /// <summary>The number of seeded random inputs per case. The edge cross product is capped at the same number.</summary>
    public int Count { get; init; } = 4096;

    public ulong Seed { get; init; } = 0x5EED_C2C0_0001UL;

    /// <summary>ExactMath is the product's supported configuration; None is for proving the harness catches a wrong build.</summary>
    public CudaMathMode MathMode { get; init; } = CudaMathMode.ExactMath;

    /// <summary>Extra NVRTC options (for example <c>--fmad=true</c>).</summary>
    public ImmutableArray<string> ExtraCompilerOptions { get; init; } = [];

    /// <summary>Whether the emitted module keeps its exact-math guard. Turn it off only to inject a known difference.</summary>
    public bool RequireExactMathOptions { get; init; } = true;

    /// <summary>
    /// When true and the CPU throws on some inputs, a second launch runs every input, to see whether the device traps.
    /// A trap poisons the CUDA context, so only the child process sets this.
    /// </summary>
    public bool ProbeTraps { get; init; }

    /// <summary>
    /// A rewrite of the emitted CUDA text before NVRTC, used only by tests to build a deliberately wrong device function.
    /// It is not sent to the child process.
    /// </summary>
    [System.Text.Json.Serialization.JsonIgnore]
    internal Func<string, string>? CudaSourceTransform { get; init; }
}
