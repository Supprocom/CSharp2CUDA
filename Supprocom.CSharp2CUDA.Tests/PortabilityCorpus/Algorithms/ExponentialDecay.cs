using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

namespace Supprocom.CSharp2CUDA.Tests.PortabilityCorpus;

#pragma warning disable CA1515 // External test discovery and the C# portability corpus require public types.
public static class ExponentialDecay
{
#pragma warning restore CA1515
    public static double Calculate(double initial, double rate, double time) =>
        initial * exp(-rate * time);
}
