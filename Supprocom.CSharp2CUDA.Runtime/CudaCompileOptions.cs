using System.Collections.Immutable;

namespace Supprocom.CSharp2CUDA.Runtime;

public sealed class CudaCompileOptions
{
    public CudaMathMode Math { get; init; } = CudaMathMode.ExactMath;
    public string LanguageStandard { get; init; } = "c++17";
    public bool Relocatable { get; init; }
    public bool DeviceDebug { get; init; }
    public ImmutableArray<string> ExtraOptions { get; init; } = [];
}
