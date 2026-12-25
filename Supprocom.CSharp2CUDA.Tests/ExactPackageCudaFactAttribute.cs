using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

#pragma warning disable CA1515 // External test discovery and the C# portability corpus require public types.
public sealed class ExactPackageCudaFactAttribute : FactAttribute
{
#pragma warning restore CA1515
    public ExactPackageCudaFactAttribute()
    {
        Skip = "CUDA is never built or run here. This test is skipped until it compares CUDA text.";
    }
}
