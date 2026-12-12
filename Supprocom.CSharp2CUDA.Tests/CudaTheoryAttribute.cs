using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

[AttributeUsage(AttributeTargets.Method)]
internal sealed class CudaTheoryAttribute : TheoryAttribute
{
    public CudaTheoryAttribute()
    {
        if (!CudaTestRuntime.IsAvailable(out var reason))
            Skip = reason;
    }
}
