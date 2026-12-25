using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

[AttributeUsage(AttributeTargets.Method)]
internal sealed class CudaTheoryAttribute : TheoryAttribute
{
    public CudaTheoryAttribute()
    {
        Skip = "CUDA is never built or run here. This test is skipped until it compares CUDA text.";
    }
}
