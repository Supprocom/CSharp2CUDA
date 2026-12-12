using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

[AttributeUsage(AttributeTargets.Method)]
internal sealed class HostCompilerTheoryAttribute : TheoryAttribute
{
    public HostCompilerTheoryAttribute()
    {
        if (!HostCompilerFactAttribute.HostCompilerAvailable())
            Skip = "g++ is not available";
    }
}
