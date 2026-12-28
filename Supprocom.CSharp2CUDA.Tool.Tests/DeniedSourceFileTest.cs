using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class DeniedSourceFileTest : UnreadableSourceTest
{
    [Fact]
    public Task ASourceFileThatCannotBeReadRefusesTheProject() => RefusesAsync("denied");
}
