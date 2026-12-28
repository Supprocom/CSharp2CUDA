using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class MissingReferencedSourceFileTest : UnreadableSourceTest
{
    [Fact]
    public Task ASourceFileThatCannotBeReadRefusesTheProject() => RefusesAsync("missing in a referenced project");
}
