using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class MissingSourceFileTest : UnreadableSourceTest
{
    [Fact]
    public Task ASourceFileThatCannotBeReadRefusesTheProject() => RefusesAsync("missing");
}
