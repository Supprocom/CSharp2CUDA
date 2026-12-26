using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckReadsYesAsFalseTest : UncopiedInputTest
{
    [Fact]
    public Task CheckSaysThatAValueThatIsNotABooleanIsReadAsFalse() => CheckReadsAsFalseAsync("yes");
}
