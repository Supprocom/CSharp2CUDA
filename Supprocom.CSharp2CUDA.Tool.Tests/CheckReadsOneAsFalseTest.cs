using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckReadsOneAsFalseTest : UncopiedInputTest
{
    [Fact]
    public Task CheckSaysThatAValueThatIsNotABooleanIsReadAsFalse() => CheckReadsAsFalseAsync("1");
}
