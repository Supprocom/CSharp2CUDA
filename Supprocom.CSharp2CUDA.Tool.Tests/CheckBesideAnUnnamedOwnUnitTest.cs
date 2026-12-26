using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckBesideAnUnnamedOwnUnitTest : OwnTranslationUnitTest
{
    [Fact]
    public Task CheckTakesTheAdapterEntryPointBesideTheProjectsOwn() => CheckTakesAsync("[TranspileToCUDA]");
}
