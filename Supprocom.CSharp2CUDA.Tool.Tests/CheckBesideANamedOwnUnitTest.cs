using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class CheckBesideANamedOwnUnitTest : OwnTranslationUnitTest
{
    [Fact]
    public Task CheckTakesTheAdapterEntryPointBesideTheProjectsOwn() => CheckTakesAsync("[TranspileToCUDA(\"cuda/own.cu\")]");
}
