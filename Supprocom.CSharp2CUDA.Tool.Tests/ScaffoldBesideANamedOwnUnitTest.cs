using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldBesideANamedOwnUnitTest : OwnTranslationUnitTest
{
    [Fact]
    public Task ScaffoldAndRefreshAcceptTheProjectsOwnTranslationUnit() => ScaffoldAndRefreshAsync("[TranspileToCUDA(\"cuda/own.cu\")]", "cuda/own.cu");
}
