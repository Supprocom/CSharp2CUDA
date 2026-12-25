using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldBesideAnUnnamedOwnUnitTest : OwnTranslationUnitTest
{
    [Fact]
    public Task ScaffoldAndRefreshAcceptTheProjectsOwnTranslationUnit() => ScaffoldAndRefreshAsync("[TranspileToCUDA]", "cuda/Algorithms.cu");
}
