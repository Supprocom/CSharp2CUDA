using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldNamesAReferenceItemTest : UncopiedInputTest
{
    [Fact]
    public Task ScaffoldSaysWhichItemsItDoesNotCopy() => ScaffoldNamesAsync("<Reference Include=\"System.Xml\" />", "Reference 'System.Xml' is not in the scaffold");
}
