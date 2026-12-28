using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldNamesAUsingItemTest : UncopiedInputTest
{
    [Fact]
    public Task ScaffoldSaysWhichItemsItDoesNotCopy() => ScaffoldNamesAsync("<Using Include=\"System.Globalization\" />", "Using 'System.Globalization' is not in the scaffold");
}
