using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldNamesAFrameworkReferenceItemTest : UncopiedInputTest
{
    [Fact]
    public Task ScaffoldSaysWhichItemsItDoesNotCopy() => ScaffoldNamesAsync("<FrameworkReference Include=\"Microsoft.AspNetCore.App\" />", "FrameworkReference 'Microsoft.AspNetCore.App' is not in the scaffold");
}
