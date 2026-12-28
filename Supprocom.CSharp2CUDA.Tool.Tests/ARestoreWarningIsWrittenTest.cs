using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ARestoreWarningIsWrittenTest : LostErrorTest
{
    [Fact]
    public async Task ARestoreWarningIsWritten()
    {
        var project = CreateProjectWith(
            """
              <Target Name="WarnOnRestore" BeforeTargets="Restore">
                <Warning Code="TEST001" Text="restore says this" />
              </Target>
            """,
            "public static class Empty { }");

        var result = await CheckAsync(project).ConfigureAwait(true);

        Assert.Contains("restore says this", result.Error, StringComparison.Ordinal);
    }
}
