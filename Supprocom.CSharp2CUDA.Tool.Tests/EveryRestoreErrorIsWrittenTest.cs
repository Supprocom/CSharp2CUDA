using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class EveryRestoreErrorIsWrittenTest : LostErrorTest
{
    [Fact]
    public async Task EveryRestoreErrorIsWritten()
    {
        var project = CreateProjectWith(
            """
              <ItemGroup>
                <PackageReference Include="Missing.Package.First" Version="1.0.0" />
                <PackageReference Include="Missing.Package.Second" Version="1.0.0" />
              </ItemGroup>
            """,
            "public static class Empty { }");
        var directory = Path.GetDirectoryName(project) ?? TestRoot;
        Directory.CreateDirectory(Path.Combine(directory, "feed"));
        await File.WriteAllTextAsync(
            Path.Combine(directory, "NuGet.config"),
            """
            <configuration>
              <packageSources>
                <clear />
                <add key="empty" value="feed" />
              </packageSources>
            </configuration>
            """,
            new UTF8Encoding(false)).ConfigureAwait(true);

        var result = await CheckAsync(project).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA102", result.Error, StringComparison.Ordinal);
        Assert.Contains("Missing.Package.First", result.Error, StringComparison.Ordinal);
        Assert.Contains("Missing.Package.Second", result.Error, StringComparison.Ordinal);
    }
}
