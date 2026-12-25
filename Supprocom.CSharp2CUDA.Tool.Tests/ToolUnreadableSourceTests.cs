using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class ToolUnreadableSourceTests : IDisposable
{
    // Real files needed: the Tool loads a project through MSBuild; one test-owned directory, deleted in Dispose.
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-source-tests-" + Guid.NewGuid().ToString("N"));

    [Theory]
    [InlineData("missing")]
    [InlineData("denied")]
    [InlineData("missing in a referenced project")]
    public async Task ASourceFileThatCannotBeReadRefusesTheProject(string fault)
    {
        // Windows has no file mode that denies the owner a read.
        if (OperatingSystem.IsWindows() && string.Equals(fault, "denied", StringComparison.Ordinal))
            return;
        var project = Path.Combine(testRoot, "source", "Algorithms.csproj");
        var reference = string.Empty;
        if (string.Equals(fault, "missing in a referenced project", StringComparison.Ordinal))
        {
            await WriteProjectAsync(
                Path.Combine(testRoot, "library", "Library.csproj"),
                "<Compile Include=\"Gone.cs\" />").ConfigureAwait(true);
            reference = "<ProjectReference Include=\"../library/Library.csproj\" />";
        }
        else
        {
            reference = "<Compile Include=\"Gone.cs\" />";
        }
        await WriteProjectAsync(project, reference).ConfigureAwait(true);
        if (!OperatingSystem.IsWindows() && string.Equals(fault, "denied", StringComparison.Ordinal))
        {
            var denied = Path.Combine(testRoot, "source", "Gone.cs");
            await File.WriteAllTextAsync(denied, "public static class Gone { }").ConfigureAwait(true);
            // An SDK project includes the file by itself.
            await WriteProjectAsync(project, string.Empty).ConfigureAwait(true);
            File.SetUnixFileMode(denied, UnixFileMode.None);
        }
        using var output = new StringWriter();
        using var error = new StringWriter();

        var exitCode = await ToolApplication.RunAsync(
            ["check", "--project", project, "--method", "Missing.Method()"],
            output,
            error,
            CancellationToken.None).ConfigureAwait(true);

        Assert.Equal(2, exitCode);
        Assert.Contains("Gone.cs", error.ToString(), StringComparison.Ordinal);
        Assert.DoesNotContain("CS2CUDA105", error.ToString(), StringComparison.Ordinal);
    }

    private static async Task WriteProjectAsync(string path, string items)
    {
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await File.WriteAllTextAsync(
            path,
            $"""
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
              </PropertyGroup>
              <ItemGroup>
                {items}
              </ItemGroup>
            </Project>
            """,
            new UTF8Encoding(false)).ConfigureAwait(true);
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }
}
