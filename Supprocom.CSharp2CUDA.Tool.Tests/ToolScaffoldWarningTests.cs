using System.IO.Compression;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class ToolScaffoldWarningTests : IDisposable
{
    // Real files needed: the Tool loads a project through MSBuild and scaffold writes project files; one test-owned directory, deleted in Dispose.
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-warning-tests-" + Guid.NewGuid().ToString("N"));

    [Fact]
    public async Task ScaffoldSaysWhatItLeavesOut()
    {
        var directory = Path.Combine(testRoot, "source");
        Directory.CreateDirectory(directory);
        var project = Path.Combine(directory, "Algorithms.csproj");
        await WriteAsync(
            project,
            """
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
              </PropertyGroup>
              <ItemGroup>
                <Compile Update="Marked.cs" Generated="true" />
                <AdditionalFiles Include="extra.txt" Kind="table" />
              </ItemGroup>
              <Import Project="extra.props" />
            </Project>
            """).ConfigureAwait(true);
        // An assembly without analyzers, so that the compiler accepts the imported item.
        await WriteAsync(
            Path.Combine(directory, "extra.props"),
            $"""
            <Project>
              <ItemGroup>
                <Analyzer Include="{typeof(ToolScaffoldWarningTests).Assembly.Location}" />
              </ItemGroup>
            </Project>
            """).ConfigureAwait(true);
        await WriteAsync(
            Path.Combine(directory, "Algorithm.cs"),
            "namespace Algorithms; public static class Arithmetic { public static int Twice(int value) => value * 2; }").ConfigureAwait(true);
        await WriteAsync(Path.Combine(directory, "Marked.cs"), "public static class Marked { }").ConfigureAwait(true);
        await WriteAsync(Path.Combine(directory, "extra.txt"), "extra").ConfigureAwait(true);
        var run = await ScaffoldAsync(project).ConfigureAwait(true);

        Assert.Equal(0, run.ExitCode);
        Assert.Contains("Marked.cs' is not in the scaffold", run.Error, StringComparison.Ordinal);
        Assert.Contains("AdditionalFiles 'extra.txt': the metadata Kind is not copied", run.Error, StringComparison.Ordinal);
        Assert.Contains(".dll' is not in the scaffold", run.Error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task ScaffoldOfAnOrdinaryProjectWritesNoWarning()
    {
        var directory = Path.Combine(testRoot, "source");
        var library = Path.Combine(testRoot, "library");
        var feed = Path.Combine(testRoot, "feed");
        Directory.CreateDirectory(directory);
        await WriteOfflineFeedAsync(feed, library).ConfigureAwait(true);
        var project = Path.Combine(directory, "Algorithms.csproj");
        await WriteAsync(
            project,
            """
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
              </PropertyGroup>
              <ItemGroup>
                <ProjectReference Include="../library/Library.csproj" />
                <PackageReference Include="Offline.Package" Version="1.0.0" />
              </ItemGroup>
            </Project>
            """).ConfigureAwait(true);
        await WriteAsync(
            Path.Combine(directory, "Algorithm.cs"),
            "namespace Algorithms; public static class Arithmetic { public static int Twice(int value) => value * 2; }").ConfigureAwait(true);

        var run = await ScaffoldAsync(project).ConfigureAwait(true);

        Assert.Equal(string.Empty, run.Error);
        Assert.Equal(0, run.ExitCode);
    }

    private async Task WriteOfflineFeedAsync(string feed, string library)
    {
        Directory.CreateDirectory(library);
        Directory.CreateDirectory(feed);
        // A package of this test's own, so that restore needs no network.
        var path = Path.Combine(feed, "offline.package.1.0.0.nupkg");
        var package = await ZipFile.OpenAsync(path, ZipArchiveMode.Create, CancellationToken.None).ConfigureAwait(true);
        await using (package.ConfigureAwait(true))
        {
            var entry = await package.CreateEntry("Offline.Package.nuspec").OpenAsync(CancellationToken.None).ConfigureAwait(true);
            var nuspec = new StreamWriter(entry);
            await using var closeNuspec = nuspec.ConfigureAwait(true);
            await nuspec.WriteAsync(
                """
                <package>
                  <metadata>
                    <id>Offline.Package</id>
                    <version>1.0.0</version>
                    <authors>test</authors>
                    <description>test</description>
                  </metadata>
                </package>
                """).ConfigureAwait(true);
        }
        await WriteAsync(
            Path.Combine(testRoot, "NuGet.config"),
            """
            <configuration>
              <config>
                <add key="globalPackagesFolder" value="packages" />
              </config>
              <packageSources>
                <clear />
                <add key="local" value="feed" />
              </packageSources>
            </configuration>
            """).ConfigureAwait(true);
        await WriteAsync(
            Path.Combine(library, "Library.csproj"),
            """
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
              </PropertyGroup>
            </Project>
            """).ConfigureAwait(true);
    }

    private async Task<(int ExitCode, string Error)> ScaffoldAsync(string project)
    {
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(45));
        using var output = new StringWriter();
        using var error = new StringWriter();
        var exitCode = await ToolApplication.RunAsync(
            [
                "scaffold",
                "--project",
                project,
                "--method",
                "Algorithms.Arithmetic.Twice(int)",
                "--mapping",
                "elementwise",
                "--output",
                Path.Combine(testRoot, "scaffold")
            ],
            output,
            error,
            timeout.Token).ConfigureAwait(true);
        return (exitCode, error.ToString());
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }

    private static Task WriteAsync(string path, string text) =>
        File.WriteAllTextAsync(path, text + "\n", new UTF8Encoding(false));
}
