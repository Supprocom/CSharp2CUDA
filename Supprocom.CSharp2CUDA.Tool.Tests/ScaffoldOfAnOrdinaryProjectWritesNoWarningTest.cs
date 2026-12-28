using System.IO.Compression;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldOfAnOrdinaryProjectWritesNoWarningTest : ToolWarningTest
{
    [Fact]
    public async Task ScaffoldOfAnOrdinaryProjectWritesNoWarning()
    {
        var directory = Path.Combine(TestRoot, "source");
        var library = Path.Combine(TestRoot, "library");
        var feed = Path.Combine(TestRoot, "feed");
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
            Path.Combine(TestRoot, "NuGet.config"),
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
}
