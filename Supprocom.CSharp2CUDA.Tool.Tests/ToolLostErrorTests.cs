using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class ToolLostErrorTests : IDisposable
{
    // Real files needed: the Tool restores and loads a project through MSBuild; one test-owned directory, deleted in Dispose.
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-error-tests-" + Guid.NewGuid().ToString("N"));

    [Fact]
    public async Task EveryCompileErrorIsWritten()
    {
        var project = CreateProject(
            string.Empty,
            "public static class Broken { public static int First() => missingFirst; public static int Second() => missingSecond; }");

        var result = await CheckAsync(project).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA103", result.Error, StringComparison.Ordinal);
        Assert.Contains("missingFirst", result.Error, StringComparison.Ordinal);
        Assert.Contains("missingSecond", result.Error, StringComparison.Ordinal);
    }

    [Fact]
    public async Task EveryRestoreErrorIsWritten()
    {
        var project = CreateProject(
            """
              <ItemGroup>
                <PackageReference Include="Missing.Package.First" Version="1.0.0" />
                <PackageReference Include="Missing.Package.Second" Version="1.0.0" />
              </ItemGroup>
            """,
            "public static class Empty { }");
        var directory = Path.GetDirectoryName(project) ?? testRoot;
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

    [Fact]
    public async Task EveryTranslationErrorOfAMethodIsWritten()
    {
        var project = CreateProject(
            string.Empty,
            "public static class Arithmetic { public static int Twice(int value) { var first = new object(); var second = \"text\"; return value * 2; } }");

        var check = await CheckAsync(project, "Arithmetic.Twice(int)").ConfigureAwait(true);
        var scaffold = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            Path.Combine(testRoot, "scaffold")).ConfigureAwait(true);

        Assert.Equal(1, check.ExitCode);
        Assert.Contains("elementwise: ", check.Error, StringComparison.Ordinal);
        Assert.Equal(2, scaffold.ExitCode);
        Assert.True(
            scaffold.Error.Split("error CS2CUDA").Length > 2,
            scaffold.Error);
    }

    [Fact]
    public async Task ARestoreWarningIsWritten()
    {
        var project = CreateProject(
            """
              <Target Name="WarnOnRestore" BeforeTargets="Restore">
                <Warning Code="TEST001" Text="restore says this" />
              </Target>
            """,
            "public static class Empty { }");

        var result = await CheckAsync(project).ConfigureAwait(true);

        Assert.Contains("restore says this", result.Error, StringComparison.Ordinal);
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }

    private static Task<ToolRunResult> CheckAsync(string project, string method = "Missing.Method()") =>
        RunAsync("check", "--project", project, "--method", method);

    private static async Task<ToolRunResult> RunAsync(params string[] arguments)
    {
        using var output = new StringWriter();
        using var error = new StringWriter();
        var exitCode = await ToolApplication.RunAsync(
            arguments,
            output,
            error,
            CancellationToken.None).ConfigureAwait(true);
        return new ToolRunResult(exitCode, output.ToString(), error.ToString());
    }

    private string CreateProject(string items, string source)
    {
        var directory = Path.Combine(testRoot, "source");
        Directory.CreateDirectory(directory);
        var projectPath = Path.Combine(directory, "Algorithms.csproj");
        File.WriteAllText(
            projectPath,
            $"""
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
              </PropertyGroup>
            {items}
            </Project>
            """ + "\n",
            new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "Algorithm.cs"), source + "\n", new UTF8Encoding(false));
        return projectPath;
    }
}
