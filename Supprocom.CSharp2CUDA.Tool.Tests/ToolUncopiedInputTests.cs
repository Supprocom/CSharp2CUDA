using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class ToolUncopiedInputTests : IDisposable
{
    // Real files needed: the Tool loads a project through MSBuild and scaffold writes project files; one test-owned directory, deleted in Dispose.
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-uncopied-tests-" + Guid.NewGuid().ToString("N"));

    [Fact]
    public async Task ScaffoldSaysThatTheEntireProjectPropertyIsNotCopied()
    {
        var project = CreateProject(
            "<PropertyGroup><TranspileToCUDA>true</TranspileToCUDA></PropertyGroup>");

        var result = await ScaffoldAsync(project).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("TranspileToCUDA is not copied", result.Error, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("yes")]
    [InlineData("1")]
    public async Task CheckSaysThatAValueThatIsNotABooleanIsReadAsFalse(string value)
    {
        var project = CreateProject(
            $"<PropertyGroup><TranspileToCUDA>{value}</TranspileToCUDA></PropertyGroup>");

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains(
            $"CS2CUDA051: TranspileToCUDA is '{value}', which is not a boolean. It is read as false: only classes with [TranspileToCUDA] are translated.",
            result.Error,
            StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("<Using Include=\"System.Globalization\" />", "Using 'System.Globalization' is not in the scaffold")]
    [InlineData("<Reference Include=\"System.Xml\" />", "Reference 'System.Xml' is not in the scaffold")]
    [InlineData("<FrameworkReference Include=\"Microsoft.AspNetCore.App\" />", "FrameworkReference 'Microsoft.AspNetCore.App' is not in the scaffold")]
    public async Task ScaffoldSaysWhichItemsItDoesNotCopy(string item, string warning)
    {
        var project = CreateProject($"<ItemGroup>{item}</ItemGroup>");

        var result = await ScaffoldAsync(project).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains(warning, result.Error, StringComparison.Ordinal);
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }

    private Task<ToolRunResult> ScaffoldAsync(string project) => RunAsync(
        "scaffold",
        "--project",
        project,
        "--method",
        "Algorithms.Arithmetic.Twice(int)",
        "--mapping",
        "elementwise",
        "--output",
        Path.Combine(testRoot, "scaffold"));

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

    private string CreateProject(string content)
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
              {content}
            </Project>
            """ + "\n",
            new UTF8Encoding(false));
        File.WriteAllText(
            Path.Combine(directory, "Algorithm.cs"),
            "namespace Algorithms;\n\npublic static class Arithmetic\n{\n    public static int Twice(int value) => value * 2;\n}\n",
            new UTF8Encoding(false));
        return projectPath;
    }
}
