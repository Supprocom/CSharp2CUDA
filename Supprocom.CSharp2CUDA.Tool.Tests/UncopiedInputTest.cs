using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[System.Diagnostics.CodeAnalysis.SuppressMessage("Maintainability", "CA1515:Consider making public types internal", Justification = "A base of public test classes must be public.")]
public abstract class UncopiedInputTest : ToolProjectTest
{
    private protected async Task CheckReadsAsFalseAsync(string value)
    {
        var project = CreateProjectWith(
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

    private protected async Task ScaffoldNamesAsync(string item, string warning)
    {
        var project = CreateProjectWith($"<ItemGroup>{item}</ItemGroup>");

        var result = await ScaffoldWithAsync(project).ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains(warning, result.Error, StringComparison.Ordinal);
    }

    private protected Task<ToolRunResult> ScaffoldWithAsync(string project) => RunAsync(
        "scaffold",
        "--project",
        project,
        "--method",
        "Algorithms.Arithmetic.Twice(int)",
        "--mapping",
        "elementwise",
        "--output",
        Path.Combine(TestRoot, "scaffold"));

    private protected string CreateProjectWith(string content)
    {
        var directory = Path.Combine(TestRoot, "source");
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
