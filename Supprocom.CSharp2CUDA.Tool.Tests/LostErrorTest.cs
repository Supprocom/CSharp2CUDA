using System.Text;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[System.Diagnostics.CodeAnalysis.SuppressMessage("Maintainability", "CA1515:Consider making public types internal", Justification = "A base of public test classes must be public.")]
public abstract class LostErrorTest : ToolProjectTest
{
    private protected static Task<ToolRunResult> CheckAsync(string project, string method = "Missing.Method()") =>
        RunAsync("check", "--project", project, "--method", method);

    private protected string CreateProjectWith(string items, string source)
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
            {items}
            </Project>
            """ + "\n",
            new UTF8Encoding(false));
        File.WriteAllText(Path.Combine(directory, "Algorithm.cs"), source + "\n", new UTF8Encoding(false));
        return projectPath;
    }
}
