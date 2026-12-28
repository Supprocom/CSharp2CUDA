using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[System.Diagnostics.CodeAnalysis.SuppressMessage("Maintainability", "CA1515:Consider making public types internal", Justification = "A base of public test classes must be public.")]
public abstract class OwnTranslationUnitTest : ToolProjectTest
{
    private protected async Task CheckTakesAsync(string marker)
    {
        var project = CreateMarkedProject(marker);

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("elementwise   Compatible", result.Output, StringComparison.Ordinal);
        Assert.Contains("single-thread Compatible", result.Output, StringComparison.Ordinal);
        Assert.Contains("cs2cuda_Arithmetic_Twice_elementwise", result.Output, StringComparison.Ordinal);
    }

    private protected async Task ScaffoldAndRefreshAsync(string marker, string outputPath)
    {
        var project = CreateMarkedProject(marker);
        var output = Path.Combine(TestRoot, "scaffold");

        var scaffold = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            output).ConfigureAwait(true);
        var refresh = await RunAsync("refresh", "--output", output).ConfigureAwait(true);

        Assert.Equal(0, scaffold.ExitCode);
        Assert.Contains("CUDA output: " + outputPath, scaffold.Output, StringComparison.Ordinal);
        Assert.Equal(0, refresh.ExitCode);
    }

    private protected string CreateMarkedProject(string marker)
    {
        var directory = Path.Combine(TestRoot, "source");
        Directory.CreateDirectory(directory);
        var projectPath = Path.Combine(directory, "Algorithms.csproj");
        File.WriteAllText(
            projectPath,
            """
            <Project Sdk="Microsoft.NET.Sdk">
              <PropertyGroup>
                <TargetFramework>net10.0</TargetFramework>
                <Nullable>enable</Nullable>
                <ImplicitUsings>enable</ImplicitUsings>
              </PropertyGroup>
            </Project>
            """ + "\n",
            new UTF8Encoding(false));
        File.WriteAllText(
            Path.Combine(directory, "Algorithm.cs"),
            $$"""
            using Supprocom.CSharp2CUDA;

            namespace Algorithms;

            public static class Arithmetic
            {
                public static int Twice(int value) => value * 2;
            }

            {{marker}}
            public static unsafe class Kernels
            {
                [CudaGlobal]
                public static void Fill(int* values)
                {
                    values[Cuda.ThreadIdx.X] = 1;
                }
            }
            """ + "\n",
            new UTF8Encoding(false));
        return projectPath;
    }
}
