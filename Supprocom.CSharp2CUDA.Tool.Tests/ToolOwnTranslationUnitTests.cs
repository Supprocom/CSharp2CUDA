using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class ToolOwnTranslationUnitTests : IDisposable
{
    // Real files needed: the Tool loads a project through MSBuild and scaffold writes project files; one test-owned directory, deleted in Dispose.
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-unit-tests-" + Guid.NewGuid().ToString("N"));

    [Theory]
    [InlineData("[TranspileToCUDA]")]
    [InlineData("[TranspileToCUDA(\"cuda/own.cu\")]")]
    public async Task CheckTakesTheAdapterEntryPointBesideTheProjectsOwn(string marker)
    {
        var project = CreateProject(marker);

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

    [Theory]
    [InlineData("[TranspileToCUDA]", "cuda/Algorithms.cu")]
    [InlineData("[TranspileToCUDA(\"cuda/own.cu\")]", "cuda/own.cu")]
    public async Task ScaffoldAndRefreshAcceptTheProjectsOwnTranslationUnit(string marker, string outputPath)
    {
        var project = CreateProject(marker);
        var output = Path.Combine(testRoot, "scaffold");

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

    [Fact]
    public async Task CheckTakesAProjectWithItsOwnClassNamedTranspileToCuda()
    {
        var project = CreateProject("public static class TranspileToCUDA { }\n\n[Supprocom.CSharp2CUDA.TranspileToCUDA]");

        var result = await RunAsync(
            "check",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)").ConfigureAwait(true);

        Assert.Equal(0, result.ExitCode);
        Assert.Contains("elementwise   Compatible", result.Output, StringComparison.Ordinal);
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }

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

    private string CreateProject(string marker)
    {
        var directory = Path.Combine(testRoot, "source");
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
