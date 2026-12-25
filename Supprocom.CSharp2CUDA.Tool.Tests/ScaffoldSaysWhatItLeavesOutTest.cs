using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldSaysWhatItLeavesOutTest : ToolWarningTest
{
    [Fact]
    public async Task ScaffoldSaysWhatItLeavesOut()
    {
        var directory = Path.Combine(TestRoot, "source");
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
                <Analyzer Include="{typeof(ScaffoldSaysWhatItLeavesOutTest).Assembly.Location}" />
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
}
