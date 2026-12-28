using System.Reflection;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldCreatesNormalProjectWithoutChangingSourceTest : ToolProjectTest
{
    [Fact]
    public async Task ScaffoldCreatesNormalProjectWithoutChangingSource()
    {
        var project = CreateProject("""
            namespace Algorithms;

            public static class Arithmetic
            {
                public static int Twice(int value) => value * 2;
            }
            """);
        var sourcePath = Path.Combine(Path.GetDirectoryName(project)!, "Algorithm.cs");
        var sourceHash = ComputeHash(sourcePath);
        var output = Path.Combine(TestRoot, "scaffold");

        var result = await RunAsync(
            "scaffold",
            "--project",
            project,
            "--method",
            "Algorithms.Arithmetic.Twice(int)",
            "--mapping",
            "elementwise",
            "--output",
            output);

        Assert.Equal(0, result.ExitCode);
        Assert.Equal(sourceHash, ComputeHash(sourcePath));
        var projectText = (await File.ReadAllTextAsync(Path.Combine(output, "Algorithms.Cuda.csproj")).ConfigureAwait(true));
        var adapter = (await File.ReadAllTextAsync(Path.Combine(output, "CudaAdapter.cs")).ConfigureAwait(true));
        var version = typeof(CudaScaffoldBuilder).Assembly
            .GetCustomAttribute<AssemblyInformationalVersionAttribute>()!
            .InformationalVersion.Split('+')[0];
        Assert.Equal(ReadRepositoryVersion(), version);
        Assert.Contains(
            $"PackageReference Include=\"Supprocom.CSharp2CUDA\" Version=\"{version}\"",
            projectText,
            StringComparison.Ordinal);
        Assert.Contains(
            Path.Combine("Imported", "Algorithm.cs"),
            projectText,
            StringComparison.Ordinal);
        Assert.DoesNotContain("Program Files", projectText, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("Algorithms.Arithmetic.Twice", adapter, StringComparison.Ordinal);
        Assert.True(File.Exists(Path.Combine(output, "csharp2cuda.json")));
    }
}
