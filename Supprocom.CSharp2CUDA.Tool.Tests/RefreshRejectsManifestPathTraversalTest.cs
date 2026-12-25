using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class RefreshRejectsManifestPathTraversalTest : ToolProjectTest
{
    [Fact]
    public async Task RefreshRejectsManifestPathTraversal()
    {
        var project = CreateProject("""
            namespace Algorithms;

            public static class Arithmetic
            {
                public static int Twice(int value) => value * 2;
            }
            """);
        var output = Path.Combine(TestRoot, "scaffold");
        var create = await ScaffoldAsync(project, output);
        Assert.Equal(0, create.ExitCode);
        var manifestPath = Path.Combine(output, "csharp2cuda.json");
        var manifest = (await File.ReadAllTextAsync(manifestPath).ConfigureAwait(true))
            .Replace(
                "\"path\": \"CudaAdapter.cs\"",
                "\"path\": \"../outside.cs\"",
                StringComparison.Ordinal);
        await File.WriteAllTextAsync(manifestPath, manifest, new UTF8Encoding(false)).ConfigureAwait(true);

        var refresh = await RunAsync("refresh", "--output", output).ConfigureAwait(true);

        Assert.Equal(2, refresh.ExitCode);
        Assert.Contains("CS2CUDA113", refresh.Error, StringComparison.Ordinal);
        Assert.False(File.Exists(Path.Combine(TestRoot, "outside.cs")));
    }
}
