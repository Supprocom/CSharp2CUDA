using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class RefreshRefusesAChangedOwnedFileTest : ToolProjectTest
{
    [Fact]
    public async Task RefreshRefusesAChangedOwnedFile()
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
        await File.AppendAllTextAsync(
            Path.Combine(output, "CudaAdapter.cs"),
            "// user change\n",
            new UTF8Encoding(false)).ConfigureAwait(true);

        var refresh = await RunAsync("refresh", "--output", output).ConfigureAwait(true);

        Assert.Equal(2, refresh.ExitCode);
        Assert.Contains("CS2CUDA114", refresh.Error, StringComparison.Ordinal);
        Assert.Contains(
            "// user change",
            (await File.ReadAllTextAsync(Path.Combine(output, "CudaAdapter.cs")).ConfigureAwait(true)),
            StringComparison.Ordinal);
    }
}
