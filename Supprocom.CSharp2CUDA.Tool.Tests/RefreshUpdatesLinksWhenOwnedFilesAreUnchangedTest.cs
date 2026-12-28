using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class RefreshUpdatesLinksWhenOwnedFilesAreUnchangedTest : ToolProjectTest
{
    [Fact]
    public async Task RefreshUpdatesLinksWhenOwnedFilesAreUnchanged()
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
        await File.WriteAllTextAsync(
            Path.Combine(Path.GetDirectoryName(project)!, "Helper.cs"),
            "namespace Algorithms; internal static class Helper { public static int One => 1; }\n",
            new UTF8Encoding(false)).ConfigureAwait(true);

        var refresh = await RunAsync("refresh", "--output", output).ConfigureAwait(true);

        Assert.Equal(0, refresh.ExitCode);
        Assert.Contains(
            Path.Combine("Imported", "Helper.cs"),
            (await File.ReadAllTextAsync(Path.Combine(output, "Algorithms.Cuda.csproj")).ConfigureAwait(true)),
            StringComparison.Ordinal);
    }
}
