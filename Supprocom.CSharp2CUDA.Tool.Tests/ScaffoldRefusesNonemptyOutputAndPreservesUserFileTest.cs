using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ScaffoldRefusesNonemptyOutputAndPreservesUserFileTest : ToolProjectTest
{
    [Fact]
    public async Task ScaffoldRefusesNonemptyOutputAndPreservesUserFile()
    {
        var project = CreateProject("""
            namespace Algorithms;

            public static class Arithmetic
            {
                public static int Twice(int value) => value * 2;
            }
            """);
        var output = Path.Combine(TestRoot, "scaffold");
        Directory.CreateDirectory(output);
        var userFile = Path.Combine(output, "keep.txt");
        await File.WriteAllTextAsync(userFile, "keep\n", new UTF8Encoding(false)).ConfigureAwait(true);

        var result = await ScaffoldAsync(project, output).ConfigureAwait(true);

        Assert.Equal(2, result.ExitCode);
        Assert.Contains("CS2CUDA112", result.Error, StringComparison.Ordinal);
        Assert.Equal("keep\n", (await File.ReadAllTextAsync(userFile).ConfigureAwait(true)));
    }
}
