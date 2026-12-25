using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ToolManifestFieldTests : ToolProjectTest
{
    private const string Strings =
        "\"schemaVersion\":1,\"sourceProject\":\"a\",\"method\":\"b\",\"mapping\":\"c\"," +
        "\"projectFile\":\"d\",\"adapterFile\":\"e\",\"cudaOutputPath\":\"f\"";

    [Theory]
    [InlineData("{\"schemaVersion\":1}", "sourceProject")]
    [InlineData("{" + Strings + ",\"generatedFiles\":[]}", "sourceFiles")]
    [InlineData("{" + Strings + ",\"sourceFiles\":[]}", "generatedFiles")]
    [InlineData("{" + Strings + ",\"sourceFiles\":[null],\"generatedFiles\":[]}", "sourceFiles[]")]
    [InlineData("{" + Strings + ",\"sourceFiles\":[],\"generatedFiles\":[null]}", "generatedFiles[]")]
    [InlineData("{" + Strings + ",\"sourceFiles\":[],\"generatedFiles\":[{\"sha256\":\"a\"}]}", "generatedFiles[].path")]
    [InlineData("{" + Strings + ",\"sourceFiles\":[],\"generatedFiles\":[{\"path\":\"a\"}]}", "generatedFiles[].sha256")]
    [InlineData("{\"schemaVersion\":1,\"sourceProject\":\"a\",\"method\":\"\",\"mapping\":\"c\",\"projectFile\":\"d\",\"adapterFile\":\"e\",\"cudaOutputPath\":\"f\",\"sourceFiles\":[],\"generatedFiles\":[]}", "method")]
    public async Task RefreshNamesTheMissingManifestField(string manifest, string field)
    {
        Directory.CreateDirectory(TestRoot);
        await File.WriteAllTextAsync(
            Path.Combine(TestRoot, CudaScaffoldStore.ManifestFileName),
            manifest,
            new UTF8Encoding(false)).ConfigureAwait(true);
        using var output = new StringWriter();
        using var error = new StringWriter();

        var exitCode = await ToolApplication.RunAsync(
            ["refresh", "--output", TestRoot],
            output,
            error,
            CancellationToken.None).ConfigureAwait(true);

        Assert.Equal(2, exitCode);
        Assert.Contains("CS2CUDA113", error.ToString(), StringComparison.Ordinal);
        Assert.Contains($"'{field}'", error.ToString(), StringComparison.Ordinal);
    }
}
