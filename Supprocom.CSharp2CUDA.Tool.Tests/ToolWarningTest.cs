using System.Text;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[System.Diagnostics.CodeAnalysis.SuppressMessage("Maintainability", "CA1515:Consider making public types internal", Justification = "A base of public test classes must be public.")]
public abstract class ToolWarningTest : IDisposable
{
    // Real files needed: the Tool loads a project through MSBuild and scaffold writes project files; one test-owned directory, deleted in Dispose.
    protected string TestRoot { get; } = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-warning-tests-" + Guid.NewGuid().ToString("N"));

    public void Dispose()
    {
        Dispose(disposing: true);
        GC.SuppressFinalize(this);
    }

    protected virtual void Dispose(bool disposing)
    {
        if (disposing && Directory.Exists(TestRoot))
            Directory.Delete(TestRoot, recursive: true);
    }

    protected async Task<(int ExitCode, string Error)> ScaffoldAsync(string project)
    {
        using var output = new StringWriter();
        using var error = new StringWriter();
        var exitCode = await ToolApplication.RunAsync(
            [
                "scaffold",
                "--project",
                project,
                "--method",
                "Algorithms.Arithmetic.Twice(int)",
                "--mapping",
                "elementwise",
                "--output",
                Path.Combine(TestRoot, "scaffold")
            ],
            output,
            error,
            CancellationToken.None).ConfigureAwait(true);
        return (exitCode, error.ToString());
    }

    protected static Task WriteAsync(string path, string text) =>
        File.WriteAllTextAsync(path, text + "\n", new UTF8Encoding(false));
}
