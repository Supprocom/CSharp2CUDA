using System.Security.Cryptography;
using System.Text;
using System.Xml.Linq;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

// Each test is a class of its own, so that xunit runs them side by side; each works in a directory of its own.
[System.Diagnostics.CodeAnalysis.SuppressMessage("Maintainability", "CA1515:Consider making public types internal", Justification = "A base of public test classes must be public.")]
public abstract class ToolProjectTest : IDisposable
{
    protected string TestRoot { get; } = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-tool-tests",
        Guid.NewGuid().ToString("N"));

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

    protected static string ReadRepositoryVersion()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Combine(directory.FullName, "Directory.Build.props")))
            directory = directory.Parent;

        Assert.NotNull(directory);
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        return XDocument.Load(Path.Combine(directory.FullName, "Directory.Build.props"))
            .Descendants("Version")
            .Single()
            .Value;
#pragma warning restore HLQ005
    }

    protected string CreateProject(string source)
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
            source + "\n",
            new UTF8Encoding(false));
        return projectPath;
    }

    private protected static Task<ToolRunResult> ScaffoldAsync(string project, string output) => RunAsync(
        "scaffold",
        "--project",
        project,
        "--method",
        "Algorithms.Arithmetic.Twice(int)",
        "--mapping",
        "elementwise",
        "--output",
        output);

    private protected static async Task<ToolRunResult> RunAsync(params string[] arguments)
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

    protected static string ComputeHash(string path) => Convert.ToHexString(
        SHA256.HashData(File.ReadAllBytes(path)));
}
