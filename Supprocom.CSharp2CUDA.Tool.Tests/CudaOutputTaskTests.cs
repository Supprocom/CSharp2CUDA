using System.Collections;
using System.Runtime.CompilerServices;
using System.Text;
using Microsoft.Build.Framework;
using Supprocom.CSharp2CUDA.Build;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

[Collection(ToolSuite.Name)]
public sealed class CudaOutputTaskTests : IDisposable
{
    private readonly string testRoot = Path.Combine(
        Path.GetTempPath(),
        "csharp2cuda-output-task-tests-" + Guid.NewGuid().ToString("N"));

    [Fact]
    public void TrackedOutputOutsideCurrentOutputDirectoryStaysAndIsLogged()
    {
        CudaProjectLoader.RegisterMSBuild();
        VerifyOutsideOutputDirectory();
    }

    [Fact]
    public void TrackedOutputBehindALinkFailsEveryRunUntilRemoved()
    {
        CudaProjectLoader.RegisterMSBuild();
        VerifyLinkedTrackedOutput();
    }

    [Fact]
    public void TrackedOutputThatCannotBeReachedFailsTheRun()
    {
        // Windows has no file mode that denies the owner a directory.
        if (OperatingSystem.IsWindows())
            return;
        CudaProjectLoader.RegisterMSBuild();
        VerifyUnreachableTrackedOutput();
    }

    public void Dispose()
    {
        if (Directory.Exists(testRoot))
            Directory.Delete(testRoot, recursive: true);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void VerifyOutsideOutputDirectory()
    {
        var previousDirectory = Path.Combine(testRoot, "previous");
        var movedDirectory = Path.Combine(testRoot, "moved");
        Directory.CreateDirectory(previousDirectory);
        Directory.CreateDirectory(movedDirectory);
        var staleCuda = Path.Combine(previousDirectory, "StaleOutput.cu");
        var manifest = Path.Combine(testRoot, "Supprocom.CSharp2CUDA.outputs");
        File.WriteAllText(staleCuda, "// earlier build\n", new UTF8Encoding(false));
        File.WriteAllText(manifest, staleCuda + Environment.NewLine, new UTF8Encoding(false));

        var (succeeded, messages, errors) = RunPrepare(movedDirectory, manifest);

        Assert.True(succeeded);
        Assert.Empty(errors);
        Assert.Contains(messages, static item => item.Contains("was left in place", StringComparison.Ordinal));
        Assert.True(File.Exists(staleCuda));
        Assert.False(File.Exists(manifest));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private void VerifyLinkedTrackedOutput()
    {
        var outputDirectory = Path.Combine(testRoot, "out");
        Directory.CreateDirectory(outputDirectory);
        var staleCuda = Path.Combine(outputDirectory, "StaleOutput.cu");
        var linkTarget = staleCuda + ".target";
        var manifest = Path.Combine(testRoot, "Supprocom.CSharp2CUDA.outputs");
        File.WriteAllText(linkTarget, "// target\n", new UTF8Encoding(false));
        File.CreateSymbolicLink(staleCuda, linkTarget);
        File.WriteAllText(manifest, staleCuda + Environment.NewLine, new UTF8Encoding(false));

        var first = RunPrepare(outputDirectory, manifest);
        var second = RunPrepare(outputDirectory, manifest);

        Assert.False(first.Succeeded);
        Assert.Contains(first.Errors, static item => item.Contains("CS2CUDA023", StringComparison.Ordinal) &&
            item.Contains("was not removed", StringComparison.Ordinal));
        Assert.True(File.Exists(manifest));
        Assert.False(second.Succeeded);
        Assert.Contains(second.Errors, static item => item.Contains("CS2CUDA023", StringComparison.Ordinal) &&
            item.Contains("was not removed", StringComparison.Ordinal));

        File.Delete(staleCuda);
        var cleared = RunPrepare(outputDirectory, manifest);

        Assert.True(cleared.Succeeded);
        Assert.Empty(cleared.Errors);
        Assert.False(File.Exists(manifest));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    [System.Runtime.Versioning.UnsupportedOSPlatform("windows")]
    private void VerifyUnreachableTrackedOutput()
    {
        var outputDirectory = Path.Combine(testRoot, "out");
        var closed = Path.Combine(outputDirectory, "closed");
        Directory.CreateDirectory(closed);
        var staleCuda = Path.Combine(closed, "StaleOutput.cu");
        var manifest = Path.Combine(testRoot, "Supprocom.CSharp2CUDA.outputs");
        File.WriteAllText(staleCuda, "// earlier build\n", new UTF8Encoding(false));
        File.WriteAllText(manifest, staleCuda + Environment.NewLine, new UTF8Encoding(false));
        File.SetUnixFileMode(closed, UnixFileMode.None);
        try
        {
            var result = RunPrepare(outputDirectory, manifest);

            Assert.False(result.Succeeded);
            Assert.True(File.Exists(manifest));
        }
        finally
        {
            File.SetUnixFileMode(closed, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private (bool Succeeded, List<string> Messages, List<string> Errors) RunPrepare(
        string outputDirectory,
        string manifestPath)
    {
        var engine = new RecordingBuildEngine();
        var task = new CudaOutputTask
        {
            BuildEngine = engine,
            OutputDirectory = outputDirectory,
            ManifestPath = manifestPath,
            IntermediatePayloadPath = Path.Combine(testRoot, "Supprocom.CSharp2CUDA.payload")
        };
        var succeeded = task.Execute();
        return (succeeded, engine.Messages, engine.Errors);
    }

    private sealed class RecordingBuildEngine : IBuildEngine
    {
        public List<string> Messages { get; } = [];

        public List<string> Errors { get; } = [];

        public bool ContinueOnError => false;

        public int LineNumberOfTaskNode => 0;

        public int ColumnNumberOfTaskNode => 0;

        public string ProjectFileOfTaskNode => string.Empty;

        public bool BuildProjectFile(
            string projectFileName,
            string[] targetNames,
            IDictionary globalProperties,
            IDictionary targetOutputs) => false;

        public void LogCustomEvent(CustomBuildEventArgs e)
        {
        }

        public void LogErrorEvent(BuildErrorEventArgs e) =>
            Errors.Add($"{e.Code}: {e.Message}");

        public void LogMessageEvent(BuildMessageEventArgs e) =>
            Messages.Add(e.Message ?? string.Empty);

        public void LogWarningEvent(BuildWarningEventArgs e)
        {
        }
    }
}
