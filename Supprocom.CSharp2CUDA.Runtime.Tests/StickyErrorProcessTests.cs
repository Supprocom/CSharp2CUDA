using System.Diagnostics;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

// A device trap poisons the whole process on some drivers, so the trap runs in a child process (the cache probe's
// "trap" command) and this process only reads what the child reports.
[Trait("Category", "Gpu")]
public sealed class StickyErrorProcessTests
{
    [Fact]
    public void StickyErrorIsPreservedAsTheInnerExceptionOfDispose()
    {
        var probe = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Runtime.CacheProbe.dll");
        Assert.True(File.Exists(probe), $"The probe was not found at {probe}.");
        var start = new ProcessStartInfo(HostPath())
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        start.ArgumentList.Add("exec");
        start.ArgumentList.Add(probe);
        start.ArgumentList.Add("trap");
        var captured = new StringBuilder();
        using var process = Process.Start(start) ?? throw new InvalidOperationException("The probe did not start.");
        process.OutputDataReceived += (_, received) =>
        {
            if (received.Data is not null)
                _ = captured.Append(received.Data).Append('\n');
        };
        process.BeginOutputReadLine();
        Assert.True(process.WaitForExit(120_000), "The probe did not finish.");
        process.WaitForExit();
        var output = captured.ToString();

        Assert.True(process.ExitCode == 0, process.StandardError.ReadToEnd() + output);
        Assert.DoesNotContain("synchronize: none", output, StringComparison.Ordinal);
        Assert.Contains("module-dispose-inner-is-first: True", output, StringComparison.Ordinal);
        Assert.Contains("context-dispose-inner-is-first: True", output, StringComparison.Ordinal);
    }

    private static string HostPath()
    {
        var current = Environment.ProcessPath;
        return current is not null && Path.GetFileNameWithoutExtension(current).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? current
            : "dotnet";
    }
}
