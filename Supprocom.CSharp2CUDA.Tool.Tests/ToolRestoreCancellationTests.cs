using System.Diagnostics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

public sealed class ToolRestoreCancellationTests
{
    [Fact]
    public async Task CancellationKillsTheProcess()
    {
        // A command that outlives the test unless it is killed.
        var startInfo = OperatingSystem.IsWindows()
            ? new ProcessStartInfo("ping", ["-n", "600", "127.0.0.1"])
            : new ProcessStartInfo("sleep", ["600"]);
        startInfo.UseShellExecute = false;
        startInfo.RedirectStandardOutput = true;
        using var process = new Process { StartInfo = startInfo };
        process.Start();
        // Ping writes a line a second; unread, it could fill the pipe and never end.
        var output = process.StandardOutput.ReadToEndAsync();
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync().ConfigureAwait(true);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => CudaProjectLoader.WaitForExitOrKillAsync(process, cancelled.Token)).ConfigureAwait(true);

        await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(true);
        await output.ConfigureAwait(true);
        // A process that was not killed runs to its own end and returns 0, however slow the machine is.
        Assert.NotEqual(0, process.ExitCode);
    }
}
