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
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync().ConfigureAwait(true);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => CudaProjectLoader.WaitForExitOrKillAsync(process, cancelled.Token)).ConfigureAwait(true);

        using var limit = new CancellationTokenSource(TimeSpan.FromSeconds(30));
        await process.WaitForExitAsync(limit.Token).ConfigureAwait(true);
        Assert.True(process.HasExited);
    }
}
