using System.Diagnostics;
using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// A device trap poisons every later context of the process that hit it, so each case that can
// trap runs its kernel in its own child process and the test process never traps.
internal static class CudaTrapChild
{
    public static async Task<string> RunAsync(
        string source,
        string kernel,
        string width,
        long left,
        long right,
        TimeSpan limit)
    {
        var childAssembly = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Tests.CudaChild.dll");
        var processPath = Environment.ProcessPath;
        var host = Path.GetFileNameWithoutExtension(processPath) is "dotnet"
            ? processPath!
            : "dotnet";
        var startInfo = new ProcessStartInfo(host)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        startInfo.ArgumentList.Add("exec");
        startInfo.ArgumentList.Add(childAssembly);
        startInfo.ArgumentList.Add(kernel);
        startInfo.ArgumentList.Add(width);
        startInfo.ArgumentList.Add(left.ToString(CultureInfo.InvariantCulture));
        startInfo.ArgumentList.Add(right.ToString(CultureInfo.InvariantCulture));

        using var child = Process.Start(startInfo)!;
        using var timeout = new CancellationTokenSource(limit);
        await child.StandardInput.WriteAsync(source.AsMemory(), timeout.Token).ConfigureAwait(false);
        child.StandardInput.Close();
        var output = child.StandardOutput.ReadToEndAsync(timeout.Token);
        var error = child.StandardError.ReadToEndAsync(timeout.Token);
        await child.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        var errorText = await error.ConfigureAwait(false);
        Assert.True(
            child.ExitCode == 0,
            string.Create(CultureInfo.InvariantCulture, $"Child exited with {child.ExitCode}: {errorText}"));
        return (await output.ConfigureAwait(false)).Trim();
    }

    public static void AssertTrapped(string line)
    {
        Assert.StartsWith("error ", line, StringComparison.Ordinal);
        Assert.True(
            line.EndsWith(" cuCtxSynchronize", StringComparison.Ordinal) ||
            line.EndsWith(" cuLaunchKernel", StringComparison.Ordinal),
            line);
    }
}
