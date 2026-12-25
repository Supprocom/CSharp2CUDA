using System.Diagnostics;
using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// A device trap poisons every later context of the process that hit it, so each case that can
// trap runs its kernel in its own child process and the test process never traps.
internal static class CudaTrapChild
{
    // CUDA_ERROR_LAUNCH_FAILED, cuda.h (CUDA 13.5): "An exception occurred on the device while executing a kernel."
    // NVIDIA does not say which CUresult __trap() gives; this is the one measured for it. The header gives the same
    // code to other device exceptions, and separate ones to an illegal address (700), a launch timeout (702) and a
    // misaligned address (716), which are not a trap.
    private const int CudaErrorLaunchFailed = 719;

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
        Task<string> output;
        Task<string> error;
        try
        {
            await child.StandardInput.WriteAsync(source.AsMemory(), timeout.Token).ConfigureAwait(false);
            child.StandardInput.Close();
            output = child.StandardOutput.ReadToEndAsync(timeout.Token);
            error = child.StandardError.ReadToEndAsync(timeout.Token);
            await child.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        }
        catch (OperationCanceledException exception) when (timeout.IsCancellationRequested)
        {
            // A child that runs on keeps holding the GPU.
            child.Kill(entireProcessTree: true);
            await child.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
            throw new TimeoutException(
                string.Create(
                    CultureInfo.InvariantCulture,
                    $"The child process of kernel {kernel} ran longer than {limit.TotalSeconds} s and was killed."),
                exception);
        }
        var errorText = await error.ConfigureAwait(false);
        Assert.True(
            child.ExitCode == 0,
            string.Create(CultureInfo.InvariantCulture, $"Child exited with {child.ExitCode}: {errorText}"));
        return (await output.ConfigureAwait(false)).Trim();
    }

    public static void AssertTrapped(string line)
    {
        var expected = string.Create(CultureInfo.InvariantCulture, $"error {CudaErrorLaunchFailed} ");
        Assert.True(
            string.Equals(line, expected + "cuCtxSynchronize", StringComparison.Ordinal) ||
            string.Equals(line, expected + "cuLaunchKernel", StringComparison.Ordinal),
            $"Expected the trap's {expected.Trim()}, the child said: {line}");
    }
}
