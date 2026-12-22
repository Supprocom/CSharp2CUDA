using System.Diagnostics;
using System.Globalization;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaInlineArrayTrapTests
{
    [CudaFact]
    public async Task CudaInlineArrayOutOfRangeIndexTrapsTheLaunch()
    {
        var result = InlineArrayProbeSources.Transpile(InlineArrayProbeSources.KernelsSource, "ProbeKernels.cs");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));

        // A device trap poisons every later context of the process that hit it, so the trap
        // runs in a child process and this process never traps. The kernel writes num[index] of
        // a DType; num[3] is the 32-bit value at index 6.
        var childAssembly = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Tests.CudaChild.dll");
        var processPath = Environment.ProcessPath;
        var host = processPath is not null && Path.GetFileNameWithoutExtension(processPath) is "dotnet"
            ? processPath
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
        startInfo.ArgumentList.Add("inline_array_trap");
        startInfo.ArgumentList.Add("64");
        startInfo.ArgumentList.Add("3");
        startInfo.ArgumentList.Add("4");
        startInfo.ArgumentList.Add("6");

        using var child = Process.Start(startInfo) ??
            throw new InvalidOperationException($"{startInfo.FileName} did not start.");
        using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(120));
        await child.StandardInput.WriteAsync(result.Source.AsMemory(), timeout.Token).ConfigureAwait(false);
        child.StandardInput.Close();
        var output = child.StandardOutput.ReadToEndAsync(timeout.Token);
        var error = child.StandardError.ReadToEndAsync(timeout.Token);
        await child.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
        var lines = (await output.ConfigureAwait(false)).Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

        var errorText = await error.ConfigureAwait(false);
        Assert.True(
            child.ExitCode == 0,
            string.Create(CultureInfo.InvariantCulture, $"Child exited with {child.ExitCode}: {errorText}"));
        Assert.Equal(2, lines.Length);
        Assert.Equal("inrange ok 1", lines[0]);
        Assert.StartsWith("outofrange error ", lines[1], StringComparison.Ordinal);
        Assert.True(
            lines[1].EndsWith(" cuCtxSynchronize", StringComparison.Ordinal) ||
            lines[1].EndsWith(" cuLaunchKernel", StringComparison.Ordinal),
            lines[1]);
    }
}
