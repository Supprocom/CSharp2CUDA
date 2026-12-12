using System.Diagnostics;
using System.Text;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class TranspileTwoProcessTests(ITestOutputHelper output) : IDisposable
{
    private readonly TempCacheDirectory root = new();

    public void Dispose() => root.Dispose();

    [Fact]
    public void TwoProbesOnOneDirectoryPrintTheSameHashAndStoreOnce()
    {
        var cacheDirectory = Path.Combine(root.Path, "transpile");
        var probe = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Runtime.CacheProbe.dll");
        Assert.True(File.Exists(probe), $"The probe was not found at {probe}.");
        var processes = new List<Process>();
        var outputs = new List<StringBuilder>();
        for (var index = 0; index < 2; index++)
        {
            var process = Start(probe, cacheDirectory);
            var captured = new StringBuilder();
            process.OutputDataReceived += (_, received) =>
            {
                if (received.Data is not null)
                    _ = captured.Append(received.Data).Append('\n');
            };
            process.BeginOutputReadLine();
            processes.Add(process);
            outputs.Add(captured);
        }
        var lines = new List<string[]>();
        for (var index = 0; index < 2; index++)
        {
            Assert.True(processes[index].WaitForExit(240_000), "The probe did not finish.");
            processes[index].WaitForExit();
            Assert.True(processes[index].ExitCode == 0, processes[index].StandardError.ReadToEnd());
            lines.Add(outputs[index].ToString().Split('\n', StringSplitOptions.RemoveEmptyEntries));
            processes[index].Dispose();
        }
        var hashes = lines.Select(static l => l.First(static line => line.StartsWith("sha ", StringComparison.Ordinal))).ToList();
        Assert.All(lines, static l => Assert.Equal(1, l.Count(static line => line.StartsWith("sha ", StringComparison.Ordinal))));
        Assert.Equal(hashes[0], hashes[1], StringComparer.Ordinal);
        Assert.Equal(64, hashes[0].Length - "sha ".Length);
        Assert.All(lines, static l => Assert.Contains(l, static line => string.Equals(line, "diagnostics 0", StringComparison.Ordinal)));
        var all = lines.SelectMany(static l => l).ToList();
        Assert.Equal(1, all.Count(static line => string.Equals(line, "event Stored", StringComparison.Ordinal)));
        Assert.Equal(1, all.Count(static line => string.Equals(line, "event Miss", StringComparison.Ordinal)));
        output.WriteLine($"two probes: {hashes[0]}; stored {all.Count(static line => string.Equals(line, "event Stored", StringComparison.Ordinal))}; events {string.Join(", ", all.Where(static line => line.StartsWith("event ", StringComparison.Ordinal)))}");
    }

    private static Process Start(string probe, string cacheDirectory)
    {
        var current = Environment.ProcessPath;
        var host = current is not null && Path.GetFileNameWithoutExtension(current).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? current
            : "dotnet";
        var start = new ProcessStartInfo(host)
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (var argument in new[] { "exec", probe, "transpile", cacheDirectory })
            start.ArgumentList.Add(argument);
        return Process.Start(start) ?? throw new InvalidOperationException("The probe did not start.");
    }
}
