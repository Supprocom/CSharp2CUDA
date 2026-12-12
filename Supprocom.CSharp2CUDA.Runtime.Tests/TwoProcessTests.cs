using System.Diagnostics;
using Xunit;
using Xunit.Abstractions;

namespace Supprocom.CSharp2CUDA.Runtime.Tests;

public sealed class TwoProcessTests(ITestOutputHelper output) : IDisposable
{
    private const int PayloadSize = 2000;
    private const string Seed = "two-process-seed";
    private const int Iterations = 3;
    private const long Unlimited = 1L << 30;
    private const long TwoEntries = 2 * (PayloadSize + 80);

    private readonly TempCacheDirectory root = new();

    public void Dispose() => root.Dispose();

    [Fact]
    public void TwoProcessesOnOneDirectoryProduceEachKeyOnceAndAgreeWithOne()
    {
        var single = RunProbes(1, "single", Unlimited);
        var pair = RunProbes(2, "pair", Unlimited);

        Assert.Equal(single.Outputs[0], pair.Outputs[0]);
        Assert.Equal(single.Outputs[0], pair.Outputs[1]);
        Assert.Equal(3, single.Productions.Count);
        Assert.Equal(3, pair.Productions.Count);
        Assert.Equal(3, pair.Productions.Distinct(StringComparer.Ordinal).Count());
        output.WriteLine($"no eviction: single productions {single.Productions.Count}, two-process productions {pair.Productions.Count}");
    }

    [Fact]
    public void TwoProcessesThatEvictEachOtherStillAgreeWithOne()
    {
        var single = RunProbes(1, "single-small", TwoEntries);
        var pair = RunProbes(2, "pair-small", TwoEntries);

        Assert.Equal(single.Outputs[0], pair.Outputs[0]);
        Assert.Equal(single.Outputs[0], pair.Outputs[1]);
        Assert.True(pair.Productions.Count >= 3);
        output.WriteLine($"with eviction: single productions {single.Productions.Count}, two-process productions {pair.Productions.Count}");
    }

    private static string FindProbe()
    {
        var path = Path.Combine(AppContext.BaseDirectory, "Supprocom.CSharp2CUDA.Runtime.CacheProbe.dll");
        Assert.True(File.Exists(path), $"The probe was not found at {path}.");
        return path;
    }

    private ProbeResult RunProbes(int count, string name, long maxBytes)
    {
        var cacheDirectory = Path.Combine(root.Path, name);
        var counterFile = Path.Combine(root.Path, name + ".counter");
        var probe = FindProbe();
        var processes = new List<Process>();
        var outputs = new List<System.Text.StringBuilder>();
        for (var index = 0; index < count; index++)
        {
            var process = Start(probe, cacheDirectory, counterFile, maxBytes);
            var captured = new System.Text.StringBuilder();
            process.OutputDataReceived += (_, received) =>
            {
                if (received.Data is not null)
                    _ = captured.Append(received.Data).Append('\n');
            };
            process.BeginOutputReadLine();
            processes.Add(process);
            outputs.Add(captured);
        }
        var results = new List<string>();
        for (var index = 0; index < count; index++)
        {
            Assert.True(processes[index].WaitForExit(120_000), "The probe did not finish.");
            processes[index].WaitForExit();
            Assert.True(processes[index].ExitCode == 0, processes[index].StandardError.ReadToEnd());
            results.Add(outputs[index].ToString());
            processes[index].Dispose();
        }
        var productions = File.Exists(counterFile) ? [.. File.ReadAllLines(counterFile)] : new List<string>();
        return new ProbeResult(results, productions);
    }

    private static Process Start(string probe, string cacheDirectory, string counterFile, long maxBytes)
    {
        var start = new ProcessStartInfo(HostPath())
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (var argument in new[]
        {
            "exec",
            probe,
            cacheDirectory,
            Seed,
            PayloadSize.ToString(System.Globalization.CultureInfo.InvariantCulture),
            counterFile,
            maxBytes.ToString(System.Globalization.CultureInfo.InvariantCulture),
            Iterations.ToString(System.Globalization.CultureInfo.InvariantCulture),
        })
        {
            start.ArgumentList.Add(argument);
        }
        return Process.Start(start) ?? throw new InvalidOperationException("The probe did not start.");
    }

    private static string HostPath()
    {
        var current = Environment.ProcessPath;
        return current is not null && Path.GetFileNameWithoutExtension(current).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? current
            : "dotnet";
    }

    private sealed record ProbeResult(List<string> Outputs, List<string> Productions);
}
