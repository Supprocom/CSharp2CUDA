using System.Diagnostics;
using System.Globalization;
using System.Runtime.CompilerServices;

namespace Supprocom.CSharp2CUDA.Tool.Tests;

internal static class TestSuiteTimeLimit
{
    private const int LimitMinutes = 15;
    private static readonly TimeSpan Limit = TimeSpan.FromMinutes(LimitMinutes);
    private static readonly Stopwatch Elapsed = Stopwatch.StartNew();
    private static readonly Timer Watchdog = new(
        static _ => OnExpired(),
        state: null,
        dueTime: Limit,
        period: Timeout.InfiniteTimeSpan);

#pragma warning disable CA2255 // Enforces the unbreakable test-suite time limit regardless of runner, IDE, or CI.
    [ModuleInitializer]
    internal static void Initialize()
    {
        GC.KeepAlive(Watchdog);
    }
#pragma warning restore CA2255

    private static void OnExpired()
    {
        var message = string.Create(
            CultureInfo.InvariantCulture,
            $"CRITICAL ERROR: Supprocom.CSharp2CUDA.Tool.Tests exceeded the {LimitMinutes}-minute test suite time limit (30-minute repository limit; elapsed {Elapsed.Elapsed.TotalSeconds:F1}s). Stopping test run.");
        Console.Error.WriteLine(message);
        Console.Error.Flush();
        Environment.FailFast(message);
    }
}
