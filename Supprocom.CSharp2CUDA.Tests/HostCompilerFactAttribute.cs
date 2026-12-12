using System.Diagnostics;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

[AttributeUsage(AttributeTargets.Method)]
internal sealed class HostCompilerFactAttribute : FactAttribute
{
    public HostCompilerFactAttribute()
    {
        if (!HostCompilerAvailable())
            Skip = "g++ is not available";
    }

    internal static bool HostCompilerAvailable()
    {
        try
        {
            using var process = Process.Start(new ProcessStartInfo("g++", "--version")
            {
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
            });
            if (process is null)
                return false;
            _ = process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            return process.ExitCode == 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }
}
