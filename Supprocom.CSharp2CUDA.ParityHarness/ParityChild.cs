using System.Diagnostics;
using System.Text;

namespace Supprocom.CSharp2CUDA.ParityHarness;

/// <summary>
/// Runs a case that can trap in a child process, so a poisoned CUDA context never reaches the test process. The child compiles,
/// runs the safe inputs, then (when the CPU throws on some inputs) runs them all to see whether the device traps.
/// </summary>
public static class ParityChild
{
    public const string AssemblyFileName = "Supprocom.CSharp2CUDA.ParityHarness.Child.dll";

    public static ParityResult Run(
        ParityCase parityCase,
        ParityOptions? options = null,
        string? childAssemblyPath = null,
        TimeSpan? timeout = null,
        IReadOnlyDictionary<string, string>? environment = null)
    {
        ArgumentNullException.ThrowIfNull(parityCase);
        options ??= new ParityOptions();
        var childOptions = new ParityOptions
        {
            Count = options.Count,
            Seed = options.Seed,
            MathMode = options.MathMode,
            ExtraCompilerOptions = options.ExtraCompilerOptions,
            RequireExactMathOptions = options.RequireExactMathOptions,
            ProbeTraps = true,
        };
        var path = childAssemblyPath ?? Path.Combine(AppContext.BaseDirectory, AssemblyFileName);
        if (!File.Exists(path))
            return Failed(parityCase, childOptions, $"the child process assembly was not found at {path}");

        using var process = Start(path, environment);
        var output = new StringBuilder();
        var errors = new StringBuilder();
        process.OutputDataReceived += (_, received) =>
        {
            if (received.Data is not null)
            {
                lock (output)
                    _ = output.Append(received.Data).Append('\n');
            }
        };
        process.ErrorDataReceived += (_, received) =>
        {
            if (received.Data is not null)
            {
                lock (errors)
                    _ = errors.Append(received.Data).Append('\n');
            }
        };
        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        process.StandardInput.Write(ParityJson.ToJson(new ParityChildRequest(parityCase, childOptions)));
        process.StandardInput.Close();
        if (!process.WaitForExit(timeout ?? TimeSpan.FromMinutes(10)))
        {
            process.Kill(entireProcessTree: true);
            return Failed(parityCase, childOptions, "the child process timed out");
        }
        process.WaitForExit();

        string text;
        lock (output)
            text = output.ToString();
        foreach (var line in text.Split('\n').Reverse())
        {
            if (line.StartsWith(ParityJson.ResultMarker, StringComparison.Ordinal))
                return ParityJson.ReadResult(line[ParityJson.ResultMarker.Length..]);
        }
        string errorText;
        lock (errors)
            errorText = errors.ToString();
        return Failed(parityCase, childOptions, $"the child process exited with code {process.ExitCode} and no result: {errorText}");
    }

    private static Process Start(string childAssemblyPath, IReadOnlyDictionary<string, string>? environment)
    {
        var current = Environment.ProcessPath;
        var host = current is not null && Path.GetFileNameWithoutExtension(current).Equals("dotnet", StringComparison.OrdinalIgnoreCase)
            ? current
            : "dotnet";
        var start = new ProcessStartInfo(host)
        {
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        if (environment is not null)
        {
            foreach (var (name, value) in environment)
                start.Environment[name] = value;
        }
        start.ArgumentList.Add("exec");
        start.ArgumentList.Add(childAssemblyPath);
        return Process.Start(start) ?? throw new InvalidOperationException("The child process did not start.");
    }

    private static ParityResult Failed(ParityCase parityCase, ParityOptions options, string error)
    {
        var inputs = ParityInputs.Create(parityCase, options);
        return new ParityResult
        {
            CaseId = parityCase.Id,
            Category = parityCase.Category,
            Signature = parityCase.Signature,
            Inputs = inputs.Count,
            Compared = 0,
            Mismatches = 0,
            BothNaNPayloadDiffers = 0,
            InputSha256 = inputs.Sha256,
            InChild = true,
            Error = error,
        };
    }
}
