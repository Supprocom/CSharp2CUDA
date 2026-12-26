using System.Diagnostics;

namespace Supprocom.CSharp2CUDA.PackageTests.Verify;

internal sealed class ProcessRunner(
    string evidenceRoot,
    (string Key, string Value)[] environment,
    string? workingDirectory)
{
    private static readonly TimeSpan Timeout = TimeSpan.FromMinutes(30);

    public static async Task<string> ReadGitAsync(string repositoryRoot, string failure, params string[] arguments)
    {
        var result = await CaptureAsync(
            "git",
            ["-C", repositoryRoot, .. arguments],
            null,
            [],
            "git").ConfigureAwait(false);
        var text = result.StandardOutput.Trim();
        Check.That(result.ExitCode == 0 && text.Length > 0, "git", failure);
        return text;
    }

    public async Task<string> RunAsync(
        string name,
        string fileName,
        string[] arguments,
        int expectedExitCode = 0,
        CancellationToken cancellationToken = default)
    {
        var result = await CaptureAsync(fileName, arguments, workingDirectory, environment, name, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(Path.Combine(evidenceRoot, name + ".stdout.txt"), result.StandardOutput, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(Path.Combine(evidenceRoot, name + ".stderr.txt"), result.StandardError, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(
            Path.Combine(evidenceRoot, name + ".exit.txt"),
            result.ExitCode.ToString(System.Globalization.CultureInfo.InvariantCulture),
            cancellationToken).ConfigureAwait(false);
        Check.That(
            result.ExitCode == expectedExitCode,
            name,
            $"{fileName} returned {result.ExitCode.ToString(System.Globalization.CultureInfo.InvariantCulture)} for {name}.{TailOfStandardError(result.StandardError)}");
        return result.StandardOutput + result.StandardError;
    }

    /// <summary>Runs a process and returns its exit code and combined output without judging the code.</summary>
    public async Task<(int ExitCode, string Output)> RunForExitCodeAsync(
        string name,
        string fileName,
        string[] arguments,
        CancellationToken cancellationToken = default)
    {
        var result = await CaptureAsync(fileName, arguments, workingDirectory, environment, name, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(Path.Combine(evidenceRoot, name + ".stdout.txt"), result.StandardOutput, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(Path.Combine(evidenceRoot, name + ".stderr.txt"), result.StandardError, cancellationToken)
            .ConfigureAwait(false);
        await File.WriteAllTextAsync(
            Path.Combine(evidenceRoot, name + ".exit.txt"),
            result.ExitCode.ToString(System.Globalization.CultureInfo.InvariantCulture),
            cancellationToken).ConfigureAwait(false);
        return (result.ExitCode, result.StandardOutput + result.StandardError);
    }

    private static string TailOfStandardError(string standardError)
    {
        var lines = standardError.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        return lines.Length == 0
            ? string.Empty
            : Environment.NewLine + "Last standard error lines:" + Environment.NewLine +
                string.Join(Environment.NewLine, lines.Skip(Math.Max(0, lines.Length - 20)));
    }

    public Task<string> DotNetAsync(
        string name,
        int expectedExitCode,
        string[] arguments,
        CancellationToken cancellationToken = default)
    {
        return RunAsync(name, "dotnet", arguments, expectedExitCode, cancellationToken);
    }

    private static async Task<ProcessResult> CaptureAsync(
        string fileName,
        string[] arguments,
        string? directory,
        (string Key, string Value)[] variables,
        string name,
        CancellationToken cancellationToken = default)
    {
        var startInfo = new ProcessStartInfo(fileName)
        {
            UseShellExecute = false,
            RedirectStandardOutput = true,
            RedirectStandardError = true
        };
        if (directory is not null)
            startInfo.WorkingDirectory = directory;
        foreach (var argument in arguments)
            startInfo.ArgumentList.Add(argument);
        foreach (var (key, value) in variables)
            startInfo.Environment[key] = value;

        using var process = new Process { StartInfo = startInfo };
        Check.That(process.Start(), name, $"Cannot start {fileName}.");
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(Timeout);
        var outputTask = process.StandardOutput.ReadToEndAsync(timeout.Token);
        var errorTask = process.StandardError.ReadToEndAsync(timeout.Token);
        try
        {
            await process.WaitForExitAsync(timeout.Token).ConfigureAwait(false);
            var texts = await Task.WhenAll(outputTask, errorTask).ConfigureAwait(false);
            return new ProcessResult(process.ExitCode, texts[0], texts[1]);
        }
        catch (OperationCanceledException)
        {
            if (!process.HasExited)
                process.Kill(entireProcessTree: true);
            cancellationToken.ThrowIfCancellationRequested();
            Check.Fail(name, $"{fileName} timed out for {name}.");
            throw;
        }
    }
}
