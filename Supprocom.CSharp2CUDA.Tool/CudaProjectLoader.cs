using System.Collections.Concurrent;
using System.Collections.Immutable;
using System.Diagnostics;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Xml.Linq;
using Microsoft.Build.Evaluation;
using Microsoft.Build.Locator;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.MSBuild;
using Microsoft.CodeAnalysis.Text;

namespace Supprocom.CSharp2CUDA.Tool;

internal static class CudaProjectLoader
{
    private static readonly Lock RegistrationLock = new();

    public static async Task<CudaProjectContext> LoadAsync(
        string projectPath,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        projectPath = ValidateProjectPath(projectPath);
        await EnsureRestoreAsync(projectPath, error, cancellationToken).ConfigureAwait(false);
        RegisterMSBuild();
        var model = CudaProjectModel.Load(projectPath);
        ValidateProject(model);
        await WarnAboutUnusedPropertiesAsync(model, error).ConfigureAwait(false);

        var reported = new ConcurrentQueue<(WorkspaceDiagnosticKind Kind, string Message)>();
        var workspace = MSBuildWorkspace.Create(new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["Configuration"] = "Release"
        });
        workspace.RegisterWorkspaceFailedHandler(eventArguments => reported.Enqueue(
            (eventArguments.Diagnostic.Kind, eventArguments.Diagnostic.Message)));

        try
        {
            var project = await workspace.OpenProjectAsync(
                projectPath,
                cancellationToken: cancellationToken).ConfigureAwait(false);
            await RefuseWorkspaceFailuresAsync(reported, error).ConfigureAwait(false);
            if (!string.Equals(project.Language, LanguageNames.CSharp, StringComparison.Ordinal) ||
                await project.GetCompilationAsync(cancellationToken).ConfigureAwait(false) is not
                    CSharpCompilation compilation)
            {
                throw new ToolException(
                    "CS2CUDA102",
                    "Roslyn did not create a C# compilation for the project.");
            }
            // Roslyn can report more while it creates the compilation.
            await RefuseWorkspaceFailuresAsync(reported, error).ConfigureAwait(false);
            await RefuseUnreadableSourcesAsync(project.Solution, cancellationToken).ConfigureAwait(false);

            compilation = ReplaceCoreReference(compilation);
            var compilationErrors = compilation.GetDiagnostics(cancellationToken)
                .Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)
                .ToImmutableArray();
            if (!compilationErrors.IsEmpty)
            {
                throw new ToolException(
                    "CS2CUDA103",
                    $"The source project does not compile: {string.Join(Environment.NewLine, compilationErrors)}");
            }
            return new CudaProjectContext(workspace, project, compilation, model);
        }
        catch
        {
            workspace.Dispose();
            throw;
        }
    }

    // Takes the diagnostics out of the queue, so that each is written once.
    internal static async Task RefuseWorkspaceFailuresAsync(
        ConcurrentQueue<(WorkspaceDiagnosticKind Kind, string Message)> reported,
        TextWriter error)
    {
        var pending = new List<(WorkspaceDiagnosticKind Kind, string Message)>();
        while (reported.TryDequeue(out var diagnostic))
            pending.Add(diagnostic);
        var failures = await ReportWorkspaceDiagnosticsAsync(pending, error).ConfigureAwait(false);
        if (failures.Count > 0)
        {
            throw new ToolException(
                "CS2CUDA102",
                $"Roslyn could not load the complete project: {string.Join(Environment.NewLine, failures)}");
        }
    }

    // Roslyn gives a source file that it cannot read an empty text and no workspace diagnostic,
    // so every empty text is read here to tell an empty file from a lost one.
    private static async Task RefuseUnreadableSourcesAsync(
        Solution solution,
        CancellationToken cancellationToken)
    {
        var unreadable = new List<string>();
        foreach (var document in solution.Projects.SelectMany(static project => project.Documents))
        {
            var text = await document.GetTextAsync(cancellationToken).ConfigureAwait(false);
            if (text.Length != 0 || document.FilePath is not { } path)
                continue;
            try
            {
                using var stream = File.OpenRead(path);
                _ = SourceText.From(stream, throwIfBinaryDetected: true);
            }
            catch (Exception exception) when (
                exception is IOException or UnauthorizedAccessException or InvalidDataException)
            {
                unreadable.Add($"Source file '{path}' cannot be read: {exception.Message}");
            }
        }
        if (unreadable.Count > 0)
            throw new ToolException("CS2CUDA102", string.Join(Environment.NewLine, unreadable));
    }

    // Writes every workspace diagnostic that does not stop the load to the error writer, and returns
    // the failures for the caller to refuse the project with.
    internal static async Task<IReadOnlyList<string>> ReportWorkspaceDiagnosticsAsync(
        IEnumerable<(WorkspaceDiagnosticKind Kind, string Message)> diagnostics,
        TextWriter error)
    {
        var failures = new List<string>();
        foreach (var (kind, message) in diagnostics)
        {
            if (kind == WorkspaceDiagnosticKind.Failure)
                failures.Add(message);
            else
                await error.WriteLineAsync($"Warning: Roslyn reported while loading the project: {message}").ConfigureAwait(false);
        }

        return failures;
    }

    // The build warns about the same values; the tool does not run the build's analyzer.
    private static async Task WarnAboutUnusedPropertiesAsync(CudaProjectModel model, TextWriter error)
    {
        if (!string.IsNullOrWhiteSpace(model.TranspileToCuda) &&
            !bool.TryParse(model.TranspileToCuda, out _))
        {
            await error.WriteLineAsync(
                $"Warning: CS2CUDA051: TranspileToCUDA is '{model.TranspileToCuda}', which is not a boolean. " +
                "It is read as false: only classes with [TranspileToCUDA] are translated.").ConfigureAwait(false);
        }
        if (!string.IsNullOrWhiteSpace(model.TranspileToCudaOutputPath) &&
            !(bool.TryParse(model.TranspileToCuda, out var entireProject) && entireProject))
        {
            await error.WriteLineAsync(
                $"Warning: CS2CUDA063: TranspileToCUDAOutputPath is '{model.TranspileToCudaOutputPath}', but TranspileToCUDA " +
                "is not true. The path is not used: a [TranspileToCUDA] path, or else the assembly name, names the output.")
                .ConfigureAwait(false);
        }
    }

    private static string ValidateProjectPath(string projectPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(projectPath);
        projectPath = Path.GetFullPath(projectPath);
        if (!File.Exists(projectPath))
        {
            throw new ToolException(
                "CS2CUDA101",
                $"Project '{projectPath}' does not exist.");
        }
        if (!string.Equals(
                Path.GetExtension(projectPath),
                ".csproj",
                StringComparison.OrdinalIgnoreCase))
        {
            throw new ToolException(
                "CS2CUDA101",
                $"Project '{projectPath}' is not a C# project.");
        }

        return projectPath;
    }

    internal static void RegisterMSBuild()
    {
        lock (RegistrationLock)
        {
            if (!MSBuildLocator.IsRegistered)
                MSBuildLocator.RegisterDefaults();
        }
    }

    private static async Task EnsureRestoreAsync(
        string projectPath,
        TextWriter warnings,
        CancellationToken cancellationToken)
    {
        using var process = new Process
        {
            StartInfo = new ProcessStartInfo("dotnet")
            {
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            }
        };
        process.StartInfo.ArgumentList.Add("restore");
        process.StartInfo.ArgumentList.Add(projectPath);
        process.StartInfo.ArgumentList.Add("--nologo");
        process.StartInfo.ArgumentList.Add("--verbosity");
        process.StartInfo.ArgumentList.Add("quiet");
        if (!process.Start())
        {
            throw new ToolException(
                "CS2CUDA102",
                "The .NET SDK restore process did not start.");
        }

        // A signal ends this process without cancelling the token; the restore must not outlive it.
        using var interrupted = PosixSignalRegistration.Create(
            PosixSignal.SIGINT,
            _ => TryStop(process));
        using var terminated = PosixSignalRegistration.Create(
            PosixSignal.SIGTERM,
            _ => TryStop(process));
        var standardOutput = process.StandardOutput.ReadToEndAsync(cancellationToken);
        var standardError = process.StandardError.ReadToEndAsync(cancellationToken);
        await WaitForExitOrKillAsync(process, cancellationToken).ConfigureAwait(false);
        var output = await standardOutput.ConfigureAwait(false);
        var error = await standardError.ConfigureAwait(false);
        var lines = (error + "\n" + output).Split(
            '\n',
            StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (process.ExitCode != 0)
        {
            var detail = lines.Length > 0
                ? string.Join(Environment.NewLine, lines)
                : $"dotnet restore returned exit code {process.ExitCode}.";
            throw new ToolException(
                "CS2CUDA102",
                $"The source project restore failed: {detail}");
        }
        foreach (var line in lines
                     .Where(static line => line.Contains(": warning ", StringComparison.Ordinal))
                     .Distinct(StringComparer.Ordinal))
        {
            await warnings.WriteLineAsync($"Warning: dotnet restore reported: {line}").ConfigureAwait(false);
        }
    }

    internal static async Task WaitForExitOrKillAsync(Process process, CancellationToken cancellationToken)
    {
        try
        {
            await process.WaitForExitAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            TryStop(process);
            throw;
        }
    }

    private static void TryStop(Process process)
    {
        try
        {
            if (!process.HasExited)
                process.Kill(entireProcessTree: true);
        }
        catch (InvalidOperationException)
        {
        }
    }

    private static void ValidateProject(CudaProjectModel model)
    {
        if (!model.IsSdkStyle)
        {
            throw new ToolException(
                "CS2CUDA104",
                "The source project must use the SDK project format.");
        }
        if (!string.Equals(model.TargetFramework, "net10.0", StringComparison.Ordinal))
        {
            throw new ToolException(
                "CS2CUDA104",
                "The source project must target only net10.0.");
        }
        if (!string.IsNullOrWhiteSpace(model.TargetFrameworks))
        {
            throw new ToolException(
                "CS2CUDA104",
                "A multi-target source project is not supported.");
        }
        if (!string.IsNullOrWhiteSpace(model.OutputType) &&
            !string.Equals(model.OutputType, "Library", StringComparison.OrdinalIgnoreCase))
        {
            throw new ToolException(
                "CS2CUDA104",
                "The source project must be a library.");
        }
    }

    private static CSharpCompilation ReplaceCoreReference(CSharpCompilation compilation)
    {
        var references = compilation.References
            .Where(static reference => !IsCSharp2CudaReference(reference))
            .Append(MetadataReference.CreateFromFile(typeof(Cuda).Assembly.Location));
        return compilation
            .WithReferences(references)
            .WithOptions(compilation.Options.WithAllowUnsafe(true));
    }

    private static bool IsCSharp2CudaReference(MetadataReference reference)
    {
        if (reference is not PortableExecutableReference { FilePath: { } filePath })
            return false;
        try
        {
            return string.Equals(
                AssemblyName.GetAssemblyName(filePath).Name,
                "Supprocom.CSharp2CUDA",
                StringComparison.Ordinal);
        }
        catch (Exception exception) when (
            exception is ArgumentException or BadImageFormatException or FileLoadException or
                FileNotFoundException)
        {
            return false;
        }
    }
}
