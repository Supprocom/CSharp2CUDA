using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;

namespace Supprocom.CSharp2CUDA.Tool;

internal static class ToolApplication
{
    private const string AdapterEntryPointPrefix = "Supprocom.CSharp2CUDA.Generated.CudaAdapter.Run(";

    [System.Diagnostics.CodeAnalysis.SuppressMessage("Design", "CA1031:Do not catch general exception types", Justification = "The CLI boundary renders unexpected failures and returns a nonzero exit code instead of crashing the host.")]
    public static async Task<int> RunAsync(
        IReadOnlyList<string> arguments,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        try
        {
            var command = CommandLine.Parse(arguments);
            return command.Kind switch
            {
                ToolCommandKind.Help => ShowHelp(output),
                ToolCommandKind.Check => await CheckAsync(
                    command,
                    output,
                    error,
                    cancellationToken).ConfigureAwait(false),
                ToolCommandKind.Scaffold => await ScaffoldAsync(
                    command,
                    output,
                    error,
                    cancellationToken).ConfigureAwait(false),
                ToolCommandKind.Refresh => await RefreshAsync(
                    command,
                    output,
                    error,
                    cancellationToken).ConfigureAwait(false),
                ToolCommandKind.Transpile => await TranspileAsync(
                    command,
                    output,
                    error,
                    cancellationToken).ConfigureAwait(false),
                _ => throw new InvalidOperationException("The command kind is not valid.")
            };
        }
        catch (ToolException exception)
        {
            await error.WriteLineAsync($"{exception.Code}: {exception.Message}").ConfigureAwait(false);
            return 2;
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            await error.WriteLineAsync("CS2CUDA199: The operation was canceled.").ConfigureAwait(false);
            return 2;
        }
        catch (Exception exception)
        {
            await error.WriteLineAsync(
                $"CS2CUDA199: The tool failed: {exception.Message}").ConfigureAwait(false);
            return 2;
        }
    }

    private static int ShowHelp(TextWriter output)
    {
        output.WriteLine(CommandLine.HelpText);
        return 0;
    }

    private static CudaTranspilationCache? CreateCache(string? cacheDirectory, string? baseDirectory = null)
    {
        if (string.IsNullOrWhiteSpace(cacheDirectory))
            return null;
        var trimmed = cacheDirectory.Trim();
        try
        {
            var combined = !Path.IsPathFullyQualified(trimmed) && !string.IsNullOrWhiteSpace(baseDirectory)
                ? Path.Combine(baseDirectory, trimmed)
                : trimmed;
            return new CudaTranspilationCache(diskCacheDirectory: Path.GetFullPath(combined));
        }
        catch (Exception exception) when (
            exception is ArgumentException or NotSupportedException or PathTooLongException)
        {
            throw new ToolException(
                "CS2CUDA100",
                $"Argument '--cache-dir' path '{cacheDirectory}' is not valid: {exception.Message}");
        }
    }

    private static async Task WarnIfCacheUnavailableAsync(
        CudaTranspilationCache? cache,
        CudaTranspilationCacheStatistics? before,
        TextWriter error)
    {
        if (cache is null || before is null)
            return;
        var after = cache.GetStatistics();
        if (after.DiskReadErrors > before.DiskReadErrors || after.DiskWriteErrors > before.DiskWriteErrors)
        {
            await error.WriteLineAsync(
                $"CS2CUDA074: The cache directory '{cache.DiskCacheDirectory}' cannot be used: " +
                $"{cache.LastDiskError ?? "I/O error"}").ConfigureAwait(false);
        }
    }

    private static async Task<int> CheckAsync(
        ToolCommand command,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        var cache = CreateCache(command.CacheDirectory);
        var before = cache?.GetStatistics();
        using var project = await CudaProjectLoader.LoadAsync(command.ProjectPath!, error, cancellationToken)
            .ConfigureAwait(false);
        var method = CudaMethodSelector.Select(project.Compilation, command.Method!);
        using var elementwiseErrors = new StringWriter();
        using var singleThreadErrors = new StringWriter();
        var rows = await Task.WhenAll(
            Task.Run(() => CheckMapping(project, method, CudaAdapterMapping.Elementwise, elementwiseErrors, cache), cancellationToken),
            Task.Run(() => CheckMapping(project, method, CudaAdapterMapping.SingleThread, singleThreadErrors, cache), cancellationToken))
            .ConfigureAwait(false);
        await WriteBufferedAsync(error, elementwiseErrors).ConfigureAwait(false);
        await WriteBufferedAsync(error, singleThreadErrors).ConfigureAwait(false);
        await WarnIfCacheUnavailableAsync(cache, before, error).ConfigureAwait(false);
        await WriteCheckReportAsync(output, project, method, rows).ConfigureAwait(false);
        return rows.Any(static row => row.Supported) ? 0 : 1;
    }

    private static async Task WriteBufferedAsync(TextWriter target, StringWriter source)
    {
        var text = source.ToString();
        if (text.Length > 0)
            await target.WriteAsync(text).ConfigureAwait(false);
    }

    private static async Task WriteCheckReportAsync(
        TextWriter output,
        CudaProjectContext project,
        CudaMethodSelection method,
        CudaCompatibilityRow[] rows)
    {
        await output.WriteLineAsync($"Project: {project.Model.ProjectPath}").ConfigureAwait(false);
        await output.WriteLineAsync($"Method: {method.CanonicalName}").ConfigureAwait(false);
        await output.WriteLineAsync(string.Empty).ConfigureAwait(false);
        await output.WriteLineAsync("Mapping       Status       Detail").ConfigureAwait(false);
        await output.WriteLineAsync("------------- ------------ ----------------------------------------")
            .ConfigureAwait(false);
        foreach (var row in rows)
        {
            await output.WriteLineAsync(
                $"{CudaScaffoldBuilder.FormatMapping(row.Mapping),-13} {row.Status,-12} {row.Detail}")
                .ConfigureAwait(false);
        }
    }

    private static CudaCompatibilityRow CheckMapping(
        CudaProjectContext project,
        CudaMethodSelection method,
        CudaAdapterMapping mapping,
        TextWriter error,
        CudaTranspilationCache? cache)
    {
        try
        {
            var adapter = CudaAdapterGenerator.Generate(
                project.Compilation,
                method,
                mapping,
                // check writes no file; an empty path cannot conflict with one the project names.
                string.Empty);
            var result = CudaAdapterGenerator.Transpile(
                project.Compilation,
                adapter,
                project.Model.ProjectDirectory,
                Path.Combine(
                    project.Model.ProjectDirectory,
                    ".csharp2cuda",
                    "CudaAdapter.g.cs"),
                cache);
            if (!result.Succeeded)
            {
                // The table row holds one error; the others go to the error writer.
                var errors = GetErrors(result.Diagnostics);
                foreach (var further in errors.Skip(1))
                    error.WriteLine($"{CudaScaffoldBuilder.FormatMapping(mapping)}: {further}");
                return new CudaCompatibilityRow(
                    mapping,
                    false,
                    "Not supported",
                    errors[0]);
            }
            // The project's own kernels are translated too; the adapter adds exactly one.
            var entryPoint = result.EntryPoints.First(static entry =>
                entry.ManagedName.StartsWith(AdapterEntryPointPrefix, StringComparison.Ordinal));
            return new CudaCompatibilityRow(
                mapping,
                true,
                "Compatible",
                entryPoint.CudaName);
        }
        catch (ToolException exception)
        {
            return new CudaCompatibilityRow(
                mapping,
                false,
                "Not supported",
                exception.Message);
        }
    }

    private static async Task<int> ScaffoldAsync(
        ToolCommand command,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        var outputDirectory = Path.GetFullPath(command.OutputPath!);
        var cache = CreateCache(command.CacheDirectory);
        var before = cache?.GetStatistics();
        using var project = await CudaProjectLoader.LoadAsync(
            command.ProjectPath!,
            error,
            cancellationToken).ConfigureAwait(false);
        var method = CudaMethodSelector.Select(project.Compilation, command.Method!);
        var cudaOutputPath = GetProjectOutputPath(project, cache) ??
            "cuda/" + NormalizeFileName(project.Model.ProjectName) + ".cu";
        var adapter = CudaAdapterGenerator.Generate(
            project.Compilation,
            method,
            command.Mapping!.Value,
            cudaOutputPath);
        ValidateTranslation(project, adapter, cache);
        await WarnIfCacheUnavailableAsync(cache, before, error).ConfigureAwait(false);
        var plan = CudaScaffoldBuilder.Build(
            project.Model,
            method,
            command.Mapping.Value,
            outputDirectory,
            adapter);
        await WriteWarningsAsync(plan, error).ConfigureAwait(false);
        CudaScaffoldStore.Create(plan);

        await output.WriteLineAsync($"Created CUDA scaffold: {outputDirectory}")
            .ConfigureAwait(false);
        await output.WriteLineAsync($"Project: {plan.Manifest.ProjectFile}").ConfigureAwait(false);
        await output.WriteLineAsync($"Adapter: {plan.Manifest.AdapterFile}").ConfigureAwait(false);
        await output.WriteLineAsync($"CUDA output: {plan.Manifest.CudaOutputPath}")
            .ConfigureAwait(false);
        return 0;
    }

    private static async Task<int> RefreshAsync(
        ToolCommand command,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        var outputDirectory = Path.GetFullPath(command.OutputPath!);
        var cache = CreateCache(command.CacheDirectory);
        var before = cache?.GetStatistics();
        var previous = CudaScaffoldStore.ReadAndVerify(outputDirectory);
        var sourceProject = CudaScaffoldStore.ResolveSourceProject(
            outputDirectory,
            previous);
        using var project = await CudaProjectLoader.LoadAsync(
            sourceProject,
            error,
            cancellationToken).ConfigureAwait(false);
        var method = CudaMethodSelector.Select(project.Compilation, previous.Method);
        var mapping = CudaScaffoldBuilder.ParseMapping(previous.Mapping);
        var adapter = CudaAdapterGenerator.Generate(
            project.Compilation,
            method,
            mapping,
            GetProjectOutputPath(project, cache) ?? previous.CudaOutputPath);
        ValidateTranslation(project, adapter, cache);
        await WarnIfCacheUnavailableAsync(cache, before, error).ConfigureAwait(false);
        var plan = CudaScaffoldBuilder.Build(
            project.Model,
            method,
            mapping,
            outputDirectory,
            adapter);
        await WriteWarningsAsync(plan, error).ConfigureAwait(false);
        CudaScaffoldStore.Refresh(plan, previous);

        await output.WriteLineAsync($"Refreshed CUDA scaffold: {outputDirectory}")
            .ConfigureAwait(false);
        return 0;
    }

    private static async Task<int> TranspileAsync(
        ToolCommand command,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        var outputPath = Path.GetFullPath(command.OutputPath!);
        var cliCache = CreateCache(command.CacheDirectory);
        using var project = await CudaProjectLoader.LoadAsync(
            command.ProjectPath!,
            error,
            cancellationToken).ConfigureAwait(false);
        var cache = cliCache ?? CreateCache(
            CudaProjectTranspilationOptions.ReadCacheDirectory(project.Model),
            project.Model.ProjectDirectory);
        if (!CudaProjectTranspilationOptions.TryCreate(project.Model, cache, out var options, out var configError))
        {
            await error.WriteLineAsync($"CS2CUDA023: {configError}").ConfigureAwait(false);
            return 1;
        }
        var before = cache?.GetStatistics();
        var result = CudaTranspiler.Transpile(project.Compilation, options!);
        await WarnIfCacheUnavailableAsync(cache, before, error).ConfigureAwait(false);
        if (!result.Succeeded)
        {
            foreach (var message in GetErrors(result.Diagnostics))
                await error.WriteLineAsync(message).ConfigureAwait(false);
            return 1;
        }
        var expectedSha256 = Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(result.Source)));
        if (IsOutputUpToDate(outputPath, expectedSha256))
        {
            await output.WriteLineAsync($"CUDA output up to date: {outputPath}").ConfigureAwait(false);
            return 0;
        }
        WriteOutputAtomically(outputPath, result.Source);
        await output.WriteLineAsync($"Generated CUDA source: {outputPath}").ConfigureAwait(false);
        return 0;
    }

    private static bool IsOutputUpToDate(string outputPath, string expectedSha256)
    {
        if (!File.Exists(outputPath))
            return false;
        var existingBytes = File.ReadAllBytes(outputPath);
        var existingHash = Convert.ToHexStringLower(SHA256.HashData(existingBytes));
        return string.Equals(existingHash, expectedSha256, StringComparison.Ordinal);
    }

    private static void WriteOutputAtomically(string outputPath, string source)
    {
        var directory = Path.GetDirectoryName(outputPath);
        if (!string.IsNullOrEmpty(directory))
            Directory.CreateDirectory(directory);
        var temporaryPath = outputPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        try
        {
            File.WriteAllText(temporaryPath, source, new UTF8Encoding(false));
            File.Move(temporaryPath, outputPath, overwrite: true);
        }
        finally
        {
            if (File.Exists(temporaryPath))
                File.Delete(temporaryPath);
        }
    }

    private static async Task WriteWarningsAsync(CudaScaffoldPlan plan, TextWriter error)
    {
        foreach (var warning in plan.Warnings)
            await error.WriteLineAsync($"Warning: {warning}").ConfigureAwait(false);
    }

    // One translation has one output, so the adapter takes the path the project's classes name.
    private static string? GetProjectOutputPath(
        CudaProjectContext project,
        CudaTranspilationCache? cache) =>
        CudaTranspiler.Transpile(
            project.Compilation,
            new CudaTranspilationOptions
            {
                SourceRoot = project.Model.ProjectDirectory,
                TranspileAttributedClassesOnly = true,
                Cache = cache
            }).RequestedOutputPath;

    private static void ValidateTranslation(
        CudaProjectContext project,
        CudaAdapterSource adapter,
        CudaTranspilationCache? cache)
    {
        var result = CudaAdapterGenerator.Transpile(
            project.Compilation,
            adapter,
            project.Model.ProjectDirectory,
            Path.Combine(
                project.Model.ProjectDirectory,
                ".csharp2cuda",
                "CudaAdapter.g.cs"),
            cache);
        if (!result.Succeeded)
        {
            throw new ToolException(
                "CS2CUDA116",
                $"The generated adapter is not GPU-portable: {string.Join(Environment.NewLine, GetErrors(result.Diagnostics))}");
        }
    }

    internal static string[] GetErrors(ImmutableArray<Diagnostic> diagnostics)
    {
        var errors = diagnostics
            .Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)
            .Select(static diagnostic => diagnostic.ToString())
            .ToArray();
        return errors.Length > 0 ? errors : ["The transpiler did not create one CUDA entry point."];
    }

    private static string NormalizeFileName(string value)
    {
        var invalid = Path.GetInvalidFileNameChars();
        var result = new string(value.Select(character =>
            invalid.Contains(character) ? '_' : character).ToArray());
        return string.IsNullOrWhiteSpace(result) ? "CudaScaffold" : result;
    }
}
