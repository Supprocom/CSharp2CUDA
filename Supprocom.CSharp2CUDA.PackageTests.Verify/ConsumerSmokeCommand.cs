namespace Supprocom.CSharp2CUDA.PackageTests.Verify;

/// <summary>
/// Builds the ConsumerCudaSmoke fixture against the exact core and Runtime packages and runs it. The fixture
/// transpiles, compiles, loads and launches a kernel and compares the output with the CPU.
/// </summary>
internal static class ConsumerSmokeCommand
{
    public const string Usage =
        "consumer-smoke --package-directory <dir> --run-directory <dir> --package-version <version> "
        + "--cuda <required|auto>";

    private const int UnavailableExitCode = 3;
    private const string Fixture = "ConsumerCudaSmoke";
    private static readonly string[] Required = ["package-directory", "run-directory", "package-version", "cuda"];

    public static async Task<int> RunAsync(string[] args)
    {
        var values = Options.Parse(args, Required, []);
        if (values is null)
            return Program.UsageError(Usage);
        var mode = values["cuda"];
        if (!string.Equals(mode, "required", StringComparison.Ordinal)
            && !string.Equals(mode, "auto", StringComparison.Ordinal))
        {
            return Program.UsageError(Usage);
        }

        var version = values["package-version"];
        var context = await RunContext.CreateAsync(
            "consumer-smoke",
            values["package-directory"],
            values["run-directory"],
            $"Supprocom.CSharp2CUDA.{version}.nupkg",
            "The consumer smoke directory must be outside the source checkout.",
            runInRunRoot: false).ConfigureAwait(false);
        Check.That(
            File.Exists(Path.Combine(context.PackageRoot, $"Supprocom.CSharp2CUDA.Runtime.{version}.nupkg")),
            "consumer-smoke",
            "The Runtime package is missing.");
        await context.WriteNuGetConfigAsync(
            ["Supprocom.CSharp2CUDA", "Supprocom.CSharp2CUDA.*"],
            [
                "Microsoft.*",
                "System.*",
                "Meziantou.Analyzer",
                "Roslynator.Analyzers",
                "NetFabric.Hyperlinq.Analyzer"
            ]).ConfigureAwait(false);

        var assembly = await BuildFixtureAsync(context, version).ConfigureAwait(false);

        var (exitCode, output) = await context.Runner.RunForExitCodeAsync(Fixture + "-run", "dotnet", [assembly])
            .ConfigureAwait(false);
        var line = output.Trim();
        if (exitCode == UnavailableExitCode)
        {
            Check.That(
                !string.Equals(mode, "required", StringComparison.Ordinal),
                Fixture,
                "CUDA is required but is not available. " + line);
            await Console.Out.WriteLineAsync("consumer-smoke skipped (--cuda auto): " + line).ConfigureAwait(false);
            return 0;
        }

        Check.That(exitCode == 0, Fixture, $"The consumer smoke returned {exitCode}. {line}");
        await Console.Out.WriteLineAsync(line).ConfigureAwait(false);
        await Console.Out.WriteLineAsync("consumer-smoke passed.").ConfigureAwait(false);
        return 0;
    }

    private static async Task<string> BuildFixtureAsync(RunContext context, string version)
    {
        var project = Path.Combine(context.RepositoryRoot, "Supprocom.CSharp2CUDA.PackageTests", Fixture, Fixture + ".csproj");
        var caseRoot = Path.Combine(context.RunRoot, Fixture);
        PathGuard.RequireInside(
            caseRoot,
            context.RunRoot,
            Fixture,
            "The consumer smoke path is outside the test output directory.");
        if (Directory.Exists(caseRoot))
            Directory.Delete(caseRoot, recursive: true);
        var baseOutput = PathGuard.WithTrailingSeparator(caseRoot, "bin");
        string[] common =
        [
            "-p:BaseOutputPath=" + baseOutput,
            "-p:BaseIntermediateOutputPath=" + PathGuard.WithTrailingSeparator(caseRoot, "obj"),
            "-p:CSharp2CUDAPackageVersion=" + version
        ];
        await context.Runner.DotNetAsync(Fixture + "-restore", 0, context.RestoreArguments(project, common))
            .ConfigureAwait(false);
        await context.Runner.DotNetAsync(
            Fixture + "-build",
            0,
            ["build", project, "--configuration", "Release", "--no-restore", .. common]).ConfigureAwait(false);
        var assembly = Path.Combine(baseOutput, "Release", "net10.0", Fixture + ".dll");
        Check.That(File.Exists(assembly), Fixture, "The consumer smoke project did not build.");
        return assembly;
    }
}
