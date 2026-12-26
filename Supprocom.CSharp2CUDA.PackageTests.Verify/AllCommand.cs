namespace Supprocom.CSharp2CUDA.PackageTests.Verify;

internal static class AllCommand
{
    public const string Usage =
        "all --package-directory <dir> --run-directory <dir> --package-version <version> "
        + "[--expected-commit <sha>] [--expected-branch <name>]";

    private static readonly string[] Required = ["package-directory", "run-directory", "package-version"];
    private static readonly string[] OptionalNames = ["expected-commit", "expected-branch"];

    public static async Task<int> RunAsync(string[] args)
    {
        var values = Options.Parse(args, Required, OptionalNames);
        if (values is null)
            return Program.UsageError(Usage);
        var packageDirectory = values["package-directory"];
        var runDirectory = values["run-directory"];
        var version = values["package-version"];
        var packageArgs = new List<string>
        {
            "package",
            "--package-directory",
            packageDirectory,
            "--run-directory",
            runDirectory,
            "--package-version",
            version
        };
        if (Options.Optional(values, "expected-commit") is { } commit)
        {
            packageArgs.Add("--expected-commit");
            packageArgs.Add(commit);
        }
        if (Options.Optional(values, "expected-branch") is { } branch)
        {
            packageArgs.Add("--expected-branch");
            packageArgs.Add(branch);
        }

        string[] toolArgs =
        [
            "tool",
            "--package-directory",
            packageDirectory,
            "--run-directory",
            runDirectory,
            "--package-version",
            version
        ];
        string[] sourceSuiteArgs =
        [
            "source-suite",
            "--package-directory",
            packageDirectory,
            "--run-directory",
            runDirectory,
            "--package-version",
            version,
            "--results-directory",
            Path.Combine(Path.GetFullPath(runDirectory), "package-source-tests", "trx")
        ];

        var codes = await Task.WhenAll(
            PackageCommand.RunAsync([.. packageArgs]),
            ToolCommand.RunAsync(toolArgs),
            SourceSuiteCommand.RunAsync(sourceSuiteArgs)).ConfigureAwait(false);
        return codes.All(static code => code == 0) ? 0 : 1;
    }
}
