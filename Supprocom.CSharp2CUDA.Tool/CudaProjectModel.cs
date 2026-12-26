using System.Collections.Immutable;
using System.Diagnostics;
using System.Reflection;
using System.Xml.Linq;
using Microsoft.Build.Evaluation;
using Microsoft.Build.Locator;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.MSBuild;

namespace Supprocom.CSharp2CUDA.Tool;

internal sealed record CudaProjectModel(
    string ProjectPath,
    string ProjectDirectory,
    string ProjectName,
    bool IsSdkStyle,
    string TargetFramework,
    string TargetFrameworks,
    string OutputType,
    string Nullable,
    string ImplicitUsings,
    string LangVersion,
    string DefineConstants,
    string CheckForOverflowUnderflow,
    string Optimize,
    string TranspileToCuda,
    string TranspileToCudaOutputPath,
    ImmutableArray<string> SourceFiles,
    ImmutableArray<CudaProjectItem> PackageReferences,
    ImmutableArray<CudaProjectItem> ProjectReferences,
    ImmutableArray<CudaProjectItem> AdditionalFiles,
    ImmutableArray<CudaProjectItem> AnalyzerFiles,
    ImmutableArray<string> LeftOut,
    ImmutableDictionary<string, string> TranspilerProperties)
{
    private static readonly string[] TranspilerPropertyNames =
    [
        "SupprocomCSharp2CUDANewLine",
        "SupprocomCSharp2CUDAEmitLineDirectives",
        "SupprocomCSharp2CUDAMaxInlineArrayLength",
        "SupprocomCSharp2CUDARequireExternalDefinitions",
        "SupprocomCSharp2CUDARequireExactMathOptions",
        "SupprocomCSharp2CUDARuntimeParameters",
        "SupprocomCSharp2CUDASpecializations",
        "SupprocomCSharp2CUDAEntryPointNames",
        "SupprocomCSharp2CUDACacheDirectory"
    ];

    public static CudaProjectModel Load(string projectPath)
    {
        var projectDirectory = Path.GetDirectoryName(projectPath)!;
        var document = XDocument.Load(projectPath, LoadOptions.None);
        var root = document.Root;
        var isSdkStyle = root?.Attribute("Sdk") is not null ||
            root?.Elements().Any(static element => string.Equals(element.Name.LocalName, "Sdk", StringComparison.Ordinal)) == true;

        var globalProperties = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["Configuration"] = "Release"
        };
        var collection = new ProjectCollection(globalProperties);
        try
        {
            var project = collection.LoadProject(projectPath);
            var intermediateRoot = GetFullDirectory(
                projectDirectory,
                FirstNonempty(project.GetPropertyValue("BaseIntermediateOutputPath"), "obj"));
            var leftOut = new List<string>();
            var sourceFiles = GetSourceFiles(project, projectDirectory, intermediateRoot, leftOut);
            var analyzerFiles = GetProjectAnalyzers(project, projectPath, projectDirectory, intermediateRoot, leftOut);
            leftOut.AddRange(DescribeUncopiedItems(project));
            leftOut.AddRange(DescribeUncopiedProperties(project));

            return new CudaProjectModel(
                projectPath,
                projectDirectory,
                Path.GetFileNameWithoutExtension(projectPath),
                isSdkStyle,
                project.GetPropertyValue("TargetFramework"),
                project.GetPropertyValue("TargetFrameworks"),
                project.GetPropertyValue("OutputType"),
                project.GetPropertyValue("Nullable"),
                project.GetPropertyValue("ImplicitUsings"),
                project.GetPropertyValue("LangVersion"),
                project.GetPropertyValue("DefineConstants"),
                project.GetPropertyValue("CheckForOverflowUnderflow"),
                project.GetPropertyValue("Optimize"),
                project.GetPropertyValue("TranspileToCUDA"),
                project.GetPropertyValue("TranspileToCUDAOutputPath"),
                sourceFiles,
                GetItems(project, "PackageReference", projectDirectory),
                GetItems(project, "ProjectReference", projectDirectory),
                GetItems(project, "AdditionalFiles", projectDirectory),
                analyzerFiles,
                leftOut.ToImmutableArray(),
                ReadTranspilerProperties(project));
        }
        finally
        {
            collection.UnloadAllProjects();
            collection.Dispose();
        }
    }

    // Files below the intermediate directory need no line: the build creates them again.
    // A Compile item without a file has refused the project in CudaProjectLoader.
    private static ImmutableArray<string> GetSourceFiles(
        Microsoft.Build.Evaluation.Project project,
        string projectDirectory,
        string intermediateRoot,
        List<string> leftOut)
    {
        var sources = project.GetItems("Compile")
            .Select(item => (
                FullPath: GetItemFullPath(item, projectDirectory),
                Marked: GetBooleanMetadata(item, "AutoGen") ||
                    GetBooleanMetadata(item, "DesignTime") ||
                    GetBooleanMetadata(item, "Generated")))
            .Where(item => item.FullPath is not null &&
                File.Exists(item.FullPath) &&
                !IsBelow(item.FullPath, intermediateRoot))
            .ToLookup(static item => item.Marked, static item => item.FullPath!);
        leftOut.AddRange(sources[true].Distinct(PathComparer).Select(static path =>
            $"Source file '{path}' is not in the scaffold: it is marked AutoGen, DesignTime or Generated."));
        return sources[false]
            .Distinct(PathComparer)
            .OrderBy(static path => path, PathComparer)
            .ToImmutableArray();
    }

    // The scaffold has no place for these items. Those of the SDK and of packages come back with them.
    private static IEnumerable<string> DescribeUncopiedItems(Microsoft.Build.Evaluation.Project project)
    {
        var providers = new[]
            {
                project.GetPropertyValue("MSBuildExtensionsPath"),
                project.GetPropertyValue("NuGetPackageRoot")
            }
            .Where(static path => !string.IsNullOrWhiteSpace(path))
            .Select(Path.GetFullPath)
            .ToArray();
        string[] itemTypes = ["FrameworkReference", "Reference", "Using"];
        return itemTypes.SelectMany(itemType => project.GetItems(itemType)
            .Where(item => !GetBooleanMetadata(item, "IsImplicitlyDefined") &&
                !providers.Any(root => IsBelow(item.Xml.ContainingProject.FullPath, root)))
            .Select(item => $"{itemType} '{item.EvaluatedInclude}' is not in the scaffold: " +
                "the scaffold copies only package and project references, additional files and analyzers."));
    }

    private static IEnumerable<string> DescribeUncopiedProperties(Microsoft.Build.Evaluation.Project project)
    {
        if (!bool.TryParse(project.GetPropertyValue("TranspileToCUDA"), out var entireProject) || !entireProject)
            yield break;
        yield return "The property TranspileToCUDA is not copied: " +
            "the scaffold translates only classes with [TranspileToCUDA].";
        if (!string.IsNullOrWhiteSpace(project.GetPropertyValue("TranspileToCUDAOutputPath")))
        {
            yield return "The property TranspileToCUDAOutputPath is not copied: " +
                "the output path of the scaffold is in its adapter.";
        }
    }

    private static ImmutableArray<CudaProjectItem> GetProjectAnalyzers(
        Microsoft.Build.Evaluation.Project project,
        string projectPath,
        string projectDirectory,
        string intermediateRoot,
        List<string> leftOut)
    {
        var analyzers = project.GetItems("Analyzer").ToLookup(item => string.Equals(
            item.Xml.ContainingProject.FullPath,
            projectPath,
            StringComparison.OrdinalIgnoreCase));
        // The SDK marks the analyzers it adds, and adds them to the scaffold again.
        leftOut.AddRange(analyzers[false]
            .Where(static item => !GetBooleanMetadata(item, "IsImplicitlyDefined"))
            .Select(item => GetItemFullPath(item, projectDirectory))
            .Where(path => path is not null && !IsBelow(path, intermediateRoot))
            .Select(static path =>
                $"Analyzer '{path}' is not in the scaffold: it comes from an imported file, and only analyzers named in the project file are copied."));
        return ToProjectItems(analyzers[true], projectDirectory);
    }

    private static ImmutableArray<CudaProjectItem> GetItems(
        Microsoft.Build.Evaluation.Project project,
        string itemType,
        string projectDirectory) => ToProjectItems(project.GetItems(itemType), projectDirectory);

    private static ImmutableArray<CudaProjectItem> ToProjectItems(
        IEnumerable<ProjectItem> items,
        string projectDirectory) => items
        .Select(item => new CudaProjectItem(
            item.EvaluatedInclude,
            GetItemFullPath(item, projectDirectory),
            item.Metadata
                .Where(static metadata => !string.IsNullOrWhiteSpace(metadata.EvaluatedValue))
                .ToImmutableDictionary(
                    static metadata => metadata.Name,
                    static metadata => metadata.EvaluatedValue,
                    StringComparer.OrdinalIgnoreCase),
            GetOwnMetadataNames(item)))
        .OrderBy(static item => item.Include, StringComparer.OrdinalIgnoreCase)
        .ToImmutableArray();

    // DirectMetadata leaves out what item definitions give every item of a type.
    private static ImmutableArray<string> GetOwnMetadataNames(ProjectItem item) =>
        GetBooleanMetadata(item, "IsImplicitlyDefined")
            ? []
            : item.DirectMetadata
                .Where(static metadata => !string.IsNullOrWhiteSpace(metadata.EvaluatedValue))
                .Select(static metadata => metadata.Name)
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToImmutableArray();

    private static string? GetItemFullPath(ProjectItem item, string projectDirectory)
    {
        var fullPath = item.GetMetadataValue("FullPath");
        if (!string.IsNullOrWhiteSpace(fullPath))
            return Path.GetFullPath(fullPath);
        if (string.IsNullOrWhiteSpace(item.EvaluatedInclude))
            return null;
        return Path.GetFullPath(Path.Combine(projectDirectory, item.EvaluatedInclude));
    }

    private static bool GetBooleanMetadata(ProjectItem item, string name) =>
        bool.TryParse(item.GetMetadataValue(name), out var value) && value;

    private static string GetFullDirectory(string projectDirectory, string path) =>
        Path.GetFullPath(Path.IsPathFullyQualified(path)
            ? path
            : Path.Combine(projectDirectory, path));

    private static bool IsBelow(string path, string root)
    {
        var relative = Path.GetRelativePath(root, path);
        return !string.Equals(relative, "..", StringComparison.Ordinal) &&
            !relative.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal) &&
            !Path.IsPathFullyQualified(relative);
    }

    private static string FirstNonempty(string value, string fallback) =>
        string.IsNullOrWhiteSpace(value) ? fallback : value;

    private static ImmutableDictionary<string, string> ReadTranspilerProperties(
        Microsoft.Build.Evaluation.Project project)
    {
        var builder = ImmutableDictionary.CreateBuilder<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (var name in TranspilerPropertyNames)
        {
            var value = project.GetPropertyValue(name);
            if (!string.IsNullOrWhiteSpace(value))
                builder[name] = value;
        }
        return builder.ToImmutable();
    }

    private static StringComparer PathComparer => OperatingSystem.IsWindows()
        ? StringComparer.OrdinalIgnoreCase
        : StringComparer.Ordinal;
}
