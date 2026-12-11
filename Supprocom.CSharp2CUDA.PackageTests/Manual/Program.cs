using System.Reflection;
using System.Runtime.Loader;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Supprocom.CSharp2CUDA;
using Supprocom.CSharp2CUDA.PackageTests.Manual;
using Supprocom.CSharp2CUDA.PackageTests.Manual.Inputs;

Require(SingleKernel.Double(4) == 8, "The managed source result is incorrect.");
Require(GeneratedPattern.Matches("cuda"), "The generated managed source is incorrect.");
Require(args.Length == 4, "The package tool assembly paths, evidence path, or version are missing.");
var expectedVersion = args[3];
Require(
    Regex.IsMatch(
        expectedVersion,
        @"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?$",
        RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture,
        TimeSpan.FromSeconds(1)),
    "The expected package version is invalid.");
// The assembly version is the numeric core of the package version; a prerelease label is not part of it.
var expectedAssemblyVersion = $"{expectedVersion.Split('-')[0]}.0";

var inputRoot = Path.Combine(AppContext.BaseDirectory, "Inputs");
var singlePath = Path.Combine(inputRoot, "SingleKernel.cs");
var helperPath = Path.Combine(inputRoot, "MultiHelper.cs");
var kernelPath = Path.Combine(inputRoot, "MultiKernel.cs");

var single = CudaTranspiler.TranspileFile(singlePath);
Require(single.Succeeded, FormatDiagnostics(single.Diagnostics));
Require(
    single.Source.Contains("__device__ int Double(int value)", StringComparison.Ordinal),
    "TranspileFile did not emit the selected function.");

var files = CudaTranspiler.TranspileFiles([helperPath, kernelPath]);
Require(files.Succeeded, FormatDiagnostics(files.Diagnostics));
Require(
    files.Source.Contains("__device__ int AddOne(int value);", StringComparison.Ordinal),
    "TranspileFiles did not emit the selected files.");

var compilation = CreateCompilation([helperPath, kernelPath]);
var compiled = CudaTranspiler.Transpile(compilation);
Require(compiled.Succeeded, FormatDiagnostics(compiled.Diagnostics));
Require(
    compiled.Source.Contains("return AddOne(value);", StringComparison.Ordinal),
    "Transpile(CSharpCompilation) did not emit the selected compilation.");

const string generatorInput = """
    using Supprocom.CSharp2CUDA;

    namespace Supprocom.CSharp2CUDA.PackageTests.Manual.Generated;

    public static class GeneratedCaller
    {
        [CudaDevice]
        public static int Invoke(int value)
        {
            return GeneratedHelper.Increment(value);
        }
    }
    """;
var generatorCompilation = CreateCompilationFromTrees(
    [CSharpSyntaxTree.ParseText(
        generatorInput,
        new CSharpParseOptions(LanguageVersion.CSharp14),
        "GeneratedCaller.cs")],
    "ManualGeneratedCompilation");
GeneratorDriver generatorDriver = CSharpGeneratorDriver.Create(
    [new ManualCudaGenerator().AsSourceGenerator()],
    parseOptions: new CSharpParseOptions(LanguageVersion.CSharp14));
generatorDriver.RunGeneratorsAndUpdateCompilation(
    generatorCompilation,
    out var generatedCompilation,
    out var generatorDiagnostics);
Require(
    !generatorDiagnostics.Any(diagnostic => diagnostic.Severity == DiagnosticSeverity.Error),
    "The manual source generator failed.");
var generated = CudaTranspiler.Transpile((CSharpCompilation)generatedCompilation);
Require(generated.Succeeded, FormatDiagnostics(generated.Diagnostics));
Require(
    generated.Source.Contains("__device__ int Increment(int value)", StringComparison.Ordinal) &&
    generated.Source.Contains("return Increment(value);", StringComparison.Ordinal),
    "Transpile(CSharpCompilation) did not emit the generated dependency.");

var fixtureRoot = Path.Combine(AppContext.BaseDirectory, "Fixtures");
var boundaryPath = Path.Combine(fixtureRoot, "ExternalDispatchBoundary.cs");
var sourceMapPath = Path.Combine(fixtureRoot, "ExternalDispatchSourceMap.json");
var invalidVoidInlineArrayPath = Path.Combine(fixtureRoot, "InvalidVoidInlineArray.cs");
var invalidVoidInlineArray = CudaTranspiler.TranspileFile(invalidVoidInlineArrayPath);
Require(!invalidVoidInlineArray.Succeeded, "The void inline array transpiled successfully.");
Require(
    invalidVoidInlineArray.Source.Length == 0,
    "The rejected void inline array returned CUDA source.");
Require(
    invalidVoidInlineArray.Diagnostics.Count(diagnostic =>
        diagnostic.Severity == DiagnosticSeverity.Error) == 1 &&
    invalidVoidInlineArray.Diagnostics.Single(diagnostic =>
        diagnostic.Severity == DiagnosticSeverity.Error).Id == "CS2CUDA024",
    "The void inline array did not return only CS2CUDA024.");
var boundaryInput = File.ReadAllText(boundaryPath);
var sourceMap = File.ReadAllText(sourceMapPath);
var boundaryInputSha256 = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(boundaryPath)));
var boundary = CudaTranspiler.TranspileFile(boundaryPath);
Require(boundary.Succeeded, FormatDiagnostics(boundary.Diagnostics));

string[] requiredBoundarySource =
[
    "int input_kinds[3];",
    "int operands[3];",
    "int operand_kinds[3];",
    "OperationNode nodes[32];",
    "unsigned long long runtime_invalid_by_operation[7];",
    "struct DispatchSlot",
    "__device__ void external_operation_dispatch(",
    "const DispatchSlot* const* inputs",
    "csharp2cuda_global_timer()",
    "mov.u64 %0, %%globaltimer;",
    "csharp2cuda_volatile_load_i32_bytes(mapped, 12ull)",
    "csharp2cuda_volatile_load_u64_bytes(mapped, 16ull)",
    "csharp2cuda_volatile_store_i32_bytes(mapped, 8ull",
    "csharp2cuda_volatile_store_i32(",
    "csharp2cuda_pointer_add(mapped, 4)",
    "extern \"C\" __global__ void external_dispatch_boundary("
];
foreach (var required in requiredBoundarySource)
{
    Require(
        boundary.Source.Contains(required, StringComparison.Ordinal),
        $"The exact-package boundary does not contain '{required}'.");
}

string[] rejectedBoundaryInput =
[
    "__device__",
    "__global__",
    "asm volatile",
    "#include",
    "Source ="
];
foreach (var rejected in rejectedBoundaryInput)
{
    Require(
        !boundaryInput.Contains(rejected, StringComparison.Ordinal),
        $"The exact-package boundary contains raw CUDA input '{rejected}'.");
}

Require(
    boundary.Source.Split(
        "__device__ void external_operation_dispatch(",
        StringSplitOptions.None).Length - 1 == 1,
    "The external device declaration count is incorrect.");
Require(
    sourceMap.Contains(boundaryInputSha256, StringComparison.Ordinal),
    "The strict source map has a different fixture hash.");

var productAssembly = typeof(CudaTranspiler).Assembly;
Require(
    productAssembly.GetName().Version?.ToString() == expectedAssemblyVersion,
    "The package assembly version is incorrect.");
var repositoryCommit = productAssembly.GetCustomAttributes<AssemblyMetadataAttribute>()
    .Single(attribute => attribute.Key == "RepositoryCommit")
    .Value;
Require(!string.IsNullOrWhiteSpace(repositoryCommit), "The repository commit is missing.");
var informationalVersion = productAssembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
    .InformationalVersion;
Require(
    informationalVersion == $"{expectedVersion}+{repositoryCommit}",
    "The informational version does not match the repository commit.");

var taskAssemblyPath = Path.GetFullPath(args[0]);
Require(File.Exists(taskAssemblyPath), "The build task assembly is missing.");
var taskAssembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(taskAssemblyPath);
Require(
    taskAssembly.GetName().Name == "Supprocom.CSharp2CUDA.Build" &&
    taskAssembly.GetName().Version?.ToString() == expectedAssemblyVersion,
    "The build task assembly identity is incorrect.");
var taskRepositoryCommit = taskAssembly.GetCustomAttributes<AssemblyMetadataAttribute>()
    .Single(attribute => attribute.Key == "RepositoryCommit")
    .Value;
var taskInformationalVersion = taskAssembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
    .InformationalVersion;
Require(
    taskRepositoryCommit == repositoryCommit &&
    taskInformationalVersion == $"{expectedVersion}+{repositoryCommit}",
    "The build task provenance is incorrect.");

var compilerAssemblyPath = Path.GetFullPath(args[1]);
Require(File.Exists(compilerAssemblyPath), "The compiler assembly is missing.");
var compilerAssembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(compilerAssemblyPath);
Require(
    compilerAssembly.GetName().Name == "Supprocom.CSharp2CUDA.Compiler" &&
    compilerAssembly.GetName().Version?.ToString() == expectedAssemblyVersion,
    "The compiler assembly identity is incorrect.");
var compilerRepositoryCommit = compilerAssembly
    .GetCustomAttributes<AssemblyMetadataAttribute>()
    .Single(attribute => attribute.Key == "RepositoryCommit")
    .Value;
var compilerInformationalVersion = compilerAssembly
    .GetCustomAttribute<AssemblyInformationalVersionAttribute>()?
    .InformationalVersion;
Require(
    compilerRepositoryCommit == repositoryCommit &&
    compilerInformationalVersion == $"{expectedVersion}+{repositoryCommit}",
    "The compiler provenance is incorrect.");

var evidenceDirectory = Path.GetFullPath(args[2]);
Directory.CreateDirectory(evidenceDirectory);
File.WriteAllText(
    Path.Combine(evidenceDirectory, "external-dispatch-boundary.generated.cu"),
    boundary.Source);
File.WriteAllText(
    Path.Combine(evidenceDirectory, "external-dispatch-source-map.json"),
    sourceMap);

Console.WriteLine($"candidate-input-sha256={boundaryInputSha256}");
Console.WriteLine("strict-source-map=pass");
Console.WriteLine("raw-cuda-input=absent");
Console.WriteLine("fallback-emitter=absent");
Console.WriteLine("exact-package-boundary=pass");
Console.WriteLine("void-inline-array-rejection=pass");

static CSharpCompilation CreateCompilation(IEnumerable<string> paths)
{
    var parseOptions = new CSharpParseOptions(LanguageVersion.CSharp14);
    var syntaxTrees = paths.Select(path => CSharpSyntaxTree.ParseText(
        File.ReadAllText(path),
        parseOptions,
        path));
    return CreateCompilationFromTrees(syntaxTrees, "ManualCompilation");
}

static CSharpCompilation CreateCompilationFromTrees(
    IEnumerable<SyntaxTree> syntaxTrees,
    string assemblyName)
{
    var references = new Dictionary<string, MetadataReference>(
        StringComparer.OrdinalIgnoreCase);
    if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
    {
        foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
            references[path] = MetadataReference.CreateFromFile(path);
    }

    var productPath = typeof(CudaTranspiler).Assembly.Location;
    references[productPath] = MetadataReference.CreateFromFile(productPath);
    return CSharpCompilation.Create(
        assemblyName,
        syntaxTrees,
        references.Values,
        new CSharpCompilationOptions(
            OutputKind.DynamicallyLinkedLibrary,
            optimizationLevel: OptimizationLevel.Release,
            allowUnsafe: true));
}

static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
    string.Join(Environment.NewLine, diagnostics.Select(diagnostic => diagnostic.ToString()));

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}

internal sealed class ManualCudaGenerator : IIncrementalGenerator
{
    public void Initialize(IncrementalGeneratorInitializationContext context)
    {
        context.RegisterPostInitializationOutput(static output => output.AddSource(
            "GeneratedHelper.g.cs",
            SourceText.From(
                """
                using Supprocom.CSharp2CUDA;

                namespace Supprocom.CSharp2CUDA.PackageTests.Manual.Generated;

                public static class GeneratedHelper
                {
                    [CudaDevice]
                    public static int Increment(int value)
                    {
                        return value + 1;
                    }
                }
                """,
                Encoding.UTF8)));
    }
}
