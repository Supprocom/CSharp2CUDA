using System.IO.Compression;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Security.Cryptography;
using System.Text;
using System.Text.RegularExpressions;
using System.Xml.Linq;

if (args.Length != 5)
{
    throw new ArgumentException(
        "Specify the package directory, repository directory, commit, branch, and version.", nameof(args));
}

var packageDirectory = Path.GetFullPath(args[0]);
var repositoryDirectory = Path.GetFullPath(args[1]);
var expectedCommit = args[2];
var expectedBranch = args[3];
var expectedVersion = args[4];
Require(
    expectedCommit.Length == 40 && expectedCommit.All(Uri.IsHexDigit),
    "The expected repository commit is invalid.");
Require(
    !string.IsNullOrWhiteSpace(expectedBranch),
    "The expected repository branch is invalid.");
Require(
    Regex.IsMatch(
        expectedVersion,
        @"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)(\.(0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*)?$",
        RegexOptions.CultureInvariant | RegexOptions.ExplicitCapture,
        TimeSpan.FromSeconds(1)),
    "The expected package version is invalid.");

var nupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.{expectedVersion}.nupkg");
var snupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.{expectedVersion}.snupkg");
var toolNupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.Tool.{expectedVersion}.nupkg");
var toolSnupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.Tool.{expectedVersion}.snupkg");
Require(File.Exists(nupkgPath), "The nupkg is missing.");
Require(File.Exists(snupkgPath), "The snupkg is missing.");
Require(File.Exists(toolNupkgPath), "The tool nupkg is missing.");
Require(File.Exists(toolSnupkgPath), "The tool snupkg is missing.");
var runtimeNupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.Runtime.{expectedVersion}.nupkg");
var runtimeSnupkgPath = Path.Combine(
    packageDirectory,
    $"Supprocom.CSharp2CUDA.Runtime.{expectedVersion}.snupkg");
Require(File.Exists(runtimeNupkgPath), "The runtime nupkg is missing.");
Require(File.Exists(runtimeSnupkgPath), "The runtime snupkg is missing.");

using var nupkg = ZipFile.OpenRead(nupkgPath);
using var snupkg = ZipFile.OpenRead(snupkgPath);
using var toolNupkg = ZipFile.OpenRead(toolNupkgPath);
using var toolSnupkg = ZipFile.OpenRead(toolSnupkgPath);
ValidateEntries(nupkg, "nupkg");
ValidateEntries(snupkg, "snupkg");
ValidateEntries(toolNupkg, "tool nupkg");
ValidateEntries(toolSnupkg, "tool snupkg");
using var runtimeNupkg = ZipFile.OpenRead(runtimeNupkgPath);
using var runtimeSnupkg = ZipFile.OpenRead(runtimeSnupkgPath);
ValidateEntries(runtimeNupkg, "runtime nupkg");
ValidateEntries(runtimeSnupkg, "runtime snupkg");
Require(nupkg.Entries.Count == 23, "The nupkg entry count is incorrect.");
Require(snupkg.Entries.Count == 7, "The snupkg entry count is incorrect.");
Require(toolNupkg.Entries.Count == 129, "The tool nupkg entry count is incorrect.");
Require(toolSnupkg.Entries.Count == 8, "The tool snupkg entry count is incorrect.");

RequireEntry(nupkg, "build/Supprocom.CSharp2CUDA.targets");
RequireEntry(nupkg, "build/compiler/Supprocom.CSharp2CUDA.Compiler.dll");
RequireEntry(nupkg, "build/compiler/Supprocom.CSharp2CUDA.Compiler.pdb");
RequireEntry(nupkg, "build/compiler/Supprocom.CSharp2CUDA.dll");
RequireEntry(nupkg, "build/task/Supprocom.CSharp2CUDA.Build.dll");
RequireEntry(nupkg, "build/task/Supprocom.CSharp2CUDA.Build.pdb");
RequireEntry(nupkg, "build/task/Supprocom.CSharp2CUDA.dll");
RequireEntry(nupkg, "build/task/Microsoft.CodeAnalysis.dll");
RequireEntry(nupkg, "build/task/Microsoft.CodeAnalysis.CSharp.dll");
RequireEntry(nupkg, "lib/net10.0/Supprocom.CSharp2CUDA.dll");
RequireEntry(nupkg, "PACKAGE-LICENSE.txt");
RequireEntry(snupkg, "build/compiler/Supprocom.CSharp2CUDA.Compiler.pdb");
RequireEntry(snupkg, "build/task/Supprocom.CSharp2CUDA.Build.pdb");
RequireEntry(snupkg, "lib/net10.0/Supprocom.CSharp2CUDA.pdb");
Require(
    nupkg.Entries.All(entry =>
        !entry.FullName.StartsWith("buildTransitive/", StringComparison.Ordinal)),
    "The package contains a transitive build target.");

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
var nuspecEntry = nupkg.Entries.Single(entry => entry.FullName.EndsWith(".nuspec", StringComparison.Ordinal));
#pragma warning restore HLQ005
var nuspec = XDocument.Parse(
    Encoding.UTF8.GetString(ReadEntry(nuspecEntry)).TrimStart('\uFEFF'));
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
var metadata = nuspec.Root!.Elements().Single().Elements().ToDictionary(
    element => element.Name.LocalName,
    element => element, StringComparer.Ordinal);
#pragma warning restore HLQ005
Require(string.Equals(metadata["id"].Value, "Supprocom.CSharp2CUDA", StringComparison.Ordinal), "The package ID is incorrect.");
Require(string.Equals(metadata["version"].Value, expectedVersion, StringComparison.Ordinal), "The package version is incorrect.");
Require(
string.Equals(metadata["license"].Value, "PACKAGE-LICENSE.txt", StringComparison.Ordinal) &&
string.Equals(metadata["license"].Attribute("type")?.Value, "file", StringComparison.Ordinal),
    "The package license is incorrect.");
var repository = metadata["repository"];
Require(
string.Equals(repository.Attribute("url")?.Value, "https://github.com/Supprocom/CSharp2CUDA", StringComparison.Ordinal),
    "The repository URL is incorrect.");
Require(
string.Equals(repository.Attribute("branch")?.Value, expectedBranch, StringComparison.Ordinal),
    "The repository branch is incorrect.");
Require(
string.Equals(repository.Attribute("commit")?.Value, expectedCommit, StringComparison.Ordinal),
    "The repository commit is incorrect.");
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
var dependency = metadata["dependencies"].Descendants()
    .Single(element => string.Equals(element.Name.LocalName, "dependency", StringComparison.Ordinal));
#pragma warning restore HLQ005
Require(
string.Equals(dependency.Attribute("id")?.Value, "Microsoft.CodeAnalysis.CSharp", StringComparison.Ordinal) &&
string.Equals(dependency.Attribute("version")?.Value, "[5.6.0]", StringComparison.Ordinal),
    "The Roslyn dependency is incorrect.");

CompareEntry(nupkg, "README.md", Path.Combine(repositoryDirectory, "README.md"));
CompareEntry(nupkg, "LICENSE", Path.Combine(repositoryDirectory, "LICENSE"));
CompareEntry(nupkg, "NOTICE", Path.Combine(repositoryDirectory, "NOTICE"));
CompareEntry(
    nupkg,
    "THIRD-PARTY-NOTICES.md",
    Path.Combine(repositoryDirectory, "THIRD-PARTY-NOTICES.md"));
CompareEntry(
    nupkg,
    "docs/getting-started.md",
    Path.Combine(repositoryDirectory, "docs", "getting-started.md"));
CompareEntry(
    nupkg,
    "docs/portable-csharp.md",
    Path.Combine(repositoryDirectory, "docs", "portable-csharp.md"));
CompareEntry(
    nupkg,
    "docs/cuda-interop.md",
    Path.Combine(repositoryDirectory, "docs", "cuda-interop.md"));
CompareEntry(
    nupkg,
    "docs/tool.md",
    Path.Combine(repositoryDirectory, "docs", "tool.md"));

var libraryBytes = ReadEntry(RequireEntry(
    nupkg,
    "lib/net10.0/Supprocom.CSharp2CUDA.dll"));
var taskCoreBytes = ReadEntry(RequireEntry(
    nupkg,
    "build/task/Supprocom.CSharp2CUDA.dll"));
var compilerCoreBytes = ReadEntry(RequireEntry(
    nupkg,
    "build/compiler/Supprocom.CSharp2CUDA.dll"));
Require(
    libraryBytes.AsSpan().SequenceEqual(taskCoreBytes),
    "The build task has a different core assembly.");
Require(
    libraryBytes.AsSpan().SequenceEqual(compilerCoreBytes),
    "The compiler has a different core assembly.");

var taskPdbBytes = ReadEntry(RequireEntry(
    nupkg,
    "build/task/Supprocom.CSharp2CUDA.Build.pdb"));
var symbolTaskPdbBytes = ReadEntry(RequireEntry(
    snupkg,
    "build/task/Supprocom.CSharp2CUDA.Build.pdb"));
Require(
    taskPdbBytes.AsSpan().SequenceEqual(symbolTaskPdbBytes),
    "The task symbol files differ.");
var compilerPdbBytes = ReadEntry(RequireEntry(
    nupkg,
    "build/compiler/Supprocom.CSharp2CUDA.Compiler.pdb"));
var symbolCompilerPdbBytes = ReadEntry(RequireEntry(
    snupkg,
    "build/compiler/Supprocom.CSharp2CUDA.Compiler.pdb"));
Require(
    compilerPdbBytes.AsSpan().SequenceEqual(symbolCompilerPdbBytes),
    "The compiler symbol files differ.");
var symbolCorePdbBytes = ReadEntry(RequireEntry(
    snupkg,
    "lib/net10.0/Supprocom.CSharp2CUDA.pdb"));
ValidatePdb(
    symbolCorePdbBytes,
    "/Supprocom.CSharp2CUDA/CudaTranspiler.cs",
    expectedCommit);
ValidatePdb(
    symbolTaskPdbBytes,
    "/Supprocom.CSharp2CUDA.Build/CudaOutputTask.cs",
    expectedCommit);
ValidatePdb(
    symbolCompilerPdbBytes,
    "/Supprocom.CSharp2CUDA.Compiler/CudaTranspilationAnalyzer.cs",
    expectedCommit);

RequireEntry(toolNupkg, "tools/net10.0/any/DotnetToolSettings.xml");
var toolDllBytes = ReadEntry(RequireEntry(
    toolNupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.Tool.dll"));
var toolCoreBytes = ReadEntry(RequireEntry(
    toolNupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.dll"));
Require(
    toolCoreBytes.AsSpan().SequenceEqual(libraryBytes),
    "The tool package has a different core assembly.");
var toolPdbBytes = ReadEntry(RequireEntry(
    toolNupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.Tool.pdb"));
var symbolToolPdbBytes = ReadEntry(RequireEntry(
    toolSnupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.Tool.pdb"));
Require(
    toolPdbBytes.AsSpan().SequenceEqual(symbolToolPdbBytes),
    "The tool symbol files differ.");
var toolCorePdbBytes = ReadEntry(RequireEntry(
    toolNupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.pdb"));
var symbolToolCorePdbBytes = ReadEntry(RequireEntry(
    toolSnupkg,
    "tools/net10.0/any/Supprocom.CSharp2CUDA.pdb"));
Require(
    toolCorePdbBytes.AsSpan().SequenceEqual(symbolToolCorePdbBytes),
    "The tool core symbol files differ.");
Require(
    toolCorePdbBytes.AsSpan().SequenceEqual(symbolCorePdbBytes),
    "The core package and tool package symbols differ.");
ValidatePdb(
    symbolToolPdbBytes,
    "/Supprocom.CSharp2CUDA.Tool/ToolApplication.cs",
    expectedCommit);
ValidatePdb(
    symbolToolCorePdbBytes,
    "/Supprocom.CSharp2CUDA/CudaTranspiler.cs",
    expectedCommit);

#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
var toolNuspecEntry = toolNupkg.Entries.Single(entry =>
    entry.FullName.EndsWith(".nuspec", StringComparison.Ordinal));
#pragma warning restore HLQ005
var toolNuspec = XDocument.Parse(
    Encoding.UTF8.GetString(ReadEntry(toolNuspecEntry)).TrimStart('\uFEFF'));
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
var toolMetadata = toolNuspec.Root!.Elements().Single().Elements().ToDictionary(
    element => element.Name.LocalName,
    element => element, StringComparer.Ordinal);
#pragma warning restore HLQ005
Require(
string.Equals(toolMetadata["id"].Value, "Supprocom.CSharp2CUDA.Tool", StringComparison.Ordinal),
    "The tool package ID is incorrect.");
Require(
string.Equals(toolMetadata["version"].Value, expectedVersion, StringComparison.Ordinal),
    "The tool package version is incorrect.");
Require(
string.Equals(toolMetadata["license"].Value, "PACKAGE-LICENSE.txt", StringComparison.Ordinal) &&
string.Equals(toolMetadata["license"].Attribute("type")?.Value, "file", StringComparison.Ordinal),
    "The tool package license is incorrect.");
var toolRepository = toolMetadata["repository"];
Require(
string.Equals(toolRepository.Attribute("url")?.Value, "https://github.com/Supprocom/CSharp2CUDA", StringComparison.Ordinal) &&
string.Equals(toolRepository.Attribute("branch")?.Value, expectedBranch, StringComparison.Ordinal) &&
string.Equals(toolRepository.Attribute("commit")?.Value, expectedCommit, StringComparison.Ordinal),
    "The tool repository provenance is incorrect.");
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
Require(
string.Equals(toolMetadata["packageTypes"].Descendants().Single()
        .Attribute("name")?.Value, "DotnetTool", StringComparison.Ordinal),
    "The tool package type is incorrect.");
#pragma warning restore HLQ005
CompareEntry(toolNupkg, "README.md", Path.Combine(repositoryDirectory, "README.md"));
CompareEntry(toolNupkg, "LICENSE", Path.Combine(repositoryDirectory, "LICENSE"));
CompareEntry(toolNupkg, "NOTICE", Path.Combine(repositoryDirectory, "NOTICE"));
CompareEntry(
    toolNupkg,
    "THIRD-PARTY-NOTICES.md",
    Path.Combine(repositoryDirectory, "THIRD-PARTY-NOTICES.md"));
CompareEntry(
    toolNupkg,
    "docs/getting-started.md",
    Path.Combine(repositoryDirectory, "docs", "getting-started.md"));
CompareEntry(
    toolNupkg,
    "docs/portable-csharp.md",
    Path.Combine(repositoryDirectory, "docs", "portable-csharp.md"));
CompareEntry(
    toolNupkg,
    "docs/cuda-interop.md",
    Path.Combine(repositoryDirectory, "docs", "cuda-interop.md"));
CompareEntry(
    toolNupkg,
    "docs/tool.md",
    Path.Combine(repositoryDirectory, "docs", "tool.md"));

Require(runtimeNupkg.Entries.Count == 6, "The runtime nupkg entry count is incorrect.");
Require(runtimeSnupkg.Entries.Count == 5, "The runtime snupkg entry count is incorrect.");
const string RuntimeLibrary = "lib/net10.0/Supprocom.CSharp2CUDA.Runtime.dll";
var runtimeDllBytes = ReadEntry(RequireEntry(runtimeNupkg, RuntimeLibrary));
RequireEntry(runtimeNupkg, "PACKAGE-LICENSE.txt");
var runtimeSymbolBytes = ReadEntry(RequireEntry(
    runtimeSnupkg,
    "lib/net10.0/Supprocom.CSharp2CUDA.Runtime.pdb"));
ValidatePdb(
    runtimeSymbolBytes,
    "/Supprocom.CSharp2CUDA.Runtime/CudaCompiler.cs",
    expectedCommit);
string[] nvidiaNames = ["NVRTC", "CUDA", "CUDART", "LIBCUDA"];
foreach (var entry in runtimeNupkg.Entries)
{
    var lower = entry.FullName.ToUpperInvariant();
    var native = lower.StartsWith("NATIVE/", StringComparison.Ordinal)
        || lower.StartsWith("RUNTIMES/", StringComparison.Ordinal);
    Require(
        !(native && nvidiaNames.Any(name => lower.Contains(name, StringComparison.Ordinal))),
        "The runtime package contains an NVIDIA file.");
    var isLibrary = lower.EndsWith(".SO", StringComparison.Ordinal)
        || lower.EndsWith(".DLL", StringComparison.Ordinal)
        || lower.Contains(".SO.", StringComparison.Ordinal);
    Require(
        !isLibrary || string.Equals(entry.FullName, RuntimeLibrary, StringComparison.Ordinal),
        "The runtime package contains a native or extra library.");
}
var runtimeNuspec = XDocument.Parse(
    Encoding.UTF8.GetString(ReadEntry(ExactlyOne(
        runtimeNupkg.Entries.Where(entry => entry.FullName.EndsWith(".nuspec", StringComparison.Ordinal)),
        "The runtime nuspec"))).TrimStart('\uFEFF'));
var runtimeMetadata = ExactlyOne(runtimeNuspec.Root!.Elements(), "The runtime nuspec package element").Elements()
    .ToDictionary(element => element.Name.LocalName, element => element, StringComparer.Ordinal);
Require(
string.Equals(runtimeMetadata["id"].Value, "Supprocom.CSharp2CUDA.Runtime", StringComparison.Ordinal),
    "The runtime package ID is incorrect.");
Require(
string.Equals(runtimeMetadata["version"].Value, expectedVersion, StringComparison.Ordinal),
    "The runtime package version is incorrect.");
Require(
string.Equals(runtimeMetadata["license"].Value, "PACKAGE-LICENSE.txt", StringComparison.Ordinal) &&
string.Equals(runtimeMetadata["license"].Attribute("type")?.Value, "file", StringComparison.Ordinal),
    "The runtime package license is incorrect.");
var runtimeRepository = runtimeMetadata["repository"];
Require(
string.Equals(runtimeRepository.Attribute("url")?.Value, "https://github.com/Supprocom/CSharp2CUDA", StringComparison.Ordinal) &&
string.Equals(runtimeRepository.Attribute("branch")?.Value, expectedBranch, StringComparison.Ordinal) &&
string.Equals(runtimeRepository.Attribute("commit")?.Value, expectedCommit, StringComparison.Ordinal),
    "The runtime repository provenance is incorrect.");
var runtimeDependency = ExactlyOne(
    runtimeMetadata["dependencies"].Descendants()
        .Where(element => string.Equals(element.Name.LocalName, "dependency", StringComparison.Ordinal)),
    "The runtime dependency");
Require(
string.Equals(runtimeDependency.Attribute("id")?.Value, "Supprocom.CSharp2CUDA", StringComparison.Ordinal) &&
string.Equals(runtimeDependency.Attribute("version")?.Value, expectedVersion, StringComparison.Ordinal),
    "The runtime dependency on the core package is incorrect.");

Console.WriteLine($"RuntimeNupkgSha256={HashFile(runtimeNupkgPath)}");
Console.WriteLine($"RuntimeSnupkgSha256={HashFile(runtimeSnupkgPath)}");
Console.WriteLine($"RuntimeDllSha256={HashBytes(runtimeDllBytes)}");
Console.WriteLine($"NupkgSha256={HashFile(nupkgPath)}");
Console.WriteLine($"SnupkgSha256={HashFile(snupkgPath)}");
Console.WriteLine($"CoreDllSha256={HashBytes(libraryBytes)}");
Console.WriteLine($"ToolNupkgSha256={HashFile(toolNupkgPath)}");
Console.WriteLine($"ToolSnupkgSha256={HashFile(toolSnupkgPath)}");
Console.WriteLine($"ToolDllSha256={HashBytes(toolDllBytes)}");
Console.WriteLine($"NupkgEntryCount={nupkg.Entries.Count}");
Console.WriteLine($"SnupkgEntryCount={snupkg.Entries.Count}");
Console.WriteLine($"ToolNupkgEntryCount={toolNupkg.Entries.Count}");
Console.WriteLine($"ToolSnupkgEntryCount={toolSnupkg.Entries.Count}");
ReportMachineResult("ArchiveSafety=passed");
ReportMachineResult("PackedDocumentation=matched");
ReportMachineResult("SourceLink=matched");

static void ReportMachineResult(string value) => Console.WriteLine(value);

static void ValidateEntries(ZipArchive archive, string name)
{
    var names = new HashSet<string>(StringComparer.Ordinal);
    foreach (var entry in archive.Entries)
    {
        Require(names.Add(entry.FullName), $"The {name} contains a duplicate path.");
        Require(!Path.IsPathRooted(entry.FullName), $"The {name} contains a rooted path.");
        Require(!entry.FullName.Contains('\\', StringComparison.Ordinal), $"The {name} contains a backslash path.");
        Require(
            !entry.FullName.Split('/').Any(segment => string.Equals(segment, "..", StringComparison.Ordinal)),
            $"The {name} contains a parent path.");
    }
}

static ZipArchiveEntry RequireEntry(ZipArchive archive, string name) =>
    archive.GetEntry(name) ??
    throw new InvalidOperationException($"Package entry '{name}' is missing.");

static void CompareEntry(ZipArchive archive, string entryName, string sourcePath)
{
    Require(
        ReadEntry(RequireEntry(archive, entryName)).AsSpan()
            .SequenceEqual(File.ReadAllBytes(sourcePath)),
        $"Package entry '{entryName}' differs from its source file.");
}

static void ValidatePdb(byte[] bytes, string sourceSuffix, string expectedCommit)
{
    Require(
string.Equals(Encoding.ASCII.GetString(bytes, 0, 4), "BSJB", StringComparison.Ordinal),
        "A portable PDB header is invalid.");
    using var stream = new MemoryStream(bytes, writable: false);
    using var provider = MetadataReaderProvider.FromPortablePdbStream(stream);
    var reader = provider.GetMetadataReader();
    var documents = reader.Documents
        .Select(handle => reader.GetString(reader.GetDocument(handle).Name))
        .ToArray();
    Require(
        documents.Any(document => document.EndsWith(sourceSuffix, StringComparison.Ordinal)),
        $"The PDB does not contain '{sourceSuffix}'.");

    var sourceLinkKind = new Guid("CC110556-A091-4D38-9FEC-25AB9A351A6A");
    string? sourceLink = null;
    foreach (var handle in reader.GetCustomDebugInformation(MetadataTokens.EntityHandle(1)))
    {
        var information = reader.GetCustomDebugInformation(handle);
        if (reader.GetGuid(information.Kind) == sourceLinkKind)
            sourceLink = Encoding.UTF8.GetString(reader.GetBlobBytes(information.Value));
    }

    if (sourceLink is null)
        throw new InvalidOperationException("Source Link is missing.");
    Require(
        sourceLink.Contains(expectedCommit, StringComparison.Ordinal),
        "Source Link has a different repository commit.");
}

static byte[] ReadEntry(ZipArchiveEntry entry)
{
    using var stream = entry.Open();
    using var memory = new MemoryStream();
    stream.CopyTo(memory);
    return memory.ToArray();
}

static string HashFile(string path)
{
    using var stream = File.OpenRead(path);
    return Convert.ToHexString(SHA256.HashData(stream));
}

static string HashBytes(byte[] bytes) => Convert.ToHexString(SHA256.HashData(bytes));

static T ExactlyOne<T>(IEnumerable<T> items, string what)
{
    var all = items.ToArray();
    Require(all.Length == 1, $"{what} must occur exactly once.");
    return all[0];
}

static void Require(bool condition, string message)
{
    if (!condition)
        throw new InvalidOperationException(message);
}
