using System.Collections.Immutable;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

internal static class CudaTestCompiler
{
    private static readonly int DefaultMaxInlineArrayLength =
        new CudaTranspilationOptions().MaxInlineArrayLength;

    private static readonly Lazy<ImmutableArray<MetadataReference>> References =
        new(CreateReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    // A refusal proves nothing about the translator when the body does not compile as C#. xunit cuts off a printed
    // collection, so the message carries every diagnostic, the errors first.
    public static void AssertRefused(CudaTranspilationResult result, string? id = null)
    {
        ArgumentNullException.ThrowIfNull(result);
        var all = string.Join(
            Environment.NewLine,
            result.Diagnostics.OrderByDescending(static item => item.Severity).Select(static item => item.ToString()));
        Assert.False(result.Succeeded, all + Environment.NewLine + result.Source);
        var compiles = !result.Diagnostics.Any(static item =>
            item.Severity == DiagnosticSeverity.Error && !item.Id.StartsWith("CS2CUDA", StringComparison.Ordinal));
        Assert.True(compiles, all);
        var reported = id is null || result.Diagnostics.Any(item => string.Equals(item.Id, id, StringComparison.Ordinal));
        Assert.True(reported, all);
    }

    public static CudaTranspilationResult Transpile(
        string source,
        CudaTranspilationOptions? options = null,
        string path = "input.cs")
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var compilation = CreateCompilation(source, path);

        return CudaTranspiler.Transpile(compilation, WithAttributeSelection(options));
    }

    public static CSharpCompilation CreateCompilation(
        string source,
        string path = "input.cs")
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        var syntaxTree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            path);
        return CSharpCompilation.Create(
            "Supprocom.CSharp2CUDA.Tests.Input",
            [syntaxTree],
            References.Value,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: true,
                nullableContextOptions: NullableContextOptions.Enable));
    }

    public static CSharpCompilation AddSource(
        CSharpCompilation compilation,
        string source,
        string path)
    {
        ArgumentNullException.ThrowIfNull(compilation);
        ArgumentNullException.ThrowIfNull(source);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        return compilation.AddSyntaxTrees(CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            path));
    }

    public static CudaTranspilationResult Transpile(
        CSharpCompilation compilation,
        CudaTranspilationOptions? options = null) =>
        CudaTranspiler.Transpile(compilation, WithAttributeSelection(options));

    private static CudaTranspilationOptions WithAttributeSelection(
        CudaTranspilationOptions? options) => new()
        {
            NewLine = options?.NewLine ?? "\n",
            EmitLineDirectives = options?.EmitLineDirectives ?? true,
            SourceRoot = options?.SourceRoot,
            MaxInlineArrayLength = options?.MaxInlineArrayLength ?? DefaultMaxInlineArrayLength,
            RequireExternalDefinitions = options?.RequireExternalDefinitions ?? false,
            RequireExactMathOptions = options?.RequireExactMathOptions ?? true,
            Specializations = options?.Specializations ?? new Dictionary<string, object>(StringComparer.Ordinal),
            RuntimeParameters = options?.RuntimeParameters ?? [],
            EntryPointNames = options?.EntryPointNames ?? new Dictionary<string, string>(StringComparer.Ordinal),
            TranspileAttributedClassesOnly = true
        };

    private static ImmutableArray<MetadataReference> CreateReferences()
    {
        var references = new Dictionary<string, MetadataReference>(
            StringComparer.OrdinalIgnoreCase);
        if (AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES") is string trustedAssemblies)
        {
            foreach (var path in trustedAssemblies.Split(Path.PathSeparator))
                references[path] = MetadataReference.CreateFromFile(path);
        }

        var assemblyPath = typeof(Cuda).Assembly.Location;
        references[assemblyPath] = MetadataReference.CreateFromFile(assemblyPath);
        return references.Values.ToImmutableArray();
    }
}
