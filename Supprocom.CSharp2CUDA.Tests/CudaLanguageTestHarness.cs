using System.Collections.Immutable;
using System.Reflection;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

internal static class CudaLanguageTestHarness
{
    public const string Pairs = "CudaLanguageTests";

    private static readonly Lazy<ImmutableArray<MetadataReference>> References =
        new(CreateReferences, LazyThreadSafetyMode.ExecutionAndPublication);

    public static void AssertProven(string caseName, int a, int b, long expected, string body)
    {
        var source = WrapModule(body);
        var compilation = CreateSafeCompilation("lang_" + caseName, source);
        var actual = InvokeRun(compilation, a, b);
        Assert.Equal(expected, actual);

        var result = CudaTestCompiler.Transpile(compilation);
        CudaTranslationPairs.AssertPair(Pairs, caseName, body, result);
    }

    public static void AssertSourceFormEqual(string withFormSource, string plainSource)
    {
        var withCompilation = CreateSafeCompilation("form_with", withFormSource);
        var plainCompilation = CreateSafeCompilation("form_plain", plainSource);
        AssertCompiles(withCompilation);
        AssertCompiles(plainCompilation);

        var withResult = CudaTestCompiler.Transpile(withCompilation, new CudaTranspilationOptions { EmitLineDirectives = false });
        var plainResult = CudaTestCompiler.Transpile(plainCompilation, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.True(withResult.Succeeded, string.Join(Environment.NewLine, withResult.Diagnostics));
        Assert.True(plainResult.Succeeded, string.Join(Environment.NewLine, plainResult.Diagnostics));
        Assert.Equal(plainResult.Source, withResult.Source);
    }

    public static void AssertSourceFormValueAndPair(string caseName, object?[] args, long expected, string body)
    {
        var source = WrapModule(body);
        var compilation = CreateSafeCompilation("form_" + caseName, source);
        var actual = InvokeRun(compilation, args);
        Assert.Equal(expected, actual);

        var result = CudaTestCompiler.Transpile(compilation);
        CudaTranslationPairs.AssertPair(Pairs, caseName, body, result);
    }

    public static string WrapModule(string body) =>
        "using Supprocom.CSharp2CUDA;\n[TranspileToCUDA]\ninternal static class M\n{\n" + body + "\n}\n";

    private static CSharpCompilation CreateSafeCompilation(string name, string source)
    {
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            "input.cs");
        return CSharpCompilation.Create(
            name,
            [tree],
            References.Value,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: false,
                nullableContextOptions: NullableContextOptions.Enable));
    }

    private static void AssertCompiles(CSharpCompilation compilation)
    {
        var errors = compilation.GetDiagnostics()
            .Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)
            .ToArray();
        Assert.True(errors.Length == 0, string.Join(Environment.NewLine, errors.Select(static item => item.ToString())));
    }

    private static long InvokeRun(CSharpCompilation compilation, params object?[] args)
    {
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(
            emit.Success,
            string.Join(Environment.NewLine, emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        var assembly = Assembly.Load(stream.ToArray());
        var method = assembly.GetType("M")!.GetMethod("Run", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Static)!;
        var value = method.Invoke(null, args)!;
        return Convert.ToInt64(value, System.Globalization.CultureInfo.InvariantCulture);
    }

    private static ImmutableArray<MetadataReference> CreateReferences()
    {
        var paths = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Append(typeof(CudaTranspiler).Assembly.Location)
            .Distinct(StringComparer.Ordinal);
        return [.. paths.Select(static path => (MetadataReference)MetadataReference.CreateFromFile(path))];
    }
}
