using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// A library, a program and a caller who made "unused using" visible all take the one route: the compiler reads once and
// keeps every body. Each test compares with what the compiler itself reports for the same compilation.
public sealed class CompilerReadingCasesTests
{
    private const string Kernel = """
        using System.Text;
        using Supprocom.CSharp2CUDA;

        public static class EntryKernel
        {
            [CudaDevice]
            public static int Twice(int value) => value * 2;

            [CudaDevice]
            public static int Thrice(int value) => Twice(value) + value;
        }
        """;

    private const string EntryPoint = """

        internal static class EntryPoint
        {
            private static void Main()
            {
            }
        }
        """;

    private static CSharpCompilation Create(string source, OutputKind kind, bool unusedUsingVisible = false)
    {
        var references = CudaTestCompiler.CreateCompilation(source).References;
        var tree = CSharpSyntaxTree.ParseText(SourceText.From(source, Encoding.UTF8), new CSharpParseOptions(LanguageVersion.CSharp14), "input.cs");
        var options = new CSharpCompilationOptions(kind, allowUnsafe: true, nullableContextOptions: NullableContextOptions.Enable);
        if (unusedUsingVisible)
            options = options.WithSpecificDiagnosticOptions(new Dictionary<string, ReportDiagnostic>(StringComparer.Ordinal) { ["CS8019"] = ReportDiagnostic.Warn });
        return CSharpCompilation.Create("CompilerReadingCases", [tree], references, options);
    }

    private static int BoundBodies(CSharpCompilation compilation) =>
        Compilation.CudaCompilationAnalysis.Read(compilation).BoundBodies;

    // Without the result cache: a result taken from the cache was not read at all.
    private static CudaTranspilationResult Translate(CSharpCompilation compilation) =>
        CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { Cache = new CudaTranspilationCache(maxMemoryEntries: 0) });

    private static string[] Visible(IEnumerable<Diagnostic> diagnostics) =>
        [.. diagnostics.Where(static d => d.Severity != DiagnosticSeverity.Hidden && !d.Id.StartsWith("CS2CUDA", StringComparison.Ordinal)).Select(static d => d.ToString())];

    [Fact]
    public void ALibraryIsReadOnceAndEveryBodyIsKept()
    {
        var compilation = Create(Kernel, OutputKind.DynamicallyLinkedLibrary);

        var result = Translate(compilation);

        Assert.True(result.Succeeded);
        Assert.Equal(2, BoundBodies(compilation));
    }

    [Fact]
    public void TheReadingGivesTheSameModelForATreeEveryTime()
    {
        var reading = Compilation.CudaCompilationAnalysis.Read(Create(Kernel, OutputKind.DynamicallyLinkedLibrary));
        var tree = reading.Compilation.SyntaxTrees[0];

        Assert.Same(reading.GetSemanticModel(tree), reading.GetSemanticModel(tree));
        Assert.Same(reading.GetSemanticModel(tree), reading.Compilation.GetSemanticModel(tree));
    }

    [Fact]
    public void AProgramWithoutEntryPointReportsWhatTheCompilerReports()
    {
        var compilation = Create(Kernel, OutputKind.ConsoleApplication);

        var result = Translate(compilation);

        Assert.False(result.Succeeded);
        Assert.Equal(Visible(compilation.GetDiagnostics()), Visible(result.Diagnostics));
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS5001", StringComparison.Ordinal));
        Assert.Equal(2, BoundBodies(compilation));
    }

    [Fact]
    public void AProgramWithEntryPointGivesTheCudaOfTheLibraryAndBindsEachBodyOnce()
    {
        var library = Translate(Create(Kernel + EntryPoint, OutputKind.DynamicallyLinkedLibrary));
        var compilation = Create(Kernel + EntryPoint, OutputKind.ConsoleApplication);

        var program = Translate(compilation);

        Assert.True(program.Succeeded);
        Assert.Equal(3, BoundBodies(compilation));
        Assert.Equal(library.Source, program.Source);
        Assert.Equal(Visible(compilation.GetDiagnostics()), Visible(program.Diagnostics));
        Assert.Equal(string.Join('\n', library.Diagnostics), string.Join('\n', program.Diagnostics));
    }

    [Fact]
    public void AVisibleUnusedUsingIsReportedAsTheCompilerReportsItAndTheCudaIsTheSame()
    {
        var quiet = Translate(Create(Kernel, OutputKind.DynamicallyLinkedLibrary));
        var compilation = Create(Kernel, OutputKind.DynamicallyLinkedLibrary, unusedUsingVisible: true);

        var result = Translate(compilation);

        Assert.True(result.Succeeded);
        Assert.Equal(2, BoundBodies(compilation));
        Assert.Equal(quiet.Source, result.Source);
        Assert.Equal(Visible(compilation.GetDiagnostics()), Visible(result.Diagnostics));
        var unusedUsings = result.Diagnostics.Where(static d => string.Equals(d.Id, "CS8019", StringComparison.Ordinal)).ToArray();
        Assert.True(unusedUsings is [_], string.Join('\n', result.Diagnostics));
        var unused = unusedUsings[0];
        Assert.Equal(DiagnosticSeverity.Warning, unused.Severity);
        Assert.Equal(0, unused.Location.GetLineSpan().StartLinePosition.Line);
    }
}
