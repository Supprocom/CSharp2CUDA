using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// One error or warning in every kind of place a C# file has. The translator must report exactly what the compiler's own
// whole pass reports for the same compilation, whatever way it lets the compiler read.
public sealed class CompilerReadingPlacesTests
{
    public static TheoryData<string, string> Places => new()
    {
        { "static field initializer", "class A { static int x = Undefined; static int M() => x; }" },
        { "instance field initializer", "class A { int x = Undefined; int M() => x; }" },
        { "property initializer", "class A { int P { get; } = Undefined; }" },
        { "constructor body", "class A { A() { Undefined(); } }" },
        { "constructor initializer", "class B { public B(int x) { } } class A : B { A() : base(Undefined) { } }" },
        { "static constructor", "class A { static A() { Undefined(); } }" },
        { "primary constructor base arguments", "class B(int x) { public int X => x; } class A(int y) : B(Undefined) { public int Y => y; }" },
        { "record base arguments", "record B(int X); record A(int Y) : B(Undefined);" },
        { "record parameter unread", "record R(int X) { public int X { get; } = 0; }" },
        { "class parameter unread", "class C(int x) { }" },
        { "struct parameter unread", "struct S(int x) { }" },
        { "property getter", "class A { int P { get { return Undefined; } } }" },
        { "expression-bodied property", "class A { int P => Undefined; }" },
        { "indexer", "class A { int this[int i] => Undefined; }" },
        { "operator", "class A { public static A operator +(A a, A b) => Undefined; }" },
        { "conversion", "class A { public static implicit operator int(A a) => Undefined; }" },
        { "event accessor", "class A { event System.Action E { add { Undefined(); } remove { } } }" },
        { "destructor", "class A { ~A() { Undefined(); } }" },
        { "nested type method", "class A { class N { void M() { Undefined(); } } }" },
        { "local function", "class A { void M() { void L() { Undefined(); } L(); } }" },
        { "lambda in field initializer", "class A { static System.Func<int> f = () => Undefined; static int M() => f(); }" },
        { "enum member value", "enum E { A = Undefined }" },
        { "attribute argument on a type", "[System.Obsolete(Undefined)] class A { }" },
        { "attribute argument on a method", "class A { [System.Obsolete(Undefined)] void M() { } }" },
        { "attribute argument on a parameter", "class A { void M([System.ComponentModel.DefaultValue(Undefined)] int x) { } }" },
        { "attribute on the assembly", "[assembly: System.Reflection.AssemblyTitle(Undefined)]" },
        { "default parameter value", "class A { void M(int x = Undefined) { } }" },
        { "constant", "class A { const int X = Undefined; }" },
        { "interface default method", "interface I { void M() { Undefined(); } }" },
        { "struct constructor", "struct S { int x; public S(int v) { x = Undefined; } int M() => x; }" },
        { "delegate default value", "delegate void D(int x = Undefined);" },
        { "constraint", "class A<T> where T : Undefined { }" },
        { "base list", "class A : Undefined { }" },
        { "fixed buffer size", "unsafe struct S { public fixed int a[Undefined]; }" },
        { "file-scoped namespace", "namespace N; class A { int M() => Undefined; }" },
        { "extension block", "static class X { extension(int x) { public int Twice() => Undefined; } }" },
        { "top-level statement in a library", "System.Console.WriteLine(Undefined);" },
    };

    public static TheoryData<string, string> WholeViewPlaces => new()
    {
        { "field never used", "class A { private int x; }" },
        { "field assigned but never read", "class A { private int x = 1; }" },
        { "field never assigned", "class A { internal int x; int M() => x; }" },
        { "field never assigned, switched off by a pragma", "#pragma warning disable CS0649\nclass A { internal int x; int M() => x; }" },
        { "event never used", "class A { private event System.Action E; }" },
        { "non-nullable field without a value", "class A { string s; string M() => s; }" },
        { "non-nullable property without a value", "class A { public string P { get; set; } }" },
        { "null into a non-nullable field", "class A { string s = null; string M() => s; }" },
        { "local never used", "class A { void M() { int x; } }" },
        { "unreachable code", "class A { int M() { return 1; return 2; } }" },
        { "async without await", "class A { async System.Threading.Tasks.Task M() { } }" },
        { "obsolete member used in an initializer", "class A { [System.Obsolete] static int Old() => 1; static int x = Old(); static int M() => x; }" },
        { "partial method without a body used", "partial class A { partial void P(); void M() { P(); Undefined(); } }" },
        { "two declarations of one name", "class A { void M() { } void M() { } }" },
        { "unused using", "using System.Text;\nclass A { }" },
        { "duplicate using", "using System;\nusing System;\nclass A { }" },
        { "unused extern alias", "extern alias Missing;\nclass A { }" },
        { "struct field cycle", "struct S { S s; }" },
        { "readonly field assigned in a method", "class A { readonly int x = 1; void M() { x = 2; } }" },
        { "required member not set", "class A { public required int X { get; init; } } class B { A M() => new A(); }" },
        { "switch expression not exhaustive", "class A { int M(int x) => x switch { 1 => 2 }; }" },
        { "nothing with a body", "interface I { void M(); }" },
        { "empty file", "" },
    };

    private static string[] Visible(IEnumerable<Diagnostic> diagnostics) =>
        [.. diagnostics.Where(static d => d.Severity != DiagnosticSeverity.Hidden && !d.Id.StartsWith("CS2CUDA", StringComparison.Ordinal)).Select(static d => d.ToString()).Order(StringComparer.Ordinal)];

    [Theory]
    [MemberData(nameof(Places))]
    [MemberData(nameof(WholeViewPlaces))]
    public void TheReadingReportsWhatTheWholePassReports(string place, string source)
    {
        ArgumentNullException.ThrowIfNull(place);
        ArgumentNullException.ThrowIfNull(source);
        var references = CudaTestCompiler.CreateCompilation("class Probe { }").References;
        // Four more classes with bodies around the place, so that it is not the only thing the compiler reads.
        var isWholePassCase = place is "empty file" or "nothing with a body";
        if (!isWholePassCase)
        {
            var usings = source.StartsWith("using ", StringComparison.Ordinal) || source.StartsWith("extern ", StringComparison.Ordinal) || source.StartsWith("#pragma", StringComparison.Ordinal) || source.StartsWith("namespace N;", StringComparison.Ordinal) || source.StartsWith("[assembly", StringComparison.Ordinal)
                ? source[..(source.LastIndexOf('\n') + 1)]
                : string.Empty;
            if (source.StartsWith("namespace N;", StringComparison.Ordinal) || source.StartsWith("[assembly", StringComparison.Ordinal))
                usings = string.Empty;
            var rest = source[usings.Length..];
            const string Before = "class Before1 { int One() => 1; int Two() => 2; } class Before2 { int One() => 1; int Two() => 2; } ";
            const string After = " class After1 { int One() => 1; int Two() => 2; } class After2 { int One() => 1; int Two() => 2; }";
            source = source.StartsWith("namespace N;", StringComparison.Ordinal) || source.StartsWith("[assembly", StringComparison.Ordinal) || source.StartsWith("System.Console", StringComparison.Ordinal)
                ? source + After
                : usings + Before + rest + After;
        }

        var tree = CSharpSyntaxTree.ParseText(SourceText.From(source, Encoding.UTF8), new CSharpParseOptions(LanguageVersion.CSharp14), "input.cs");
        var compilation = CSharpCompilation.Create(
            "CompilerReadingPlaces",
            [tree],
            references,
            new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, allowUnsafe: true, nullableContextOptions: NullableContextOptions.Enable));
        var whole = Visible(compilation.GetDiagnostics());

        var result = CudaTranspiler.Transpile(compilation, new CudaTranspilationOptions { Cache = new CudaTranspilationCache(maxMemoryEntries: 0) });

        Assert.True(
            whole.AsSpan().SequenceEqual(Visible(result.Diagnostics)),
            $"{place}\nwhole pass:\n  {string.Join("\n  ", whole)}\nthe translator:\n  {string.Join("\n  ", Visible(result.Diagnostics))}");
    }
}
