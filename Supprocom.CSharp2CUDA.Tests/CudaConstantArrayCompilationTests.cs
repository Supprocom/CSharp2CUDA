using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// A [CudaConstant] array is followed through all source of the compilation, not only through its own class.
public sealed class CudaConstantArrayCompilationTests
{
    [Theory]
    [InlineData("static class Setup { public static void Init() => Tables.T[0] = 5; }")]
    [InlineData("internal static class Outer { public static class Inner { public static void Init() => Tables.T[0] = 5; } }")]
    [InlineData("class Setup<TItem> { public static void Init() => Tables.T.AsSpan().Fill(5); }")]
    [InlineData("static class Setup { static Setup() { Tables.T[0] = 5; } }")]
    [InlineData("static class Setup { public static void Init() => Writer.Set(Tables.T); } static class Writer { public static void Set(int[] t) => t[0] = 5; }")]
    [InlineData("static class Setup { public static void Init() => Writer.Set(Tables.T); } static class Writer { public static void Set(int[] t) => Last.Set(t); } static class Last { public static void Set(System.Span<int> t) => t[0] = 5; }")]
    [InlineData("static class Setup { public static void Init() => Holder.First() = 5; } static class Holder { public static ref int First() => ref Tables.T[0]; }")]
    [InlineData("static class Setup { public static void Init() => Holder.All[0] = 5; } static class Holder { public static int[] All => Tables.T; }")]
    [InlineData("static class Setup { public static void Init() => Holder.All[0] = 5; } static class Holder { public static readonly int[] All = Tables.T; }")]
    [InlineData("static class Setup { public static void Init() => Holder.All[0] = 5; } static class Holder { public static int[] All { get; } = Tables.T; }")]
    [InlineData("static class Setup { public static void Init() => Tables.T.Set(); } static class Writer { public static void Set(this int[] t) => t[0] = 5; }")]
    [InlineData("static class Setup { public static void Init() => Writer.Set(1, Tables.T); } static class Writer { public static void Set(int i, params int[][] all) => all[0][0] = i; }")]
    [InlineData("static class Setup { public static void Init() => Writer.Set(Tables.T); } static class Writer { public static void Set(System.Collections.Generic.IEnumerable<int> t) => ((int[])t)[0] = 5; }")]
    [InlineData("static class Setup { public static void Init() { var (a, b) = (1, 2); Writer.Keep.Items = Tables.T; Writer.Keep.Items[a] = b; } } class Writer { public static readonly Writer Keep = new(); public int[] Items; }")]
    [InlineData("static class Setup { public static void Init() { using var held = new Held(); held.Set(); } } sealed class Held(int[] t) : System.IDisposable { public Held() : this(Tables.T) { } public void Set() => t[0] = 5; public void Dispose() { } }")]
    [InlineData("partial class Held(int[] t) { public static Held Make() => new(Tables.T); } partial class Held { public void Set() => t[0] = 5; }")]
    public void TranspileRefusesAWriteFromAnotherClass(string other)
    {
        AssertRefused(Transpile(Module() + other));
        AssertRefused(Transpile(Module(), other));
    }

    // Public names that hand the array out, and calls whose target the source does not fix, stay refused.
    [Theory]
    [InlineData("public static class Holder { public static int[] All => Tables.T; }")]
    [InlineData("public static class Holder { public static int[] All() => Tables.T; }")]
    [InlineData("public static class Holder { public static readonly int[] All = Tables.T; }")]
    [InlineData("public static class Holder { public static ref int First() => ref Tables.T[0]; }")]
    [InlineData("[assembly: System.Runtime.CompilerServices.InternalsVisibleTo(\"Friend\")] static class Holder { public static int[] All => Tables.T; }")]
    [InlineData("abstract class Writer { public abstract void Set(int[] t); public static void Run(Writer w) => w.Set(Tables.T); }")]
    [InlineData("class Writer { public virtual void Set(int[] t) { } public static void Run(Writer w) => w.Set(Tables.T); }")]
    [InlineData("class Holder { internal int[] Select(System.Func<int, int> f) => Tables.T; public static void Run() { var t = from x in new Holder() select x; t[0] = 5; } }")]
    public void TranspileRefusesAConstantArrayThatLeavesWhatCanBeFollowed(string other)
    {
        ArgumentNullException.ThrowIfNull(other);
        AssertRefused(Transpile(Module(), other.StartsWith('[') ? other : "using System.Linq; " + other));
    }

    [Theory]
    [InlineData("static class Reader { public static int Sum(int[] t) => t[0] + t.Length; public static int Run() => Sum(Tables.T); }")]
    [InlineData("static class Setup { public static int Run() => Reader.Sum(Tables.T); } static class Reader { public static int Sum(int[] t) => Last.At(t, 1); } static class Last { public static int At(int[] t, int i) => t[i]; }")]
    [InlineData("static class Reader { public static int At(System.Span<int> t) => t[0]; public static int Run() => At(Tables.T) + At(Tables.T.AsSpan(1)); }")]
    [InlineData("static class Reader { public static int At(int i, params int[][] all) => all[i][0]; public static int Run() => At(0, new[] { 1 }) + Tables.T[0]; }")]
    [InlineData("static class Reader { public static int Total(this int[] t) => t[0]; public static int Run() => Tables.T.Total(); }")]
    [InlineData("static class Reader { public static T Same<T>(T t) => t; public static int Run() => Same(Tables.T)[0]; }")]
    [InlineData("static class Holder { public static int[] All => Tables.T; public static int[] Get() => Tables.T; public static readonly int[] Field = Tables.T; public static int[] Auto { get; } = Tables.T; public static int Run() => All[0] + Get()[1] + Field[2] + Auto[3]; }")]
    [InlineData("static class Holder { public static ref int First() => ref Tables.T[0]; public static int Run() => First() + 1; }")]
    [InlineData("public static class Reader { public static int Run() => Sum(Tables.T); public static int Sum(int[] t) => t[0]; }")]
    public void TranspileAcceptsAnotherClassThatOnlyReads(string other)
    {
        var expected = Transpile(Module());
        var sameFile = Transpile(Module() + other);
        var otherFile = Transpile(Module(), other);

        Assert.True(expected.Succeeded && sameFile.Succeeded, Text(sameFile));
        Assert.True(otherFile.Succeeded, Text(otherFile));
        Assert.Equal(expected.Source, sameFile.Source);
        Assert.Equal(expected.Source, otherFile.Source);
    }

    [Fact]
    public void TranspileNamesThePlaceInTheOtherFile()
    {
        var result = Transpile(Module(), "static class Setup { public static void Init() => Tables.T[0] = 5; }");

        var error = result.Diagnostics.First(static item => string.Equals(item.Id, "CS2CUDA020", StringComparison.Ordinal));
        Assert.Equal("other.cs", error.Location.SourceTree!.FilePath);
        Assert.Equal("Tables.T[0]", error.Location.SourceTree.GetText().ToString(error.Location.SourceSpan));
    }

    [Fact]
    public void TranspileFollowsALocalThroughTopLevelStatements()
    {
        var compilation = CudaTestCompiler.CreateCompilation(Module())
            .AddSyntaxTrees(Parse("var t = Tables.T; t[0] = 5;", "main.cs"));

        AssertRefused(CudaTestCompiler.Transpile(compilation.WithOptions(compilation.Options.WithOutputKind(OutputKind.ConsoleApplication))));
    }

    private static void AssertRefused(CudaTranspilationResult result) => CudaTestCompiler.AssertRefused(result, "CS2CUDA020");

    private static CudaTranspilationResult Transpile(string module, string? other = null)
    {
        var compilation = CudaTestCompiler.CreateCompilation(module);
        if (other is not null)
            compilation = compilation.AddSyntaxTrees(Parse("using System;\n" + other, "other.cs"));
        return CudaTestCompiler.Transpile(compilation);
    }

    private static SyntaxTree Parse(string source, string path) =>
        CSharpSyntaxTree.ParseText(SourceText.From(source, Encoding.UTF8), new CSharpParseOptions(LanguageVersion.CSharp14), path);

    private static string Text(CudaTranspilationResult result) => string.Join(Environment.NewLine, result.Diagnostics);

    private static string Module() => """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        public static unsafe class Tables
        {
            [CudaConstant]
            internal static readonly int[] T = [10, 20, 30, 40];

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* result)
            {
                result[0] = T[input[0] & 3];
            }
        }

        """;
}
