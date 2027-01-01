using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Translations/CudaStackAllocTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaStackAllocTests
{
    private const string Pairs = nameof(CudaStackAllocTests);
    private const string ModuleCaseName = "stack_and_new_arrays_read_before_they_are_written";

    [Fact]
    public void TranspileClearsStackAllocWithoutInitializer() =>
        CudaTestCompiler.AssertContains(CudaTestCompiler.Translate(ModuleSource()), "[16] = {};", "[4] = {};");

    [Fact]
    public void TranspileKeepsInitializerOfStackAllocWithInitializer() =>
        CudaTestCompiler.AssertContains(CudaTestCompiler.Translate(ModuleSource()), "[4] = { 1, 2, 3, 4 };");

    [Theory]
    [InlineData("type")]
    [InlineData("module")]
    public void TranspileDoesNotClearStackAllocWhenSkipLocalsInitApplies(string placement)
    {
        var (before, attribute) = placement is "type"
            ? ("\n[TranspileToCUDA]", "[SkipLocalsInit]")
            : ("\n\ninternal struct Pair", "[module: SkipLocalsInit]");
        var source = ModuleSource().Replace(before, attribute + before, StringComparison.Ordinal);
        var cuda = CudaTestCompiler.Translate(source);

        Assert.DoesNotContain("[16] = {};", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("[4] = {};", cuda, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(cuda, "[4] = { 1, 2, 3, 4 };");
    }

    [Theory]
    [InlineData("method")]
    [InlineData("property")]
    [InlineData("accessor")]
    [InlineData("constructor")]
    [InlineData("type")]
    [InlineData("module")]
    [InlineData("local_function_in_method")]
    [InlineData("local_function")]
    [InlineData("local_function_type")]
    [InlineData("local_function_module")]
    public void TranspileStackAllocClearFollowsSkipLocalsInitPlacement(string placement)
    {
        var without = CudaTestCompiler.Translate(PlacementSource(placement, withAttribute: false));
        var with = CudaTestCompiler.Translate(PlacementSource(placement, withAttribute: true));

        CudaTestCompiler.AssertContains(without, "[6] = {};");
        Assert.DoesNotContain("[6] = {};", with, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("argument_span", "r[0] = Use(stackalloc int[4]);")]
    [InlineData("argument_read_only_span", "r[0] = Read(stackalloc int[4]);")]
    [InlineData("argument_with_initializer", "r[0] = Use(stackalloc int[] { 7, 8 });")]
    [InlineData("argument_implicit", "r[0] = Use(stackalloc[] { 7 });")]
    [InlineData("argument_generic", "r[0] = First<int>(stackalloc int[4]);")]
    [InlineData("conditional_span", "Span<int> s = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = s.Length;")]
    [InlineData("conditional_read_only_span", "ReadOnlySpan<int> s = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = s.Length;")]
    [InlineData("switch_expression", "Span<int> s = p0 switch { 0 => stackalloc int[4], _ => stackalloc int[8] }; r[0] = s.Length;")]
    [InlineData("assignment", "scoped Span<int> s = default; s = stackalloc int[4]; r[0] = s.Length;")]
    [InlineData("nested_length", "r[0] = (stackalloc int[4]).Length;")]
    [InlineData("nested_element", "r[0] = (stackalloc[] { 1, 2 })[1] + p0;")]
    [InlineData("return", "r[0] = Returns();")]
    [InlineData("parenthesized", "Span<int> s = (stackalloc int[4]); r[0] = s.Length;")]
    [InlineData("sliced", "Span<int> s = (stackalloc int[8]).Slice(2); r[0] = s.Length;")]
    [InlineData("for_initializer", "for (Span<int> s = stackalloc int[4]; r[0] < s.Length; r[0]++) { }")]
    [InlineData("implicit_declaration", "int* s = stackalloc[] { 1, 2 }; r[0] = s[0];")]
    [InlineData("in_local_function", "int L() => Use(stackalloc int[4]); r[0] = L();")]
    public void TranspileRefusesStackAllocWhereItIsNotADeclarationInitializer(string name, string statement)
    {
        ArgumentNullException.ThrowIfNull(statement);
        var source = RefusedSource(statement);

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded, name);
        Assert.Empty(result.Source);
        var errors = result.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error).ToArray();
        Assert.True(
            errors.All(static d => string.Equals(d.Id, "CS2CUDA005", StringComparison.Ordinal)),
            string.Join(Environment.NewLine, errors.AsEnumerable()));
        Assert.Equal(
            StackAllocPositions(source),
            errors.Select(static d => d.Location.GetLineSpan().StartLinePosition).Order());
    }

    private static string RefusedSource(string statement)
    {
        // Returns() holds a stackalloc of its own, so it is there only when it is called.
        var returns = statement.Contains("Returns()", StringComparison.Ordinal)
            ? "private static int Returns() { return (stackalloc int[3]).Length; }"
            : string.Empty;
        return $$"""
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class RefusedModule
            {
                private static int Use(Span<int> s) => s[0];
                private static int Read(ReadOnlySpan<int> s) => s[0];
                private static int First<T>(Span<T> s) => s.Length;
                {{returns}}

                [CudaGlobal(Name = "k")]
                private static void K(int* r, int p0)
                {
                    {{statement}}
                }
            }
            """;
    }

    private static List<LinePosition> StackAllocPositions(string source)
    {
        var lines = SourceText.From(source).Lines;
        var positions = new List<LinePosition>();
        for (var index = source.IndexOf("stackalloc", StringComparison.Ordinal);
             index >= 0;
             index = source.IndexOf("stackalloc", index + 1, StringComparison.Ordinal))
        {
            positions.Add(lines.GetLinePosition(index));
        }
        return positions;
    }

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesStackAllocAndNewArrayToTheExpectedCuda(string name) =>
        CudaTranslationPairs.AssertPair(Pairs, name);

    // The whole source file of stack and new arrays, without a SkipLocalsInit attribute.
    private static string ModuleSource() => CudaTranslationPairs.Source(Pairs, ModuleCaseName);

    private static string PlacementSource(string placement, bool withAttribute)
    {
        var attribute = withAttribute ? "[SkipLocalsInit]" : string.Empty;
        string At(string name) => string.Equals(placement, name, StringComparison.Ordinal) ? attribute : string.Empty;
        const string Body = "int* v = stackalloc int[6];";
        var local = placement is "local_function_in_method" or "local_function" or
            "local_function_type" or "local_function_module";
        var holderPlacement = placement is "property" or "accessor" or "constructor";
        var constructorBody = placement is "constructor" ? $"{Body} X = v[0] + x;" : "X = x;";
        // A struct member that nothing reaches is refused, so the property is there only when it is called.
        var holderProperty = placement is "property" or "accessor"
            ? $"{At("property")} public int Prop {{ {At("accessor")} get {{ {Body} return v[0]; }} }}"
            : string.Empty;
        var methodBody = placement switch
        {
            _ when local => $"{At("local_function")} int Local() {{ {Body} return v[0]; }} return Local();",
            _ when holderPlacement => "return 0;",
            _ => $"{Body} return v[0];",
        };
        var call = placement switch
        {
            "property" or "accessor" => "new Holder(p0).Prop",
            "constructor" => "new Holder(p0).X",
            _ => "Prop()",
        };
        return $$"""
            using System;
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            {{(placement is "module" or "local_function_module" ? (withAttribute ? "[module: SkipLocalsInit]" : string.Empty) : string.Empty)}}

            internal unsafe struct Holder
            {
                public int X;

                {{At("constructor")}}
                public Holder(int x) { {{constructorBody}} }

                {{holderProperty}}
            }

            {{(placement is "type" or "local_function_type" ? attribute : string.Empty)}}
            [TranspileToCUDA]
            internal static unsafe class PlacementModule
            {
                {{(placement is "method" or "local_function_in_method" ? attribute : string.Empty)}}
                private static int Prop() { {{methodBody}} }

                [CudaGlobal(Name = "k")]
                private static void K(int* r, int p0)
                {
                    r[0] = {{call}};
                }
            }
            """;
    }
}
