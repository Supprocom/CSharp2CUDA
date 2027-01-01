using System.Reflection;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// An array made in a loop is new memory in every step: what still points into the array of an earlier step reads
// that array. Translations/CudaLoopArrayTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaLoopArrayTests
{
    private const string Pairs = nameof(CudaLoopArrayTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    // The numbers are what the expected CUDA of each case computes for a = 4 and b = 7, worked out from its text.
    [Theory]
    [InlineData("ref_local_in_for", 9123)]
    [InlineData("span_in_for", 9123)]
    [InlineData("read_only_span_in_while", 9123)]
    [InlineData("array_in_do", 9123)]
    [InlineData("array_initializer_in_foreach", 9471)]
    [InlineData("array_of_the_collection_of_a_foreach", 4578)]
    [InlineData("nested_loops", 100007)]
    [InlineData("new_array_keeps_zeros", 123)]
    [InlineData("array_of_structs", 9123)]
    [InlineData("holders_that_swap", 28)]
    [InlineData("holder_set_in_one_step", 1111)]
    [InlineData("break_and_continue", 9113)]
    [InlineData("span_returned_by_a_method", 9123)]
    [InlineData("window_of_two_steps", 1311)]
    [InlineData("conditional_holder", 9113)]
    [InlineData("stack_allocated_pointer", 9123)]
    [InlineData("pointer_to_the_end_of_a_row", 9123)]
    [InlineData("ref_returned_from_a_holder_argument", 9123)]
    [InlineData("holder_declared_in_the_step", 9123)]
    [InlineData("assigned_by_a_local_function", 9123)]
    [InlineData("assigned_through_ref", 9123)]
    [InlineData("span_of_a_collection_expression", 9234)]
    [InlineData("constants_of_a_collection_expression", 9)]
    [InlineData("array_used_in_its_step_only", 10)]
    [InlineData("constants_held_after_their_step", 3)]
    public void TheCSharpReturnsWhatTheCudaComputes(string name, int expected) =>
        Assert.Equal(expected, Run(CudaTranslationPairs.Source(Pairs, name)));

    // What holds an array of an earlier step cannot always be counted.
    [Theory]
    [InlineData("int s = 0, i = 0; Again: int[] c = [i + 1]; s += c[0]; if (++i < a) goto Again; return s;", "CS2CUDA005", "GotoStatement")]
    [InlineData("int* kept = stackalloc int[1]; for (int i = 0; i < a; i++) { int* c = stackalloc int[2]; kept = c + a; } return kept[-4];", "CS2CUDA033", "'c'")]
    [InlineData("int* kept = stackalloc int[2]; for (int i = 0; i < a; i++) { int* c = stackalloc int[2]; kept = c; kept++; kept += 2; } return kept[-3];", "CS2CUDA033", "'c'")]
    [InlineData("int** table = stackalloc int*[2]; for (int i = 0; i < a; i++) { int* c = stackalloc int[1]; table[i & 1] = c; } return *table[0];", "CS2CUDA033", "'c'")]
    [InlineData("int* kept = null; void Keep() { int* c = stackalloc int[1]; kept = c; } for (int i = 0; i < a; i++) Keep(); return *kept;", "CS2CUDA033", "'c'")]
    [InlineData("int* kept = null; for (int i = 0; i < a; i++) Make(ref kept); return *kept; static void Make(ref int* made) { int* c = stackalloc int[1]; made = c; }", "CS2CUDA033", "'c'")]
    [InlineData("Span<int> kept = [0]; int[] all = [1, 2, 3]; for (int i = 0; i < 2; i++) { kept = all[i..(i + 2)]; } return kept[0];", "CS2CUDA033", "all[i..(i + 2)]")]
    [InlineData("int[] kept = [0]; for (int i = 0; i < a; i++) kept = Spread(i, b); return kept[0]; static int[] Spread(params int[] v) => v;", "CS2CUDA033", "Spread(i, b)")]
    [InlineData("Span<int> kept = [0]; for (int i = 0; i < a; i++) { int[] c = new int[600]; kept = c; } return kept[0];", "CS2CUDA040", "'c'")]
    [InlineData("Span<int> kept = [0]; for (int i = 0; i < a; i++) { int[] c = new int[512]; kept = c; } return kept[0];", "CS2CUDA040", "'c'")]
    [InlineData("Span<int> kept = [9]; for (int i = 0; i < a; i++) { kept = Id(i + 1, i + 2); } return kept[0]; static Span<int> Id(params Span<int> v) => v;", "CS2CUDA033", "Id(i + 1, i + 2)")]
    [InlineData("ReadOnlySpan<int> kept = [9]; for (int i = 0; i < a; i++) { kept = Id(1, 2); } return kept[0]; static ReadOnlySpan<int> Id(params ReadOnlySpan<int> v) => v;", "CS2CUDA033", "Id(1, 2)")]
    public void TranspileRefuses(string body, string id, string named)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        CudaTestCompiler.AssertRefused(result, id);
        Assert.Contains(
            result.Diagnostics,
            item => string.Equals(item.Id, id, StringComparison.Ordinal) &&
                item.GetMessage(System.Globalization.CultureInfo.InvariantCulture).Contains(named, StringComparison.Ordinal));
    }

    // A span of a collection expression is in the method's own memory, which the C# compiler uses again in every
    // step: it lets such a span leave the step in unsafe code only. A ReadOnlySpan of constants may leave it anywhere.
    [Theory]
    [InlineData("Span<int> c = [i + 1];", false)]
    [InlineData("ReadOnlySpan<int> c = [i + 1];", false)]
    [InlineData("ReadOnlySpan<int> c = [1, 2];", true)]
    public void SafeCSharpKeepsOnlyConstantSpansAfterTheirStep(string creation, bool allowed)
    {
        var source = "using System; public static class Safe { public static int Case() { ReadOnlySpan<int> kept = [9]; " +
            "for (int i = 0; i < 4; i++) { " + creation + " kept = c; } return kept[0]; } }";
        using var image = new MemoryStream();

        Assert.Equal(allowed, CudaTestCompiler.CreateCompilation(source).Emit(image).Success);
    }

    [Fact]
    public void ForeachWithWideningElementCountsCollectionAsHolder()
    {
        var body = "int s = 0; Span<int> kept = [1, 2, 3]; for (int i = 0; i < 2; i++) { foreach (long x in kept) { int[] c = [(int)x + 1, (int)x + 2, (int)x + 3]; s = s * 10 + (int)x; kept = c; } } return s;";

        var cuda = CudaTestCompiler.Translate(ModuleSource(body));

        CudaTestCompiler.AssertContains(cuda, "[3][4];");
        Assert.Equal(123456, Run(ModuleSource(body)));
    }

    [Fact]
    public void CollectionExpressionSpanEscapingStepHoistsStorageToFunctionScope()
    {
        var body = "int s = 0; Span<int> kept = [9]; for (int i = 0; i < a; i++) { Span<int> c = [i + 1]; s = s * 10 + kept[0]; kept = c; } return s;";

        var cuda = CudaTestCompiler.Translate(ModuleSource(body));

        var hoistedIndex = cuda.IndexOf("int csharp2cuda_temp_2_storage[1];", StringComparison.Ordinal);
        var loopIndex = cuda.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(hoistedIndex >= 0 && hoistedIndex < loopIndex, cuda);
    }

    [Fact]
    public void ReusedCollectionExpressionMatchesCSharpElementWriteOrder()
    {
        var body = "int s = 0; Span<int> kept = [9, 8]; for (int i = 0; i < a; i++) { Span<int> c = [i + 1, kept[0]]; s = s * 10 + kept[1]; kept = c; } return s;";

        var cuda = CudaTestCompiler.Translate(ModuleSource(body));

        Assert.Equal(8234, Run(ModuleSource(body)));
        var writeZero = cuda.IndexOf("csharp2cuda_temp_2_storage[0] =", StringComparison.Ordinal);
        var readKept = cuda.IndexOf("(kept)[0]", StringComparison.Ordinal);
        Assert.True(writeZero >= 0 && readKept >= 0 && writeZero < readKept, cuda);
    }

    [Fact]
    public void SwitchSectionScopeMatchesSymbolNotIdentifierText()
    {
        var source = ModuleSource(
            "int s = 0; switch (a) { case 0: int[] A = [9]; s += A[0]; break; case 1: for (int i = 0; i < 2; i++) { Pair pair = default; int[] c = [pair.A]; s += c[0]; } break; } return s;");
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var tree = compilation.SyntaxTrees.First();
        var model = compilation.GetSemanticModel(tree);
        var root = tree.GetRoot();
        var variableA = root.DescendantNodes()
            .OfType<Microsoft.CodeAnalysis.CSharp.Syntax.LocalDeclarationStatementSyntax>()
            .Select(item => item.Declaration.Variables[0])
            .First(item => string.Equals(item.Identifier.ValueText, "A", StringComparison.Ordinal));
        var symbolA = model.GetDeclaredSymbol(variableA)!;
        var creationC = root.DescendantNodes()
            .OfType<Microsoft.CodeAnalysis.CSharp.Syntax.CollectionExpressionSyntax>()
            .Last();
        var method = (IMethodSymbol)model.GetDeclaredSymbol(
            root.DescendantNodes().OfType<Microsoft.CodeAnalysis.CSharp.Syntax.MethodDeclarationSyntax>()
                .First(item => string.Equals(item.Identifier.ValueText, "Case", StringComparison.Ordinal)))!;
        var use = new Supprocom.CSharp2CUDA.Semantics.CudaLocalArrayUse(method)
        {
            ElementType = compilation.GetSpecialType(SpecialType.System_Int32)
        };
        use.Holders.Add(symbolA);

        Assert.Empty(Supprocom.CSharp2CUDA.Semantics.CudaLoopArrays.Holders(
            creationC,
            use,
            model,
            static type => type is IArrayTypeSymbol array ? array.ElementType : null));
    }

    private static int Run(string source)
    {
        using var image = new MemoryStream();
        var emitted = CudaTestCompiler.CreateCompilation(source).Emit(image);
        Assert.True(emitted.Success, string.Join(Environment.NewLine, emitted.Diagnostics));
        var method = Assembly.Load(image.ToArray()).GetType("LoopModule", true)!.GetMethod("Case")!;
        return (int)method.Invoke(null, [4, 7])!;
    }

    private static string ModuleSource(string body) =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"].Replace("{{C#}}", body, StringComparison.Ordinal);
}
