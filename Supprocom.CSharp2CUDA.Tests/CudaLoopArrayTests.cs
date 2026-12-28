using System.Reflection;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// An array made in a loop is new memory in every step: what still points into the array of an earlier step reads
// that array. Translations/CudaLoopArrayTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaLoopArrayTests
{
    private const string Pairs = nameof(CudaLoopArrayTests);

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var item in Cases)
            data.Add(item.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranslatesToTheExpectedCuda(string name)
    {
        var body = Array.Find(Cases, item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;

        CudaTranslationPairs.AssertPair(Pairs, name, body, CudaTestCompiler.Transpile(ModuleSource(body)));
    }

    // The numbers are what the expected CUDA of each case computes for a = 4 and b = 7, worked out from its text.
    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TheCSharpReturnsWhatTheCudaComputes(string name)
    {
        var item = Array.Find(Cases, candidate => string.Equals(candidate.Name, name, StringComparison.Ordinal));

        Assert.Equal(item.Result, Run(ModuleSource(item.Body)));
    }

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

        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("[3][4];", result.Source, StringComparison.Ordinal);
        Assert.Equal(123456, Run(ModuleSource(body)));
    }

    [Fact]
    public void CollectionExpressionSpanEscapingStepHoistsStorageToFunctionScope()
    {
        var body = "int s = 0; Span<int> kept = [9]; for (int i = 0; i < a; i++) { Span<int> c = [i + 1]; s = s * 10 + kept[0]; kept = c; } return s;";

        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var hoistedIndex = result.Source.IndexOf("int csharp2cuda_temp_2_storage[1];", StringComparison.Ordinal);
        var loopIndex = result.Source.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(hoistedIndex >= 0 && hoistedIndex < loopIndex, result.Source);
    }

    [Fact]
    public void ReusedCollectionExpressionMatchesCSharpElementWriteOrder()
    {
        var body = "int s = 0; Span<int> kept = [9, 8]; for (int i = 0; i < a; i++) { Span<int> c = [i + 1, kept[0]]; s = s * 10 + kept[1]; kept = c; } return s;";

        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(8234, Run(ModuleSource(body)));
        var writeZero = result.Source.IndexOf("csharp2cuda_temp_2_storage[0] =", StringComparison.Ordinal);
        var readKept = result.Source.IndexOf("(kept)[0]", StringComparison.Ordinal);
        Assert.True(writeZero >= 0 && readKept >= 0 && writeZero < readKept, result.Source);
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

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, ModuleTemplate);
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Cases.Select(static item => item.Name));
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
        ModuleTemplate.Replace("{{body}}", body, StringComparison.Ordinal);

    private static readonly (string Name, int Result, string Body)[] Cases =
    [
        ("ref_local_in_for", 9123,
            "int s = 0; int[] first = [9]; ref int kept = ref first[0]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; s = s * 10 + kept; kept = ref c[0]; } return s;"),
        ("span_in_for", 9123,
            "int s = 0; Span<int> kept = [9]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; s = s * 10 + kept[0]; kept = c; } return s;"),
        ("read_only_span_in_while", 9123,
            "int s = 0, i = 0; ReadOnlySpan<int> kept = [9]; while (i < a) { ReadOnlySpan<int> c = new int[] { ++i }; s = s * 10 + kept[0]; kept = c; } return s;"),
        ("array_in_do", 9123,
            "int s = 0, i = 0; int[] kept = [9]; do { int[] c = new int[1]; c[0] = ++i; s = s * 10 + kept[0]; kept = c; } while (i < a); return s;"),
        ("array_initializer_in_foreach", 9471,
            "int s = 0; ReadOnlySpan<int> input = [a, b, 1]; int[] kept = [9]; foreach (int x in input) { int[] c = new int[] { x }; s = s * 10 + kept[0]; kept = c; } return s * 10 + kept[0];"),
        ("array_of_the_collection_of_a_foreach", 4578,
            "int s = 0; Span<int> kept = [a, a + 1]; for (int i = 0; i < 2; i++) { foreach (int x in kept) { int[] c = [x + 2, x + 3]; s = s * 10 + x; kept = c; } } return s;"),
        ("nested_loops", 100007,
            "int s = 0; int[] outer = [9]; int[] inner = [0]; for (int i = 0; i < 3; i++) { int[] c = [i]; for (int j = 0; j < 2; j++) { int[] d = [j + 1]; s += inner[0]; inner = d; } s += outer[0] * 10000; outer = c; } return s;"),
        ("new_array_keeps_zeros", 123,
            "int s = 0; int[] first = new int[2]; Span<int> kept = first; for (int i = 0; i < a; i++) { int[] c = new int[2]; s = s * 10 + kept[0] + kept[1]; c[1] = i + 1; kept = c; } return s;"),
        ("array_of_structs", 9123,
            "int s = 0; Pair[] first = [new Pair { A = 9 }]; ref int kept = ref first[0].A; for (int i = 0; i < a; i++) { Pair[] c = new Pair[1]; c[0].A = i + 1; s = s * 10 + kept; kept = ref c[0].A; } return s;"),
        ("holders_that_swap", 28,
            "int s = 0; int[] x = [9]; int[] y = [8]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; int[] t = x; x = y; y = t; if (i == 1) x = c; } return x[0] * 10 + y[0] + s;"),
        ("holder_set_in_one_step", 1111,
            "int s = 0; int[] first = [9]; ref int kept = ref first[0]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; if (i == 0) kept = ref c[0]; s = s * 10 + kept; } return s;"),
        ("break_and_continue", 9113,
            "int s = 0; Span<int> kept = [9]; for (int i = 0; i < 100; i++) { int[] c = [i + 1]; s = s * 10 + kept[0]; if (i == 1) continue; kept = c; if (i == 2) break; } return s * 10 + kept[0];"),
        ("span_returned_by_a_method", 9123,
            "int s = 0; Span<int> kept = [9]; for (int i = 0; i < a; i++) { int[] c = [0, i + 1]; s = s * 10 + kept[0]; kept = Tail(c); } return s; static Span<int> Tail(Span<int> v) => v.Slice(1);"),
        ("window_of_two_steps", 1311,
            "int s = 0; Span<int> one = [9]; Span<int> two = [8]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; s = s + two[0] * 100 + one[0]; two = one; one = c; } return s - 700 - a;"),
        ("conditional_holder", 9113,
            "int s = 0; int[] kept = [9]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; s = s * 10 + kept[0]; kept = i % 2 == 0 ? c : kept; } return s;"),
        ("stack_allocated_pointer", 9123,
            "int s = 0; int* kept = stackalloc int[1] { 9 }; for (int i = 0; i < a; i++) { int* c = stackalloc int[1]; *c = i + 1; s = s * 10 + *kept; kept = c; } return s;"),
        ("pointer_to_the_end_of_a_row", 9123,
            "int s = 0; int* first = stackalloc int[2] { 0, 9 }; int* end = first + 2; for (int i = 0; i < a; i++) { int* c = stackalloc int[2]; c[1] = i + 1; s = s * 10 + end[-1]; end = c + 2; } return s;"),
        ("ref_returned_from_a_holder_argument", 9123,
            "int s = 0; int[] first = [9]; ref int kept = ref first[0]; for (int i = 0; i < a; i++) { int[] c = [i + 1]; ref int before = ref Same(ref kept); kept = ref c[0]; s = s * 10 + before; } return s; static ref int Same(ref int x) => ref x;"),
        ("holder_declared_in_the_step", 9123,
            "int s = 0; int[] none = [0]; int[] kept = [9]; for (int i = 0; i < a; i++) { int[] before = kept; kept = none; int[] c = [i + 1]; s = s * 10 + before[0]; kept = c; } return s;"),
        ("assigned_by_a_local_function", 9123,
            "int s = 0; int* kept = stackalloc int[1] { 9 }; for (int i = 0; i < a; i++) { int* c = stackalloc int[1]; *c = i + 1; s = s * 10 + *kept; Keep(c); } return s; void Keep(int* made) => kept = made;"),
        ("assigned_through_ref", 9123,
            "int s = 0; int* kept = stackalloc int[1] { 9 }; for (int i = 0; i < a; i++) { int* c = stackalloc int[1]; *c = i + 1; s = s * 10 + *kept; Keep(ref kept, c); } return s; static void Keep(ref int* to, int* made) => to = made;"),
        ("span_of_a_collection_expression", 9234,
            "int s = 0; Span<int> kept = [9]; for (int i = 0; i < a; i++) { Span<int> c = [i + 1]; s = s * 10 + kept[0]; kept = c; } return s;"),
        ("constants_of_a_collection_expression", 9,
            "ReadOnlySpan<int> kept = [0]; int s = 0; for (int i = 0; i < a; i++) { ReadOnlySpan<int> c = [1, 2]; if (i > 0) s += kept[0] + kept[1]; kept = c; } return s;"),
        ("array_used_in_its_step_only", 10,
            "int s = 0; for (int i = 0; i < a; i++) { int[] c = [i + 1]; Span<int> view = c; ref int item = ref view[0]; s += item; } return s;"),
        ("constants_held_after_their_step", 3,
            "ReadOnlySpan<int> kept = [0]; for (int i = 0; i < a; i++) { ReadOnlySpan<int> c = new int[] { 1, 2 }; kept = c; } return kept[0] + kept[1];"),
    ];

    private const string ModuleTemplate = """
        using System;
        using Supprocom.CSharp2CUDA;

        internal struct Pair
        {
            public int A;
            public int B;
        }

        [TranspileToCUDA]
        public static unsafe class LoopModule
        {
            public static int Case(int a, int b)
            {
                {{body}}
            }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* result)
            {
                result[0] = Case(input[0], input[1]);
            }
        }
        """;
}
