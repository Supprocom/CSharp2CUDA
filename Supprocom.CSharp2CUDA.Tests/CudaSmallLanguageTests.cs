using Xunit;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

// Small C# language feature lowering coverage.
public sealed class CudaSmallLanguageTests
{
    // The C# of each case is in Translations/CudaLanguageTests.txt.
    private static readonly (string Name, int A, int B, long Expected)[] AllCases =
    [
        ("user_literal", 3, 0, 3072),
        ("hex_float", 1, 0, 6),
        ("if_switch_init", 7, 0, 103),
        ("this_copy", 5, 0, 5),
        ("deduced_return", 7, 2, 30),
        ("member_init", 0, 0, 79),
        ("default_compare", 1, 2, 10),
        ("eval_order", 0, 0, 100),
        ("if_consteval", 0, 0, 12),
        ("lambda_no_parens", 0, 0, 4),
        ("unicode_identifier", 0, 0, 5),
        ("duplicate_attributes", 0, 0, 1),
        ("line_splice_space", 0, 0, 12),
        ("member_order", 0, 0, 12),
        ("constexpr_goto", 0, 0, 3),
        ("char_literal", 0, 0, 233),
        ("escapes", 0, 0, 298),
        ("elifdef", 0, 0, 1),
        ("init_alias", 0, 0, 7),
        ("trailing_return_scope", 0, 0, 3),
        ("lambda_attribute", 0, 0, 8),
        ("label_at_end", 0, 0, 1),
        ("implicit_move", 6, 0, 6),
        ("static_subscript", 21, 0, 42),
        ("assume", 5, 0, 5),
        ("static_constexpr_local", 0, 0, 9),
        ("range_temporary", 0, 0, 123),
        ("consteval_propagate", 0, 0, 2),
        ("diagnostic_and_macros", 0, 0, 1),
        // C# raises CS0220 without unchecked on constant unsigned subtraction (4UL - 5UL).
        ("size_t_literal", 0, 0, 1),
        ("multi_subscript", 2, 3, 24),
        ("static_call", 4, 0, 12),
        ("deducing_this", 4, 0, 4),
        ("auto_copy", 5, 0, 56),
    ];

    internal static readonly string[] CaseNames = [.. AllCases.Select(static item => item.Name)];

    public static TheoryData<string, int, int, long> Cases()
    {
        var data = new TheoryData<string, int, int, long>();
        foreach (var item in AllCases)
            data.Add(item.Name, item.A, item.B, item.Expected);
        return data;
    }

    [Theory]
    [MemberData(nameof(Cases))]
    public void MatchesReferenceAndCudaPair(string name, int a, int b, long expected) =>
        CudaLanguageTestHarness.AssertProven(
            name, a, b, expected, CudaTranslationPairs.Source(CudaLanguageTestHarness.Pairs, name));

    private static CudaTranspilationResult TranspileWrapped(string body) =>
        CudaTestCompiler.Transpile(
            CudaLanguageTestHarness.WrapModule(body),
            new CudaTranspilationOptions { EmitLineDirectives = false });

    private static string TranslateWrapped(string body) => Translated(TranspileWrapped(body));

    [Fact]
    public void InlineArrayForEachReadsLiveVariableMutations()
    {
        var cuda = TranslateWrapped("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [CudaDevice]
            static long Run()
            {
                var a = new A3();
                a[0] = 1;
                a[1] = 2;
                a[2] = 3;
                int sum = 0;
                foreach (var x in a)
                {
                    sum = sum * 10 + x;
                    a[1] = 9;
                }
                return sum;
            }
            """);
        AssertContains(cuda, "const A3* ", "&(a)");
        Assert.DoesNotContain("A3 csharp2cuda_temp_0 = a;", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayForEachDoesNotFormMisalignedPointer()
    {
        var cuda = TranslateWrapped("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run()
            {
                var p = new P();
                int sum = 0;
                foreach (var x in p.Items)
                    sum += x;
                return sum;
            }
            """);
        Assert.DoesNotContain("A3*", cuda, StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayForEachPinsBaseBeforeMutation()
    {
        var cuda = TranslateWrapped("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run(System.Span<P> arr)
            {
                int i = 0;
                int sum = 0;
                foreach (var x in arr[i].Items)
                {
                    i = 1;
                    sum += x;
                }
                return sum;
            }
            """);
        AssertContains(cuda, "const P* ");
        Assert.DoesNotContain("A3*", cuda, StringComparison.Ordinal);
        var loopIndex = cuda.IndexOf("while (true)", StringComparison.Ordinal);
        Assert.True(loopIndex >= 0);
        Assert.DoesNotContain("arr)[i]", cuda[loopIndex..], StringComparison.Ordinal);
    }

    [Fact]
    public void PackedInlineArrayRefForEachRefused()
    {
        AssertRefused(TranspileWrapped("""
            [System.Runtime.CompilerServices.InlineArray(3)] struct A3 { int e; }
            [System.Runtime.InteropServices.StructLayout(System.Runtime.InteropServices.LayoutKind.Sequential, Pack = 1)]
            struct P { public byte B; public A3 Items; }
            [CudaDevice]
            static long Run()
            {
                var p = new P();
                int sum = 0;
                foreach (ref var x in p.Items)
                    sum += x;
                return sum;
            }
            """), "CS2CUDA064");
    }
}
