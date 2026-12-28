using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// All 21 Table B rows (source form only).
public sealed class CudaSourceFormLanguageTests
{
    private static readonly int[] SampleArray = [9];
    private static readonly object?[] ConversionArgs = [SampleArray];

    private static readonly string[] TableBPinnedCaseNames =
    [
        "table_b_overloads",
        "table_b_overrides",
        "table_b_removed_forms",
        "table_b_constant_forms",
        "table_b_conversions"
    ];

    [Fact]
    public void Nullptr() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() { int x = default; return x; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() { int x = 0; return x; } }");

    [Fact]
    public void BinaryLiterals() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() => 0b1010; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() => 10; }");

    [Fact]
    public void DigitSeparators() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() => 1_000_000; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run() => 1000000; }");

    [Fact]
    public void RawStrings() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaGlobal(Name = \"\"\"raw_k\"\"\")] public static void Run(int x) { _ = x; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaGlobal(Name = \"raw_k\")] public static void Run(int x) { _ = x; } }");

    [Fact]
    public void Friend() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct S { internal int X; } [CudaDevice] static int Run(int a) { var s = new S { X = a }; return s.X; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct S { public int X; } [CudaDevice] static int Run(int a) { var s = new S { X = a }; return s.X; } }");

    [Fact]
    public void DefaultedDeleted() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct S { public int X; } [CudaDevice] static int Run() { var s = new S(); return s.X; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct S { public int X; } [CudaDevice] static int Run() { S s = default; return s.X; } }");

    [Fact]
    public void Deprecated() => CudaLanguageTestHarness.AssertSourceFormEqual(
        """
        using System;
        using Supprocom.CSharp2CUDA;
        [TranspileToCUDA]
        internal static class M
        {
            [Obsolete("old")]
            static int Old(int x) => x + 1;
            [CudaDevice]
            static int Run(int a)
            {
        #pragma warning disable CS0618
                return Old(a);
        #pragma warning restore CS0618
            }
        }
        """,
        """
        using Supprocom.CSharp2CUDA;
        [TranspileToCUDA]
        internal static class M
        {
            static int Old(int x) => x + 1;
            [CudaDevice]
            static int Run(int a)
            {
                return Old(a);
            }
        }
        """);

    [Fact]
    public void Attributes() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) => a + 1; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) { return a + 1; } }");

    [Fact]
    public void Namespaces() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; namespace A.B { [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) => a + 1; } }",
        "using Supprocom.CSharp2CUDA; namespace A { namespace B { [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) => a + 1; } } }");

    [Fact]
    public void UsingEnum() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; using static M.Color; [TranspileToCUDA] internal static class M { public enum Color : int { Red = 1, Blue = 2 } [CudaDevice] static int Run() => (int)Blue; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { public enum Color : int { Red = 1, Blue = 2 } [CudaDevice] static int Run() => (int)Color.Blue; }");

    [Fact]
    public void Noexcept() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) => a + 1; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) { return a + 1; } }");

    [Fact]
    public void Inference() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) { var x = a + 1; int y = 2, z = 3; return x + y + z; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) { int x = a + 1; int y = 2; int z = 3; return x + y + z; } }");

    [Fact]
    public void Aliases() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using MyInt = int; using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static MyInt Run(MyInt a) => a + 1; }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static int Run(int a) => a + 1; }");

    [Fact]
    public void Deduction() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct P { public int X; public P(int x) { X = x; } } [CudaDevice] static int Run(int a) { P p = new(a); return p.X; } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { struct P { public int X; public P(int x) { X = x; } } [CudaDevice] static int Run(int a) { P p = new P(a); return p.X; } }");

    [Fact]
    public void Overloads() => CudaLanguageTestHarness.AssertSourceFormValueAndPair(
        "table_b_overloads", [4], 8,
        """
        interface IDouble { int Val(); }
        struct S : IDouble { public int V; public int Val() => V; }
        [CudaDevice] static int F(int x) => x + 1;
        [CudaDevice] static int F(long x) => (int)x + 2;
        static int G<T>(T v) where T : struct, IDouble => v.Val();
        [CudaDevice] static int Run(int a) => F(a) + G(new S { V = 3 });
        """);

    [Fact]
    public void Preprocessor() => CudaLanguageTestHarness.AssertSourceFormEqual(
        """
        #define FLAG
        using Supprocom.CSharp2CUDA;
        [TranspileToCUDA]
        internal static class M
        {
            [CudaDevice]
            static int Run()
            {
        #if FLAG
                return 7;
        #else
                return 0;
        #endif
            }
        }
        """,
        """
        using Supprocom.CSharp2CUDA;
        [TranspileToCUDA]
        internal static class M
        {
            [CudaDevice]
            static int Run()
            {
                return 7;
            }
        }
        """);

    [Fact]
    public void Overrides() => CudaLanguageTestHarness.AssertSourceFormValueAndPair(
        "table_b_overrides", [7], 7,
        """
        struct P { public int X; public static explicit operator int(P p) => p.X; }
        [CudaDevice] static int Run(int a) => (int)new P { X = a };
        """);

    [Fact]
    public void RemovedForms() => CudaLanguageTestHarness.AssertSourceFormValueAndPair(
        "table_b_removed_forms", [5], 6,
        """
        [CudaDevice] static int Run(int a) { int x = a; x++; return x; }
        """);

    [Fact]
    public void ConstantForms() => CudaLanguageTestHarness.AssertSourceFormValueAndPair(
        "table_b_constant_forms", [3], 10,
        """
        [CudaDevice] static int F(int x) => x * 2;
        [CudaDevice] static int Run(int a) { static int G(int y) => y + 1; return F(a) + G(a); }
        """);

    [Fact]
    public void Conversions() => CudaLanguageTestHarness.AssertSourceFormValueAndPair(
        "table_b_conversions", ConversionArgs, 1,
        """
        struct P { public int X; public int Y; }
        [CudaDevice] static int Run(int[]? a) { P p = new P { X = 1, Y = 2 }; int q = p.X; return a != null ? q : 0; }
        """);

    [Fact]
    public void Declarations() => CudaLanguageTestHarness.AssertSourceFormEqual(
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { [CudaDevice] static long Run() => (long)Color.Blue; enum Color : byte { Red = 0, Blue = 2 } }",
        "using Supprocom.CSharp2CUDA; [TranspileToCUDA] internal static class M { enum Color : byte { Red = 0, Blue = 2 } [CudaDevice] static long Run() => (long)Color.Blue; }");

    [Fact]
    public void EveryPairIsUsed() => CudaTranslationPairs.AssertEveryPairIsUsed(
        CudaLanguageTestHarness.Pairs,
        [
            .. CudaCompileTimeLanguageTests.CaseNames,
            .. CudaLayoutLanguageTests.CaseNames,
            .. CudaClassLanguageTests.CaseNames,
            .. CudaCallableLanguageTests.CaseNames,
            .. CudaArithmeticLanguageTests.CaseNames,
            .. CudaStatementLanguageTests.CaseNames,
            .. CudaCLibraryLanguageTests.CaseNames,
            .. CudaSmallLanguageTests.CaseNames,
            .. TableBPinnedCaseNames
        ]);
}
