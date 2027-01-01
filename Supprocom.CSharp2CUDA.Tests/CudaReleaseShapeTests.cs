using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The smallest module for each line of the 0.3.7 release notes in which 0.3.6 showed a fault: a wrong value, an error
// or a crash. The module is translated to the CUDA in Translations/CudaReleaseShapeTests.txt, or is refused with the
// diagnostic named.
public sealed class CudaReleaseShapeTests
{
    private const string Pairs = nameof(CudaReleaseShapeTests);

    private const string Table =
        "    [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };";

    private const string UseSpan = "    static int Use(Span<int> s) => 1000 + s.Length;";

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string shape) => CudaTranslationPairs.AssertPair(Pairs, shape);

    [Theory]
    // A stackalloc as an argument, as an argument of an overload, and in a conditional.
    [InlineData(UseSpan, "return Use(stackalloc int[4]) + a;", "CS2CUDA005")]
    [InlineData(
        UseSpan + "\n    static int Use(int n) => 2000 + n;",
        "return Use(stackalloc int[4]) + a;",
        "CS2CUDA005")]
    [InlineData(
        "",
        "Span<int> s = a > 0 ? stackalloc int[4] : stackalloc int[8]; return s.Length * 100 + a;",
        "CS2CUDA005")]
    // A constant changed by the static constructor, and written through a ref local, a ref argument and a returned ref.
    [InlineData(
        Table + "\n    static MeaningModule() { Table[0] = 99; Table[1] = 98; Table[2] = 97; Table[3] = 96; }",
        "return Table[a & 3];",
        "CS2CUDA020")]
    [InlineData(
        Table,
        "ref int r = ref Table[a & 3]; r = 5; return Table[a & 3];",
        "CS2CUDA020")]
    [InlineData(
        Table + "\n    static void Set(ref int v) => v = 5;",
        "Set(ref Table[a & 3]); return Table[a & 3];",
        "CS2CUDA020")]
    [InlineData(
        Table + "\n    static ref int First() => ref Table[0];",
        "First() = 5; return Table[0] + a;",
        "CS2CUDA020")]
    public void TranspileRefusesTheShape(string members, string body, string id) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Module(members, body)), id);

    [Theory]
    [InlineData("==")]
    [InlineData("!=")]
    public void TranspileAcceptsFixedBufferEquality(string comparison) =>
        CudaTestCompiler.Translate(Module(
            "",
            $"H x = default; H y = default; return (x.V {comparison} y.V ? 1 : 0) + a * 10;",
            "public unsafe struct H { public fixed int V[4]; }"));

    // The members stand at the start of their line, so each brings its own indent.
    private static string Module(string members, string body, string types = "") => $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        {{types}}
        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
        {{members}}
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
