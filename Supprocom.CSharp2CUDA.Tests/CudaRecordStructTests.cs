using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Record structs: construction, with, Deconstruct and equality.
// Translations/CudaRecordStructTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaRecordStructTests
{
    private const string Pairs = nameof(CudaRecordStructTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    [Theory]
    [InlineData("public record struct R(int X);", "R r = new R(a); return r.Equals((object)r) ? 1 : 0;", "CS2CUDA006")]
    [InlineData("public record struct R(int X);", "R r = new R(a); return r.GetHashCode();", "CS2CUDA006")]
    // An initializer of a property with accessors of its own sets storage that is not translated.
    [InlineData("public record struct R(int X) { public int X { get => field; set => field = value; } = X; }", "R r = new R(a); return r.X;", "CS2CUDA003")]
    // ValueType.Equals of an ordinary struct compares by reflection.
    [InlineData("public struct S { public int V; } public record struct R(S V);", "R r = default; return r == r ? 1 : 0;", "CS2CUDA005")]
    // The record's own Equals takes the address of the left value, and here the packed struct misaligns it.
    [InlineData(
        "public record struct P { public long B; public bool Equals(P o) => B == o.B; } " +
        "[StructLayout(LayoutKind.Sequential, Pack = 1)] public record struct W(byte H, P I);",
        "W w = default; return w == w ? 1 : 0;",
        "CS2CUDA005")]
    public void TranspileRefusesWhatItCannotTranslate(string types, string body, string? id) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Source(types, body)), id);

    // A ref argument in an initializer is a write like any other.
    [Fact]
    public void TranspileRefusesAnInitializerThatWritesAConstantArray()
    {
        var result = CudaTestCompiler.Transpile(Source(
                "public record struct R(int X) { public int Y = MeaningModule.Bump(ref MeaningModule.Table[0]) + X; }",
                "R r = new R(a); return r.Y;")
            .Replace(
                "public static int Case(",
                "[CudaConstant] internal static readonly int[] Table = [1, 2];\n" +
                "    internal static int Bump(ref int v) => ++v;\n" +
                "    public static int Case(",
                StringComparison.Ordinal));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA020");
    }

    // Record structs stay on the device, with or without a parameter list.
    [Fact]
    public void TranspileRefusesARecordAtTheKernelBoundary()
    {
        var result = CudaTestCompiler.Transpile(Source("public record struct R { public int X; }", "return a;").Replace(
            "K(int* input, int* result)",
            "K(int* input, int* result, R value)",
            StringComparison.Ordinal));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA036");
    }

    // The frame of the translated cases, with other types and another body.
    private static string Source(string types, string body) => CudaTranslationPairs.Read(Pairs)["frame"]["C#"]
        .Replace("{{types}}", types, StringComparison.Ordinal)
        .Replace("{{C#}}", body, StringComparison.Ordinal);
}
