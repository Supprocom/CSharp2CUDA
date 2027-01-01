using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where C# names a variable, the CUDA works on the original; where C# has a value, it works on a copy.
// Translations/CudaOriginalOrCopyTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaOriginalOrCopyTests
{
    private const string Pairs = nameof(CudaOriginalOrCopyTests);

    // The cases use, at depth 1, 2 and 3 (a C itself, a C in an O, and a C in a struct in an O):
    // on a variable of type C, a property getter that changes the struct, a setter, a compound assignment, ++, a method,
    // an indexer and a reference argument; on a readonly variable and on a value, every member works on a copy of it.
    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    // What the translator cannot do as C# does is refused.
    [Theory]
    [InlineData("Shelf s = default; s[^1].Bump(); return 0;", "CS2CUDA005")]
    [InlineData("Shelf s = default; return s[^1].V;", "CS2CUDA005")]
    [InlineData("C* s = stackalloc C[2]; return Run(s); static int Run([CudaReadOnly] C* v) { v[0].Bump(); return v[0].V; }", "CS2CUDA031")]
    [InlineData("C x = default, y = default; Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref (a > 0 ? ref x : ref y).V, 1); return x.V;", "CS2CUDA005")]
    public void TranspileRefuses(string body, string id)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(body));

        CudaTestCompiler.AssertRefused(result, id);
    }

    private static string ModuleSource(string body) =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"].Replace("{{C#}}", body, StringComparison.Ordinal);
}
