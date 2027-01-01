using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Memory reached through a [CudaReadOnly] parameter or a ReadOnlySpan is not
// written and does not become a writable pointer or span.
public sealed class CudaReadOnlyWriteTests
{
    private const string Pairs = nameof(CudaReadOnlyWriteTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesAUseThatOnlyReads(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    public static TheoryData<string> RefusedCases() => new()
    {
        "byte* q = (byte*)input; var s = new Span<byte>(q + 1, 1); s[0] = 1;",
        "var s = new Span<int>(&input[1], 1); s[0] = 1;",
        "F(input); static void F(int* p) { var s = new Span<int>(p, 1); s[0] = 9; }",
        "result[0] = Read(input); static int Read(int* p) => p[0];",
        "result[0] = Read(&input[1]); static int Read(int* p) => *p;",
        "input[0] = 1;",
        "*input = 1;",
        "input[0]++;",
        "input[0] += 2;",
        "((int*)(byte*)input)[0] = 1;",
        "*(int*)(long)input = 1;",
        "((int*)(byte*)input)[0] += 2;",
        "(a > 0 ? (int*)(byte*)input : result)[0] = 1;",
        "int* p = (int*)(byte*)input; p++; *p = 1;",
        "int* p = result; p = input; result[0] = p[0];",
        "int* p = &input[0]; p[0] = 1;",
        "int* p = input; p = result; p[0] = 1;",
        "Supprocom.CSharp2CUDA.Functions.CudaCalls.atomicAdd(ref ((int*)(byte*)input)[0], 1);",
        "System.Threading.Volatile.Write(ref ((int*)(byte*)input)[0], 1);",
        "Write((byte*)input); static void Write(byte* p) => p[0] = 1;",
        "Outer((byte*)input); static void Outer(byte* p) => Inner(p + 1); static void Inner(byte* p) => *p = 1;",
        "ref int r = ref ((int*)(byte*)input)[0]; r = 1;",
        "Put(ref ((int*)(byte*)input)[0]); static void Put(ref int v) => v = 1;",
        "At((int*)(byte*)input) = 1; static ref int At(int* p) => ref p[1];",
        "result[0] = Id(input)[0]; static int* Id(int* p) => p;",
        "Holder h = default; h.P = (int*)(byte*)input; h.P[0] = 1;",
        "Holder h = default; h.P = (int*)(byte*)input; h.Put();",
        "((Holder*)(byte*)input)->X = 1;",
        "int* p = (int*)(byte*)input; void Put() => p[0] = 1; Put();",
        "Run(result); static void Run([CudaReadOnly] int* q) { q[0] = 1; }",
        "Run(result); static void Run([CudaReadOnly] int* q) => Write(q); static void Write(int* p) => p[0] = 1;",
        "Run(result); static void Run([CudaReadOnly] int* q) { var s = new Span<int>(q, 4); s[0] = 1; }",
        "Run(result); static void Run([CudaReadOnly] int* q) { var s = new Span<int>(q, 4).Slice(1); s[0] = 1; }",
        "new Span<int>((int*)(byte*)input, 4).Clear();",
        "new Span<int>((int*)(byte*)input, 4).Fill(1);",
        "new Span<int>(result, 4).CopyTo(new Span<int>((int*)(byte*)input, 4));",
        "Holder h = new Holder { P = input }; result[0] = h.X;",
        "Holder h = new Holder() { X = 1, P = &input[1] }; result[0] = h.X;",
        "Box b = new Box(input); result[0] = b.P[0];",
        "result[0] = Read((Holder*)result); static int Read([CudaReadOnly] Holder* p) => (*p).Get();",
        "result[0] = Read((Holder*)result); static int Read([CudaReadOnly] Holder* p) => p[1].Get();",
        "Write((long)input); static void Write(long v) => *(int*)v = 1;",
        "long v = (long)input; v += 4; *(int*)v = 1;",
        "Holder h = default; h.X = 1; long* held = stackalloc long[1]; held[0] = (long)input; *(int*)held[0] = 1;",
    };

    // Writes that have no translation for another reason: a method of a struct reached through a cast or a read-only
    // pointer, and a fixed statement over a span.
    public static TheoryData<string> UnsupportedCases() => new()
    {
        "((Holder*)(byte*)input)->Set();",
        "result[0] = Read((Holder*)result); static int Read([CudaReadOnly] Holder* p) => p->Get();",
        "ReadOnlySpan<int> t = new ReadOnlySpan<int>(result, 4); fixed (int* p = t) p[0] = 1;",
        "ReadOnlySpan<int> t = new ReadOnlySpan<int>(result, 4); fixed (int* p = &t[1]) Write(p); static void Write(int* p) => *p = 1;",
        "result[0] = Read((Holder*)(byte*)input); static int Read([CudaReadOnly] Holder* p) => p->Get();",
    };

    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void TranspileRefusesAWriteToReadOnlyMemory(string body) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Source(body)), "CS2CUDA031");

    [Theory]
    [MemberData(nameof(UnsupportedCases))]
    public void TranspileRefusesAUseOfReadOnlyMemoryThatHasNoTranslation(string body) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(Source(body)), "CS2CUDA005");

    // The frame of the translated cases around another body.
    private static string Source(string body) =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"].Replace("{{C#}}", body, StringComparison.Ordinal);
}
