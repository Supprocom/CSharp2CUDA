using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Memory reached through a [CudaReadOnly] parameter or a ReadOnlySpan is not
// written and does not become a writable pointer or span.
public sealed class CudaReadOnlyWriteTests
{
    private const string Pairs = nameof(CudaReadOnlyWriteTests);

    private const string Types =
        "internal unsafe struct Holder { public int* P; public int X; public void Put() => P[0] = 1; public void Set() => X = 1; " +
        "public int Get() => X; public readonly int Peek() => X; } " +
        "internal unsafe struct Box { public int* P; public Box(int* p) { P = p; } }";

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

    public static TheoryData<string, string> AcceptedCases() => new()
    {
        { "read_only_parameter_to_a_read_only_parameter", "result[0] = Read(input); static int Read([CudaReadOnly] int* p) => p[0];" },
        { "read_through_a_cast", "byte* q = (byte*)input; result[0] = q[0];" },
        { "cast_passed_on_and_only_read", "result[0] = Read((byte*)input); static int Read(byte* p) => p[0];" },
        { "value_copied_and_changed", "int v = input[0]; v++; result[0] = v;" },
        { "pointer_bound_again_before_the_write", "int* p = (int*)(byte*)input; p = result; p[0] = 1;" },
        { "write_beside_a_read_only_view_of_the_same_memory", "Run(result, result); static void Run([CudaReadOnly] int* q, int* w) { w[1] = q[0]; w[0] = 2; }" },
        { "write_beside_a_read_only_span_of_the_same_memory", "ReadOnlySpan<int> t = new ReadOnlySpan<int>(result, 4); result[0] = t[1]; result[1] = 3;" },
        { "read_only_span_copied_to_a_writable_one", "new ReadOnlySpan<int>(result, 4).CopyTo(new Span<int>(result + 4, 4));" },
        { "struct_copied_from_read_only_memory_and_changed", "Holder h = *(Holder*)(byte*)input; h.Set(); result[0] = h.X;" },
        { "readonly_method_through_a_read_only_pointer", "result[0] = Read((Holder*)result); static int Read([CudaReadOnly] Holder* p) => (*p).Peek();" },
        { "readonly_method_of_a_read_only_element", "result[0] = Read((Holder*)result); static int Read([CudaReadOnly] Holder* p) => p[1].Peek();" },
    };

    [Theory]
    [MemberData(nameof(RefusedCases))]
    public void TranspileRefusesAWriteToReadOnlyMemory(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Theory]
    [MemberData(nameof(UnsupportedCases))]
    public void TranspileRefusesAUseOfReadOnlyMemoryThatHasNoTranslation(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [MemberData(nameof(AcceptedCases))]
    public void TranslatesAUseThatOnlyReads(string name, string body)
    {
        CudaTranslationPairs.AssertPair(Pairs, name, body, CudaTestCompiler.Transpile(Source(body)));
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, Source("{{body}}"));
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, AcceptedCases().Select(static row => (string)row[0]));
    }

    private static string Source(string body) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        {{Types}}

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            [CudaGlobal(Name = "k")]
            private static void K([CudaReadOnly] int* input, int* result)
            {
                int a = result[2];
                {{body}}
            }
        }
        """;
}
