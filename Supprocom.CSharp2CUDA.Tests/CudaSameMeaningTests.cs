using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Forms that were accepted and meant something else on the GPU.
// Translations/CudaSameMeaningTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaSameMeaningTests
{
    private const string Pairs = nameof(CudaSameMeaningTests);

    public static TheoryData<string> Cases => CudaTranslationPairs.Cases(Pairs);

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranslatesToTheExpectedCuda(string name) => CudaTranslationPairs.AssertPair(Pairs, name);

    private const string Gate =
        "internal readonly record struct Gate(int V) { " +
        "public static bool operator true(Gate x) => x.V > 0; " +
        "public static bool operator false(Gate x) => x.V <= 0; " +
        "public static Gate operator &(Gate x, Gate y) => new(x.V & y.V); " +
        "public static Gate operator |(Gate x, Gate y) => new(x.V | y.V); }";

    private const string Truth =
        "internal readonly record struct Truth(int V) { " +
        "public static bool operator true(Truth x) => x.V > 0; " +
        "public static bool operator false(Truth x) => x.V <= 0; " +
        "public static Truth operator &(Truth x, Truth y) => new(x.V & y.V); }";

    private const string Held = "internal unsafe struct Held { public fixed int Values[4]; }";

    private const string Spanned =
        "internal readonly record struct Spanned(int X) " +
        "{ public void Deconstruct(out System.Span<int> v, out int y) { v = default; y = X; } }";

    // Forms that were accepted with another meaning and are refused.
    [Theory]
    // PTX has atomics for global and shared memory only.
    [InlineData("int x = 0; atomicAdd(ref x, 1); return x;")]
    [InlineData("ulong x = 0; atomicAdd(ref x, 1UL); return (int)x;")]
    [InlineData("atomicAdd(ref a, 1); return a;")]
    [InlineData("Item x = default; atomicAdd(ref x.A, 1); return x.A;")]
    [InlineData("Item x = default; atomicExch(ref x.A, 1); return x.A;")]
    [InlineData("int* s = stackalloc int[2]; atomicAdd(ref s[1], 1); return s[1];")]
    [InlineData("int* s = stackalloc int[2]; atomicCAS(ref *(s + 1), 0, 1); return s[1];")]
    [InlineData("Buffered x = default; atomicAdd(ref x.V[0], 1); return 0;")]
    // User logic operators and spans of a stack allocation.
    [InlineData("return Use(stackalloc int[4]) + a; static int Use(Span<int> s) => s.Length * 10;", Gate)]
    [InlineData("return Use(stackalloc int[] { a, b }); static int Use(Span<int> s) => s[0] * 10 + s[1];", Gate)]
    [InlineData("Span<int> s = a > 0 ? stackalloc int[4] : stackalloc int[8]; return s.Length * 100 + s[0] + a;", Gate)]
    [InlineData("int calls = 0; var y = new Gate(a) && Touch(&calls, b); return calls * 1000 + y.V; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }", Gate)]
    [InlineData("int calls = 0; var y = new Gate(a) || Touch(&calls, b); return calls * 1000 + y.V; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }", Gate)]
    [InlineData("int calls = 0; int r = 0; if (new Gate(a) && Touch(&calls, b)) r = 1; return calls * 1000 + r; static Gate Touch(int* c, int v) { (*c)++; return new Gate(v); }", Gate)]
    // Without the two operators the same type is translated, and x & y with it.
    [InlineData("Truth x = new(a); Truth y = x && x; return y.V;", Truth)]
    [InlineData("Truth x = new(a); if (x) return 1; return 0;", Truth)]
    // Ordering of two fixed buffer members.
    [InlineData("Held x = default; Held y = x; return x.Values < y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return x.Values <= y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return (byte*)x.Values < (byte*)y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return (byte*)x.Values >= (byte*)y.Values ? 1 : 0;", Held)]
    // A Deconstruct that gives out a view.
    [InlineData("Spanned s = new(a); (_, int y) = s; return y;", Spanned)]
    // The array is taken whole, so no member can be copied to a local.
    [InlineData("PackedBuffered h = default; return Use(&h); static int Use(PackedBuffered* p) { var s = new Span<int>(p->V, 2); return s[0]; }")]
    public void TranspileRefuses(string body, string types = "") =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(ModuleSource(body, types)), "CS2CUDA005");

    [Fact]
    public void TranspileAcceptsAnAtomicOnASharedVariable()
    {
        var source = ModuleSource("return a;").Replace(
            "result[0] = Case(input[0], input[1]);",
            "ref int c = ref shared<int>(\"c_shared\"); atomicAdd(ref c, 1); result[0] = c;",
            StringComparison.Ordinal);

        CudaTestCompiler.Translate(source);
    }

    // On the path where the condition is false the atomic is still on the stack.
    [Theory]
    [InlineData("if (a > 0) s = cells;", false)]
    [InlineData("s = cells;", true)]
    public void TranspileAcceptsAnAtomicThroughAStackPointerOnlyWhenItIsSurelyAssignedAgain(string assignment, bool accepted)
    {
        var source = ModuleSource(
                $"int* s = stackalloc int[4]; s[0] = 0; {assignment} atomicAdd(ref s[0], 1); return s[0];")
            .Replace("Case(int a, int b)", "Case(int* cells, int a, int b)", StringComparison.Ordinal)
            .Replace(
                "result[0] = Case(input[0], input[1]);",
                "result[0] = Case(input, input[0], input[1]);",
                StringComparison.Ordinal);

        if (accepted)
            CudaTestCompiler.Translate(source);
        else
            CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(source), "CS2CUDA005");
    }

    [Theory]
    [InlineData("Table[0] = 1; return 0;", "")]
    [InlineData("Table[a & 3] += 1; return 0;", "")]
    [InlineData("int x = 0; (a > 0 ? ref Table[0] : ref x) = 1; return x;", "")]
    [InlineData("ref int r = ref Table[0]; r = 5; return 0;", "")]
    [InlineData("int x = 0; ref int r = ref x; for (int k = 0; k < 2; k++) { r = 5; r = ref Table[1]; } return x;", "")]
    [InlineData("ref int r = ref Table[0]; Set(ref r); return 0; static void Set(ref int v) => v = 5;", "")]
    [InlineData("int[] t = Table; ref int r = ref t[0]; r++; return 0;", "")]
    [InlineData("First() = 5; return 0; ref int First() => ref Table[0];", "")]
    [InlineData("Outer(1) += 5; return 0; ref int Outer(int n) { if (n > 0) return ref Inner(); return ref Table[0]; } ref int Inner() => ref Table[1];", "")]
    [InlineData("ref int r = ref Pick(a); r = 5; return 0; ref int Pick(int n) => ref Inner(); ref int Inner() => ref Table[2];", "")]
    [InlineData("Set(ref Table[0]); return 0; static void Set(ref int v) => v = 5;", "")]
    [InlineData("Outer(ref Table[0]); return 0; static void Outer(ref int v) => Inner(ref v); static void Inner(ref int w) => w = 5;", "")]
    [InlineData("Set(out Table[0]); return 0; static void Set(out int v) => v = 5;", "")]
    [InlineData("Set(ref Table[0]); return 0; static void Set(ref int v) { ref int q = ref v; q = 5; }", "")]
    [InlineData("return Table[0];", "static MeaningModule() { Table[0] = 7; }")]
    [InlineData("return Table[0];", "static MeaningModule() { Table = [1, 2, 3, 4]; }")]
    [InlineData("return Table[0];", "public static void Change(int i) => Table[i]++;")]
    [InlineData("return Table[0];", "public static void Change() { var t = MeaningModule.Table; (t[0], t[1]) = (t[1], t[0]); }")]
    [InlineData("return Table[0];", "public static void Change() => Array.Fill(Table, 1);")]
    [InlineData("return Table[0];", "public static void Change() { ref int r = ref Table[0]; r = 5; }")]
    public void TranspileRefusesAWriteToAConstantTable(string body, string members) =>
        CudaTestCompiler.AssertRefused(
            CudaTestCompiler.Transpile(ModuleSource(body, members: members)),
            "CS2CUDA020");

    [Fact]
    public void TranspileAcceptsManagedCodeThatOnlyReadsAConstantTable()
    {
        CudaTestCompiler.Translate(ModuleSource(
            "return Table[0];",
            members: """
                public static int Sum()
                {
                    var t = Table;
                    ref readonly int first = ref Table[0];
                    ref int second = ref Table[1];
                    var span = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(ref Table[0], 4);
                    fixed (int* p = &Table[0])
                        return first + second + span[2] + p[3] + t[1] + Table.Length;
                }
                """));
    }

    [Theory]
    [InlineData("Held x = default; Held y = x; return x.Values == y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return x.Values != y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return (byte*)x.Values == (byte*)y.Values ? 1 : 0;", Held)]
    [InlineData("Held x = default; Held y = x; return (void*)x.Values != y.Values ? 1 : 0;", Held)]
    // The device holds the elements in the structure, so a loop over them compares a member with another pointer.
    [InlineData(
        "Held x = default; int n = 0; for (int* p = x.Values; p != x.Values + 4; p++) { *p = a + n; n++; } " +
        "int* first = x.Values; return first == x.Values ? n : 0;",
        Held)]
    // The row "m.In.Slot()" below is refused for the address, not for [UnscopedRef]
    // or the ref return: aligned, it is accepted.
    [InlineData(
        "Aligned m = default; ref readonly int r = ref m.In.Slot(); return r;",
        "internal struct Aligned { public byte Head; public Mover In; }")]
    public void TranspileAccepts(string body, string types) => CudaTestCompiler.Translate(ModuleSource(body, types));

    // A record cannot declare a pointer field.
    [Fact]
    public void TheCompilerRefusesAPointerFieldInARecord()
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(
            "return 0;",
            "internal readonly unsafe record struct R(int X) { public readonly int* Items; }"));

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static diagnostic => string.Equals(diagnostic.Id, "CS8908", StringComparison.Ordinal));
    }

    // No pointer to a misaligned member may leave the expression: an access through it is undefined on the device.
    [Theory]
    [InlineData("Tight t = default; Set(ref t.B); return 0; static void Set(ref long v) => v = 1;")]
    [InlineData("Tight t = default; Set(out t.B); return 0; static void Set(out long v) => v = 1;")]
    [InlineData("Tight t = default; ref long r = ref t.B; r = 1; return 0;")]
    [InlineData("Tight t = default; Tight* p = &t; Pick(p) = 1; return 0; static ref long Pick(Tight* q) => ref q->B;")]
    [InlineData("Tight t = default; long* q = &t.B; *q = 1; return 0;")]
    [InlineData("Framed f = default; Pair* q = &f.In; return q->A;")]
    [InlineData("Moved m = default; m.In.Bump(); return 0;")]
    [InlineData("Moved m = default; Moved* q = &m; q->In.P = 3; return 0;")]
    [InlineData("Framed f = default; atomicAdd(ref f.In.A, 1); return 0;")]
    [InlineData("Framed f = default; int y; default(Bumping).Deconstruct(out f.In.A, out y); return y;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; ref int r = ref p->V[0]; r = 1; return 0;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; int* q = &p->V[0]; return *q;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; Set(ref p->V[a & 1]); return 0; static void Set(ref int v) => v = 1;")]
    [InlineData("PackedBuffered h = default; PackedBuffered* p = &h; atomicAdd(ref p->V[0], 1); return 0;")]
    [InlineData("PackedCells c = default; PackedCells* p = &c; foreach (ref var item in p->Items) item.X = 1; return 0;")]
    [InlineData("Tight t = default; return (int)F(in t.B, &t); static long F(in long v, Tight* p) { p->B = 5; return v; }")]
    [InlineData("Tight t = default; return (int)G(in t.B, t.B = 5); static long G(in long v, long w) { return v + w; }")]
    [InlineData("Moved m = default; Moved* q = &m; return m.In.Write(q);")]
    [InlineData("Tight t = default; ref readonly long r = ref F(in t.B); t.B = 5; return (int)r; static ref readonly long F(in long v) => ref v;")]
    [InlineData("Moved m = default; ref readonly int r = ref m.In.Slot(); return r;")]
    public void TranspileRefusesAPointerToAMisalignedMember(string body) =>
        CudaTestCompiler.AssertRefused(CudaTestCompiler.Transpile(ModuleSource(body)), "CS2CUDA064");

    // A pointer to the misaligned holder would claim the holder's alignment, so the whole path is written as members.
    [Fact]
    public void TranspileWritesAMemberOfAMisalignedStructAsAMemberPath()
    {
        var cuda = CudaTestCompiler.Translate(
            ModuleSource("Framed f = default; Framed* q = &f; q->In.B = a; return f.In.B;"));

        CudaTestCompiler.AssertContains(cuda, "->In).B = ");
    }

    // C++ leaves the order of function arguments unspecified, so a read before an impure call must be pinned first.
    [Theory]
    [InlineData("int calls = 0; Flag f = new Flag(a, &calls); return calls + TestFlag(f); static int TestFlag(Flag x) { if (!x) return 7; return 5; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByRefLocal(c); static int ByRefLocal(Counting h) { ref int v = ref h.Q[0]; v = v + 5; return 1; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByConstructor(c); static int ByConstructor(Counting h) { var w = new Writer(h.Q); return w.V; }")]
    [InlineData("Pair s = default; Counting c = new Counting { Q = &s.A }; return s.A + ByGetter(c); static int ByGetter(Counting h) { return h.Next; }")]
    public void TranspilePinsAnOperandReadBeforeACallThatWritesThroughAStructParameter(string body)
    {
        var cuda = CudaTestCompiler.Translate(ModuleSource(body));

        Assert.DoesNotContain("return csharp2cuda_i32_add(calls,", cuda, StringComparison.Ordinal);
        Assert.DoesNotContain("return csharp2cuda_i32_add((s).A,", cuda, StringComparison.Ordinal);
    }

    // The frame of the translated cases, with other types, members before Case, and another body.
    private static string ModuleSource(string body, string types = "", string members = "") =>
        CudaTranslationPairs.Read(Pairs)["frame"]["C#"]
            .Replace("{{types}}", types, StringComparison.Ordinal)
            .Replace(
                "\n\n    public static int Case(",
                $"\n{members}\n    public static int Case(",
                StringComparison.Ordinal)
            .Replace("{{C#}}", body, StringComparison.Ordinal);
}
