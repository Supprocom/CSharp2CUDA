using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// PTX has atomics for global and shared memory only, so an atomic that can reach a thread's own memory is refused.
public sealed class CudaAtomicTargetTests
{
    private const string Pairs = nameof(CudaAtomicTargetTests);

    private const string Add = "static void Add(int* p) => Cuda.AtomicAdd(ref p[0], 1); ";

    private const string Types =
        "internal unsafe struct Holder { public int* P; public int* Q; public int* First => P; " +
        "public void Point(int* p) => P = p; public readonly void Bump() => Cuda.AtomicAdd(ref P[0], 1); " +
        "public int* Slot { set => P = value; } " +
        "public static implicit operator int*(Holder h) => h.P; public static int* operator +(Holder h, int i) => h.P + i; } " +
        "internal unsafe struct Made { public int* P; public Made(int* p) { P = p; } } internal struct Nest { public Holder Inner; } " +
        "internal struct Item { public int A; public void Hit() => Cuda.AtomicAdd(ref A, 1); } " +
        "internal unsafe struct Buffered { [CudaInlineArray(4)] public int* V; }";

    public static TheoryData<string> RefusedCases() => new()
    {
        "Span<int> s = stackalloc int[2]; Cuda.AtomicAdd(ref s[0], 1); return s[0];",
        "int* s = stackalloc int[2]; int* p = s + 1; Cuda.AtomicAdd(ref *p, 1); return s[1];",
        "int* s = stackalloc int[2]; Add(s); return s[0]; " + Add,
        "int x = a; ref int r = ref x; Cuda.AtomicAdd(ref r, 1); return x;",
        "int x = a; int* p = &x; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = a; Bump(ref x); return x; static void Bump(ref int v) => Cuda.AtomicAdd(ref v, 1);",
        "int* s = stackalloc int[2]; int* t = s; Cuda.AtomicAdd(ref t[0], 1); return s[0];",
        "Span<int> s = stackalloc int[2]; Cuda.AtomicExchange(ref s[1], a); return s[1];",
        "int* s = stackalloc int[2]; int* p = a > 0 ? cells : s; Cuda.AtomicAdd(ref *p, 1); return 0;",
        "int x = 0; Cuda.AtomicAdd(ref (a > 0 ? ref cells[0] : ref x), 1); return x;",
        "int x = 0; ref int r = ref cells[0]; r = ref x; Cuda.AtomicAdd(ref r, 1); return x;",
        "int* s = stackalloc int[2]; Cuda.AtomicAdd(ref *(int*)(byte*)s, 1); return 0;",
        "int* s = stackalloc int[2]; long n = (long)s + 4; Cuda.AtomicAdd(ref *(int*)n, 1); return 0;",
        "int* s = stackalloc int[2]; int* p = cells; p = s; p++; Cuda.AtomicAdd(ref *p, 1); return 0;",
        "int* s = stackalloc int[2]; int* p = cells; p = s; p += 1; Cuda.AtomicAdd(ref *p, 1); return 0;",
        "Span<int> s = stackalloc int[4]; Span<int> t = s.Slice(1); Cuda.AtomicAdd(ref t[0], 1); return 0;",
        "Span<int> s = stackalloc int[4]; var t = s[1..]; Cuda.AtomicAdd(ref t[^1], 1); return 0;",
        "Span<int> s = stackalloc int[4]; ReadOnlySpan<int> t = s; fixed (int* p = t) Cuda.AtomicAdd(ref p[0], 1); return 0;",
        "Span<int> s = stackalloc int[4]; fixed (int* p = s) Cuda.AtomicAdd(ref *p, 1); return 0;",
        "Span<int> s = stackalloc int[4]; fixed (int* p = &s[1]) Cuda.AtomicAdd(ref *p, 1); return 0;",
        "Span<int> s = [1, 2]; Cuda.AtomicAdd(ref s[0], 1); return 0;",
        "int* s = stackalloc int[2]; foreach (ref int v in new Span<int>(s, 2)) Cuda.AtomicAdd(ref v, 1); return 0;",
        "int x = 0; Span<int> s = new Span<int>(&x, 1); Cuda.AtomicAdd(ref s[0], 1); return x;",
        "int x = 0; Outer(&x); return x; static void Outer(int* p) => Middle(p); static void Middle(int* p) => Add(p); " + Add,
        "int x = 0; Point(out int* p, &x); Cuda.AtomicAdd(ref *p, 1); return x; static void Point(out int* r, int* v) => r = v;",
        "int x = 0; int* p = cells; Point(ref p, &x); Cuda.AtomicAdd(ref *p, 1); return x; static void Point(ref int* r, int* v) => r = v;",
        "int x = 0; int* p = cells; Read(in p); Cuda.AtomicAdd(ref *p, 1); p = &x; Read(in p); return x; static void Read(in int* r) => Cuda.AtomicAdd(ref *r, 1);",
        "int x = 0; Cuda.AtomicAdd(ref Same(ref x), 1); return x; static ref int Same(ref int v) => ref v;",
        "int* s = stackalloc int[2]; ref int r = ref At(s); Cuda.AtomicAdd(ref r, 1); return 0; static ref int At(int* p) => ref p[1];",
        "int* s = stackalloc int[2]; int* p = Id(s); Cuda.AtomicAdd(ref *p, 1); return 0; static int* Id(int* p) => p;",
        "int* p = Own(); Cuda.AtomicAdd(ref *p, 1); return 0; static int* Own() { int x = 0; int* q = &x; return q; }",
        "int x = 0; Holder h = default; h.P = &x; Cuda.AtomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = new Holder { P = &x }; Holder g = h; Cuda.AtomicAdd(ref *g.First, 1); return x;",
        "int x = 0; Holder h = default; h.Point(&x); h.Bump(); return x;",
        "int x = 0; Holder h = default; Holder* p = &h; p->Q = &x; Cuda.AtomicAdd(ref *h.Q, 1); return x;",
        "Item x = default; Item* p = &x; Cuda.AtomicAdd(ref p->A, 1); return x.A;",
        "Item x = default; Bump(x); return 0; static void Bump(Item item) => Cuda.AtomicAdd(ref item.A, 1);",
        "Buffered x = default; int* p = x.V; Cuda.AtomicAdd(ref p[1], 1); return 0;",
        "Buffered x = default; Add(x.V); return 0; " + Add,
        "int x = 0; void Bump() => Cuda.AtomicAdd(ref x, 1); Bump(); return x;",
        "int* s = stackalloc int[2]; int* p = cells; void Move() => p = s; Move(); Cuda.AtomicAdd(ref *p, 1); return 0;",
        "int* s = stackalloc int[2]; ((Action)(() => Cuda.AtomicAdd(ref s[0], 1)))(); return 0;",
        "int* s = stackalloc int[4]; s[0] = 0; if (a > 0) s = cells; Cuda.AtomicAdd(ref s[0], 1); return s[0];",
        "int x = 0; int* p = cells; for (int k = 0; k < b; k++) { Cuda.AtomicAdd(ref *p, 1); p = &x; } return x;",
        "int x = 0; int* p = cells; int k = 0; while (k < b) { if (k == 1) { p = &x; break; } k++; } Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = cells; switch (a) { case 0: p = &x; goto case 1; case 1: Cuda.AtomicAdd(ref *p, 1); break; } return x;",
        "int x = 0; int* p = cells; int** pp = &p; *pp = &x; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = &x; int* q = cells; int** pp = a > 0 ? &p : &q; *pp = cells; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; table[0] = &x; Cuda.AtomicAdd(ref *table[0], 1); return x;",
        "int x = 0; long* slot = (long*)cells; Cuda.VolatileStore((ulong*)slot, (ulong)&x); Cuda.AtomicAdd(ref *(int*)*slot, 1); return x;",
        "int** s = stackalloc int*[2]; int x = 0; s[1] = &x; Cuda.AtomicAdd(ref *s[a], 1); return x;",
    };

    // Ways an address can take that are not a plain assignment.
    public static TheoryData<string> IndirectCases() => new()
    {
        "int x = 0; Made h = new Made(&x); Cuda.AtomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; Cuda.AtomicAdd(ref h.First[0], 1); return x;",
        "int x = 0; Holder h = default; h.Slot = &x; Cuda.AtomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; int* p = h; Cuda.AtomicAdd(ref p[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; int* p = h + 1; Cuda.AtomicAdd(ref p[0], 1); return x;",
        "Item x = default; x.Hit(); return x.A;",
        "Nest n = default; int x = 0; n.Inner.P = &x; Cuda.AtomicAdd(ref *n.Inner.P, 1); return x;",
        "int x = 0; int* p = cells; int* q = cells; for (int k = 0; k < b; k++) { Cuda.AtomicAdd(ref *p, 1); p = q; q = &x; } return x;",
        "int x = 0; int* p = cells; *(long*)&p = (long)&x; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; ref int At() => ref x; Cuda.AtomicAdd(ref At(), 1); return x;",
        "int x = 0; long* slot = (long*)cells; long old = Cuda.AtomicExchange(ref slot[0], (long)&x); Cuda.AtomicAdd(ref *(int*)slot[0], 1); return x;",
        "int x = 0; (long N, int M) t = ((long)&x, 1); Cuda.AtomicAdd(ref *(int*)t.N, 1); return x;",
        "int x = 0; Span<int> s = Cuda.Array<int>(&x, 1); Cuda.AtomicAdd(ref s[0], 1); return x;",
        "int x = 0; Holder h = Make(&x); Cuda.AtomicAdd(ref *h.P, 1); return x; static Holder Make(int* p) { Holder made = default; made.P = p; return made; }",
        "int x = 0; int* p = cells; p = p == cells ? &x : p; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = cells; bool moved = a > 0 && (p = &x) != null; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; Span<int> s = new Span<int>(cells, 8); if (a > 0) s = new Span<int>(&x, 1); foreach (ref int v in s) Cuda.AtomicAdd(ref v, 1); return x;",
        "int x = 0; int* p = cells; int** pp = stackalloc int*[2]; pp[0] = &x; p = pp[a & 1]; Cuda.AtomicAdd(ref *p, 1); return x;",
        "int x = 0; Holder h = default; int** where = &h.Q; *where = &x; Cuda.AtomicAdd(ref *h.Q, 1); return x;",
    };

    [Theory]
    [MemberData(nameof(RefusedCases))]
    [MemberData(nameof(IndirectCases))]
    public void TranspileRefusesAnAtomicThatCanReachTheThreadsOwnMemory(string body)
    {
        var result = CudaTestCompiler.Transpile(Source(body));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Theory]
    [InlineData("int[] v = new int[4]; Cuda.AtomicAdd(ref v[1], 1); result[0] = v[1];")]
    [InlineData("int[] v = [1, 2]; Span<int> s = v.AsSpan(); Cuda.AtomicAdd(ref s[1], 1); result[0] = v[1];")]
    public void TranspileRefusesAnAtomicOnAKernelsOwnMemory(string kernel)
    {
        var result = CudaTestCompiler.Transpile(Source("return 0;", kernel));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    public static TheoryData<string, string, string> AcceptedCases() => new()
    {
        { "kernel_parameter_through_a_call", "Add(cells); Add(cells + 1); return cells[0]; " + Add, "" },
        { "shared_array_and_shared_variable", "return 0;", "int* s = Cuda.SharedArray<int>(2); int c = Cuda.Shared<int>(); ref int r = ref c; Cuda.AtomicAdd(ref s[1], 1); Cuda.AtomicAdd(ref r, 1); result[1] = c;" },
        { "dynamic_shared_view", "return 0;", "byte* storage = Cuda.DynamicSharedBytes(4); int* v = Cuda.DynamicSharedView<int>(storage, 0UL); Cuda.AtomicAdd(ref v[input[0]], 1); result[1] = v[0];" },
        { "span_elements_of_shared_memory", "Span<int> s = new Span<int>(cells, 8); foreach (ref int v in s) Cuda.AtomicAdd(ref v, 1); return 0;", "" },
        { "span_over_shared_memory", "Span<int> s = new Span<int>(cells, 8); Span<int> t = s.Slice(1); Cuda.AtomicAdd(ref t[0], 1); return t[0];", "" },
        { "stack_pointer_assigned_again", "int* s = stackalloc int[4]; s[0] = 0; s = cells; Cuda.AtomicAdd(ref s[0], 1); return s[0];", "" },
        { "stack_pointer_assigned_again_on_both_paths", "int* s = stackalloc int[4]; if (a > 0) s = cells; else s = cells + 1; Cuda.AtomicAdd(ref s[0], 1); return s[0];", "" },
        { "stack_pointer_assigned_again_through_a_ref_parameter", "int* s = stackalloc int[4]; Point(ref s, cells); Cuda.AtomicAdd(ref s[0], 1); return s[0]; static void Point(ref int* r, int* v) => r = v;", "" },
        { "ref_local_bound_again", "int x = 0; ref int r = ref x; r = ref cells[0]; Cuda.AtomicAdd(ref r, 1); return x;", "" },
        { "other_member_holds_the_stack_pointer", "int x = a; Holder h = default; h.P = cells; h.Q = &x; Cuda.AtomicAdd(ref h.P[0], 1); return h.Q[0];", "" },
        { "method_called_with_both_kinds", "int* s = stackalloc int[2]; int* own = Id(s); Cuda.AtomicAdd(ref *Id(cells), 1); return *own; static int* Id(int* p) => p;", "" },
        { "pointer_loaded_from_shared_memory", "table[0] = cells; Cuda.AtomicAdd(ref *table[0], 1); return 0;", "" },
        { "offset_computed_from_stack_pointers", "int* s = stackalloc int[4]; s[0] = a; int* end = s + 2; long n = ((long)end - (long)s) / 4; Cuda.AtomicAdd(ref cells[n], 1); int* p = cells + n; Cuda.AtomicAdd(ref *p, s[0]); return 0;", "" },
        { "local_function_captures_shared_memory", "int* p = cells; void Bump() => Cuda.AtomicAdd(ref p[0], 1); Bump(); return p[0];", "" },
    };

    [Theory]
    [MemberData(nameof(AcceptedCases))]
    public void TranslatesAnAtomicOnSharedOrGlobalMemory(string name, string body, string kernel)
    {
        ArgumentNullException.ThrowIfNull(body);

        var module = Source(body, kernel);

        CudaTranslationPairs.AssertPair(Pairs, name, body + "\n" + kernel, CudaTestCompiler.Transpile(module));
    }

    // Recursion has no translation, whatever it passes on.
    [Fact]
    public void TranspileRefusesRecursionThatPassesAStackPointerOn()
    {
        var result = CudaTestCompiler.Transpile(Source(
            "int x = 0; Down(&x, a); return x; static void Down(int* p, int n) { if (n > 0) Down(p, n - 1); else Cuda.AtomicAdd(ref *p, 1); }"));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA027");
    }

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, Source("{{body}}"));
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, AcceptedCases().Select(static row => (string)row[0]));
    }

    private static string Source(string body, string kernel = "") => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        {{Types}}

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            public static int Case(int* cells, int** table, int a, int b)
            {
                {{body}}
            }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* result)
            {
                int* cells = Cuda.SharedArray<int>(8);
                long* table = Cuda.SharedArray<long>(2);
                result[0] = Case(cells, (int**)table, input[0], input[1]);
                {{kernel}}
            }
        }
        """;
}
