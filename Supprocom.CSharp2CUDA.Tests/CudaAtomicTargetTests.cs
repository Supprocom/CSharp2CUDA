using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// PTX has atomics for global and shared memory only, so an atomic that can reach a thread's own memory is refused.
public sealed class CudaAtomicTargetTests
{
    private const string Pairs = nameof(CudaAtomicTargetTests);

    private const string Add = "static void Add(int* p) => atomicAdd(ref p[0], 1); ";

    private const string Types =
        "internal unsafe struct Holder { public int* P; public int* Q; public int* First => P; " +
        "public void Point(int* p) => P = p; public readonly void Bump() => atomicAdd(ref P[0], 1); " +
        "public int* Slot { set => P = value; } " +
        "public static implicit operator int*(Holder h) => h.P; public static int* operator +(Holder h, int i) => h.P + i; } " +
        "internal unsafe struct Made { public int* P; public Made(int* p) { P = p; } } internal struct Nest { public Holder Inner; } " +
        "internal struct Item { public int A; public void Hit() => atomicAdd(ref A, 1); } " +
        "internal unsafe struct Buffered { public fixed int V[4]; }";

    public static TheoryData<string> RefusedCases() => new()
    {
        "Span<int> s = stackalloc int[2]; atomicAdd(ref s[0], 1); return s[0];",
        "int* s = stackalloc int[2]; int* p = s + 1; atomicAdd(ref *p, 1); return s[1];",
        "int* s = stackalloc int[2]; Add(s); return s[0]; " + Add,
        "int x = a; ref int r = ref x; atomicAdd(ref r, 1); return x;",
        "int x = a; int* p = &x; atomicAdd(ref *p, 1); return x;",
        "int x = a; Bump(ref x); return x; static void Bump(ref int v) => atomicAdd(ref v, 1);",
        "int* s = stackalloc int[2]; int* t = s; atomicAdd(ref t[0], 1); return s[0];",
        "Span<int> s = stackalloc int[2]; atomicExch(ref s[1], a); return s[1];",
        "int* s = stackalloc int[2]; int* p = a > 0 ? cells : s; atomicAdd(ref *p, 1); return 0;",
        "int x = 0; atomicAdd(ref (a > 0 ? ref cells[0] : ref x), 1); return x;",
        "int x = 0; ref int r = ref cells[0]; r = ref x; atomicAdd(ref r, 1); return x;",
        "int* s = stackalloc int[2]; atomicAdd(ref *(int*)(byte*)s, 1); return 0;",
        "int* s = stackalloc int[2]; long n = (long)s + 4; atomicAdd(ref *(int*)n, 1); return 0;",
        "int* s = stackalloc int[2]; int* p = cells; p = s; p++; atomicAdd(ref *p, 1); return 0;",
        "int* s = stackalloc int[2]; int* p = cells; p = s; p += 1; atomicAdd(ref *p, 1); return 0;",
        "Span<int> s = stackalloc int[4]; Span<int> t = s.Slice(1); atomicAdd(ref t[0], 1); return 0;",
        "Span<int> s = stackalloc int[4]; var t = s[1..]; atomicAdd(ref t[^1], 1); return 0;",
        "Span<int> s = stackalloc int[4]; ReadOnlySpan<int> t = s; fixed (int* p = t) atomicAdd(ref p[0], 1); return 0;",
        "Span<int> s = stackalloc int[4]; fixed (int* p = s) atomicAdd(ref *p, 1); return 0;",
        "Span<int> s = stackalloc int[4]; fixed (int* p = &s[1]) atomicAdd(ref *p, 1); return 0;",
        "Span<int> s = [1, 2]; atomicAdd(ref s[0], 1); return 0;",
        "int* s = stackalloc int[2]; foreach (ref int v in new Span<int>(s, 2)) atomicAdd(ref v, 1); return 0;",
        "int x = 0; Span<int> s = new Span<int>(&x, 1); atomicAdd(ref s[0], 1); return x;",
        "int x = 0; Outer(&x); return x; static void Outer(int* p) => Middle(p); static void Middle(int* p) => Add(p); " + Add,
        "int x = 0; Point(out int* p, &x); atomicAdd(ref *p, 1); return x; static void Point(out int* r, int* v) => r = v;",
        "int x = 0; int* p = cells; Point(ref p, &x); atomicAdd(ref *p, 1); return x; static void Point(ref int* r, int* v) => r = v;",
        "int x = 0; int* p = cells; Read(in p); atomicAdd(ref *p, 1); p = &x; Read(in p); return x; static void Read(in int* r) => atomicAdd(ref *r, 1);",
        "int x = 0; atomicAdd(ref Same(ref x), 1); return x; static ref int Same(ref int v) => ref v;",
        "int* s = stackalloc int[2]; ref int r = ref At(s); atomicAdd(ref r, 1); return 0; static ref int At(int* p) => ref p[1];",
        "int* s = stackalloc int[2]; int* p = Id(s); atomicAdd(ref *p, 1); return 0; static int* Id(int* p) => p;",
        "int* p = Own(); atomicAdd(ref *p, 1); return 0; static int* Own() { int x = 0; int* q = &x; return q; }",
        "int x = 0; Holder h = default; h.P = &x; atomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = new Holder { P = &x }; Holder g = h; atomicAdd(ref *g.First, 1); return x;",
        "int x = 0; Holder h = default; h.Point(&x); h.Bump(); return x;",
        "int x = 0; Holder h = default; Holder* p = &h; p->Q = &x; atomicAdd(ref *h.Q, 1); return x;",
        "Item x = default; Item* p = &x; atomicAdd(ref p->A, 1); return x.A;",
        "Item x = default; Bump(x); return 0; static void Bump(Item item) => atomicAdd(ref item.A, 1);",
        "Buffered x = default; int* p = x.V; atomicAdd(ref p[1], 1); return 0;",
        "Buffered x = default; Add(x.V); return 0; " + Add,
        "int x = 0; void Bump() => atomicAdd(ref x, 1); Bump(); return x;",
        "int* s = stackalloc int[2]; int* p = cells; void Move() => p = s; Move(); atomicAdd(ref *p, 1); return 0;",
        "int* s = stackalloc int[2]; ((Action)(() => atomicAdd(ref s[0], 1)))(); return 0;",
        "int* s = stackalloc int[4]; s[0] = 0; if (a > 0) s = cells; atomicAdd(ref s[0], 1); return s[0];",
        "int x = 0; int* p = cells; for (int k = 0; k < b; k++) { atomicAdd(ref *p, 1); p = &x; } return x;",
        "int x = 0; int* p = cells; int k = 0; while (k < b) { if (k == 1) { p = &x; break; } k++; } atomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = cells; switch (a) { case 0: p = &x; goto case 1; case 1: atomicAdd(ref *p, 1); break; } return x;",
        "int x = 0; int* p = cells; int** pp = &p; *pp = &x; atomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = &x; int* q = cells; int** pp = a > 0 ? &p : &q; *pp = cells; atomicAdd(ref *p, 1); return x;",
        "int x = 0; table[0] = &x; atomicAdd(ref *table[0], 1); return x;",
        "int x = 0; long* slot = (long*)cells; Volatile.Write(ref *(ulong*)slot, (ulong)&x); atomicAdd(ref *(int*)*slot, 1); return x;",
        "int** s = stackalloc int*[2]; int x = 0; s[1] = &x; atomicAdd(ref *s[a], 1); return x;",
    };

    // Ways an address can take that are not a plain assignment.
    public static TheoryData<string> IndirectCases() => new()
    {
        "int x = 0; Made h = new Made(&x); atomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; atomicAdd(ref h.First[0], 1); return x;",
        "int x = 0; Holder h = default; h.Slot = &x; atomicAdd(ref h.P[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; int* p = h; atomicAdd(ref p[0], 1); return x;",
        "int x = 0; Holder h = default; h.P = &x; int* p = h + 1; atomicAdd(ref p[0], 1); return x;",
        "Item x = default; x.Hit(); return x.A;",
        "Nest n = default; int x = 0; n.Inner.P = &x; atomicAdd(ref *n.Inner.P, 1); return x;",
        "int x = 0; int* p = cells; int* q = cells; for (int k = 0; k < b; k++) { atomicAdd(ref *p, 1); p = q; q = &x; } return x;",
        "int x = 0; int* p = cells; *(long*)&p = (long)&x; atomicAdd(ref *p, 1); return x;",
        "int x = 0; ref int At() => ref x; atomicAdd(ref At(), 1); return x;",
        "int x = 0; long* slot = (long*)cells; ulong old = atomicExch(ref *(ulong*)&slot[0], (ulong)&x); atomicAdd(ref *(int*)slot[0], 1); return x;",
        "int x = 0; (long N, int M) t = ((long)&x, 1); atomicAdd(ref *(int*)t.N, 1); return x;",
        "int x = 0; Span<int> s = new(&x, 1); atomicAdd(ref s[0], 1); return x;",
        "int x = 0; Holder h = Make(&x); atomicAdd(ref *h.P, 1); return x; static Holder Make(int* p) { Holder made = default; made.P = p; return made; }",
        "int x = 0; int* p = cells; p = p == cells ? &x : p; atomicAdd(ref *p, 1); return x;",
        "int x = 0; int* p = cells; bool moved = a > 0 && (p = &x) != null; atomicAdd(ref *p, 1); return x;",
        "int x = 0; Span<int> s = new Span<int>(cells, 8); if (a > 0) s = new Span<int>(&x, 1); foreach (ref int v in s) atomicAdd(ref v, 1); return x;",
        "int x = 0; int* p = cells; int** pp = stackalloc int*[2]; pp[0] = &x; p = pp[a & 1]; atomicAdd(ref *p, 1); return x;",
        "int x = 0; Holder h = default; int** where = &h.Q; *where = &x; atomicAdd(ref *h.Q, 1); return x;",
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
    [InlineData("int[] v = new int[4]; atomicAdd(ref v[1], 1); result[0] = v[1];")]
    [InlineData("int[] v = [1, 2]; Span<int> s = v.AsSpan(); atomicAdd(ref s[1], 1); result[0] = v[1];")]
    public void TranspileRefusesAnAtomicOnAKernelsOwnMemory(string kernel)
    {
        var result = CudaTestCompiler.Transpile(Source("return 0;", kernel));

        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    public static TheoryData<string, string, string> AcceptedCases() => new()
    {
        { "kernel_parameter_through_a_call", "Add(cells); Add(cells + 1); return cells[0]; " + Add, "" },
        { "shared_array_and_shared_variable", "return 0;", "Span<int> s = sharedArray<int>(\"s_buf\", 2); ref int c = ref shared<int>(\"c_buf\"); ref int r = ref c; atomicAdd(ref s[1], 1); atomicAdd(ref r, 1); result[1] = c;" },
        { "dynamic_shared_view", "return 0;", "Span<int> v = sharedDynamic<int>(); atomicAdd(ref v[input[0]], 1); result[1] = v[0];" },
        { "span_elements_of_shared_memory", "Span<int> s = new Span<int>(cells, 8); foreach (ref int v in s) atomicAdd(ref v, 1); return 0;", "" },
        { "span_over_shared_memory", "Span<int> s = new Span<int>(cells, 8); Span<int> t = s.Slice(1); atomicAdd(ref t[0], 1); return t[0];", "" },
        { "stack_pointer_assigned_again", "int* s = stackalloc int[4]; s[0] = 0; s = cells; atomicAdd(ref s[0], 1); return s[0];", "" },
        { "stack_pointer_assigned_again_on_both_paths", "int* s = stackalloc int[4]; if (a > 0) s = cells; else s = cells + 1; atomicAdd(ref s[0], 1); return s[0];", "" },
        { "stack_pointer_assigned_again_through_a_ref_parameter", "int* s = stackalloc int[4]; Point(ref s, cells); atomicAdd(ref s[0], 1); return s[0]; static void Point(ref int* r, int* v) => r = v;", "" },
        { "ref_local_bound_again", "int x = 0; ref int r = ref x; r = ref cells[0]; atomicAdd(ref r, 1); return x;", "" },
        { "other_member_holds_the_stack_pointer", "int x = a; Holder h = default; h.P = cells; h.Q = &x; atomicAdd(ref h.P[0], 1); return h.Q[0];", "" },
        { "method_called_with_both_kinds", "int* s = stackalloc int[2]; int* own = Id(s); atomicAdd(ref *Id(cells), 1); return *own; static int* Id(int* p) => p;", "" },
        { "pointer_loaded_from_shared_memory", "table[0] = cells; atomicAdd(ref *table[0], 1); return 0;", "" },
        { "offset_computed_from_stack_pointers", "int* s = stackalloc int[4]; s[0] = a; int* end = s + 2; long n = ((long)end - (long)s) / 4; atomicAdd(ref cells[n], 1); int* p = cells + n; atomicAdd(ref *p, s[0]); return 0;", "" },
        { "local_function_captures_shared_memory", "int* p = cells; void Bump() => atomicAdd(ref p[0], 1); Bump(); return p[0];", "" },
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
            "int x = 0; Down(&x, a); return x; static void Down(int* p, int n) { if (n > 0) Down(p, n - 1); else atomicAdd(ref *p, 1); }"));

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
        using System.Threading;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        {{Types}}

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            public static int Case(int* cells, int** table, int a, int b)
            {
                {{body}}
            }

            [CudaGlobal(Name = "k")]
            private static void K(int* cells, long* table, int* input, int* result)
            {
                result[0] = Case(cells, (int**)table, input[0], input[1]);
                {{kernel}}
            }
        }
        """;
}
