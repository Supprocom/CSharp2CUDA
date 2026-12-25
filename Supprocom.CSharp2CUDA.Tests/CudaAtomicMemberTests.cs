using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The body of every kind of member that a kernel can reach is followed. Each case runs twice: {0} is a local of the
// thread, which is refused, and shared memory, which is accepted, so the refusal comes from where the pointer points.
public sealed class CudaAtomicMemberTests
{
    public static TheoryData<string, string, string, string> Cases() => new()
    {
        { "operator", "internal unsafe struct H { public int* P; public static int operator +(H a, H b) => Cuda.AtomicAdd(ref *a.P, 1); }", "", "H h = default; h.P = {0}; return h + h;" },
        { "conversion", "internal unsafe struct H { public int* P; public static explicit operator int(H a) => Cuda.AtomicAdd(ref *a.P, 1); }", "", "H h = default; h.P = {0}; return (int)h;" },
        { "property_arrow", "internal unsafe struct H { public int* P; public int X => Cuda.AtomicAdd(ref *P, 1); }", "", "H h = default; h.P = {0}; return h.X;" },
        { "getter_arrow", "internal unsafe struct H { public int* P; public int X { get => Cuda.AtomicAdd(ref *P, 1); } }", "", "H h = default; h.P = {0}; return h.X;" },
        { "getter_block", "internal unsafe struct H { public int* P; public int X { get { return Cuda.AtomicAdd(ref *P, 1); } } }", "", "H h = default; h.P = {0}; return h.X;" },
        { "setter_arrow", "internal unsafe struct H { public int* P; public int X { set => Cuda.AtomicAdd(ref *P, value); } }", "", "H h = default; h.P = {0}; h.X = 1; return 0;" },
        { "init_accessor", "internal unsafe struct H { public int* P; public int X { init => Cuda.AtomicAdd(ref *P, value); } }", "", "H h = new H { P = {0}, X = 1 }; return 0;" },
        { "indexer_arrow", "internal unsafe struct H { public int* P; public int this[int i] => Cuda.AtomicAdd(ref P[i], 1); }", "", "H h = default; h.P = {0}; return h[0];" },
        { "indexer_accessor", "internal unsafe struct H { public int* P; public int this[int i] { get { return Cuda.AtomicAdd(ref P[i], 1); } } }", "", "H h = default; h.P = {0}; return h[0];" },
        { "ctor_arrow", "internal unsafe struct H { public int V; public H(int* p) => V = Cuda.AtomicAdd(ref *p, 1); }", "", "H h = new H({0}); return h.V;" },
        { "ctor_block", "internal unsafe struct H { public int V; public H(int* p) { V = Cuda.AtomicAdd(ref *p, 1); } }", "", "H h = new H({0}); return h.V;" },
        { "record_method", "internal readonly record struct R(int N) { public unsafe int Bump(int* p) => Cuda.AtomicAdd(ref *p, N); }", "", "R r = new R(1); return r.Bump({0});" },
        { "record_property", "internal readonly record struct R(int N) { public int Twice => N * 2; }", "static int Bump(int* p, int n) => Cuda.AtomicAdd(ref *p, n);", "R r = new R(1); return Bump({0}, r.Twice);" },
        { "struct_static", "internal unsafe struct H { public static int Bump(int* p) => Cuda.AtomicAdd(ref *p, 1); }", "", "return H.Bump({0});" },
        { "generic_method", "", "static int Bump<T>(int* p, T value) where T : unmanaged => Cuda.AtomicAdd(ref *p, 1);", "return Bump({0}, 1);" },
        { "generic_struct", "internal unsafe struct H<T> where T : unmanaged { public int* P; public int Bump() => Cuda.AtomicAdd(ref *P, 1); }", "", "H<int> h = default; h.P = {0}; return h.Bump();" },
        { "extension", "internal static unsafe class E { public static int Bump(this int n, int* p) => Cuda.AtomicAdd(ref *p, n); }", "", "return a.Bump({0});" },
        { "local_in_accessor", "internal unsafe struct H { public int* P; public int X { get { int* q = P; int Bump() => Cuda.AtomicAdd(ref *q, 1); return Bump(); } } }", "", "H h = default; h.P = {0}; return h.X;" },
        { "local_in_operator", "internal unsafe struct H { public int* P; public static int operator -(H a) { return Bump(a.P); static int Bump(int* q) => Cuda.AtomicAdd(ref *q, 1); } }", "", "H h = default; h.P = {0}; return -h;" },
        { "local_in_ctor", "internal unsafe struct H { public int V; public H(int* p) { V = Bump(p); static int Bump(int* q) => Cuda.AtomicAdd(ref *q, 1); } }", "", "H h = new H({0}); return h.V;" },
        { "lambda_in_property", "internal unsafe struct H { public int* P; public int X { get { int* q = P; return ((System.Func<int>)(() => Cuda.AtomicAdd(ref *q, 1)))(); } } }", "", "H h = default; h.P = {0}; return h.X;" },
        { "deconstruct", "internal unsafe struct H { public int* P; public void Deconstruct(out int x, out int y) { x = Cuda.AtomicAdd(ref *P, 1); y = 0; } }", "", "H h = default; h.P = {0}; int m; int n; (m, n) = h; return m;" },
        { "implicit_conversion_in_tuple", "internal unsafe struct H { public int* P; public static implicit operator int(H a) => Cuda.AtomicAdd(ref *a.P, 1); }", "", "H h = default; h.P = {0}; (int m, int n) = (h, h); return m;" },
        { "dotnet_math", "", "", "int* p = {0}; double d = Math.ScaleB(a, 2) + Math.IEEERemainder(a, 3) + Math.ILogB(a); return Cuda.AtomicAdd(ref *p, (int)d);" },
        { "struct_parameterless_ctor", "internal unsafe struct H { public int V; public H() { V = 2; } }", "", "H h = new H(); return h.V + Cuda.AtomicAdd(ref *{0}, 1);" },
        { "event_like_property", "internal unsafe struct H { public int* P; public int X { get; set; } public int Y => Cuda.AtomicAdd(ref *P, X); }", "", "H h = default; h.P = {0}; h.X = 1; return h.Y;" },
        { "unary_operator", "internal unsafe struct H { public int* P; public static int operator -(H a) => Cuda.AtomicAdd(ref *a.P, 1); }", "", "H h = default; h.P = {0}; return -h;" },
        { "increment_operator", "internal unsafe struct H { public int* P; public static H operator ++(H a) { Cuda.AtomicAdd(ref *a.P, 1); return a; } }", "", "H h = default; h.P = {0}; h++; return 0;" },
        { "compound_operator", "internal unsafe struct H { public int* P; public static H operator +(H a, int b) { Cuda.AtomicAdd(ref *a.P, b); return a; } }", "", "H h = default; h.P = {0}; h += 1; return 0;" },
        { "record_equality", "internal readonly unsafe record struct R(int N) { public bool Equals(R other) { int* p = null; return N == other.N; } public override int GetHashCode() => N; }", "", "int y = 0; R r = new R(a); return r == new R(b) ? Cuda.AtomicAdd(ref *{0}, 1) : y;" },
        { "record_equality_atomic", "internal unsafe struct H { public int* P; public bool Equals2 => true; } internal readonly unsafe record struct R(H Held) { public bool Equals(R other) => Cuda.AtomicAdd(ref *Held.P, 1) == 0; public override int GetHashCode() => 0; }", "", "H h = default; h.P = {0}; R r = new R(h); return r == r ? 1 : 0;" },
        { "object_initializer", "internal unsafe struct H { public int* P; public int X { set => Cuda.AtomicAdd(ref *P, value); } }", "", "H h = new H { P = {0}, X = 1 }; return 0;" },
        { "record_initializer", "internal unsafe struct P { public int* V; } internal unsafe record struct R(P p) { public long Q = (long)p.V; }", "", "P held = default; held.V = {0}; R r = new R(held); return Cuda.AtomicAdd(ref *(int*)r.Q, 1);" },
        { "record_positional_parameter", "internal unsafe struct P { public int* V; } internal record struct R(P Q);", "", "P held = default; held.V = {0}; R r = new R(held); return Cuda.AtomicAdd(ref *r.Q.V, 1);" },
        { "record_this_constructor", "internal unsafe struct P { public int* V; } internal unsafe record struct R { public long Q; public R(P p) { Q = (long)p.V; } public R(P p, int n) : this(p) { } }", "", "P held = default; held.V = {0}; R r = new R(held, 1); return Cuda.AtomicAdd(ref *(int*)r.Q, 1);" },
        { "record_this_positional", "internal unsafe struct P { public int* V; } internal record struct R(P Q) { public R(P p, int n) : this(p) { } }", "", "P held = default; held.V = {0}; R r = new R(held, 1); return Cuda.AtomicAdd(ref *r.Q.V, 1);" },
        { "record_parameter_changed_by_an_initializer", "internal record struct R(long X) { public long Q = X = 0; }", "", "R r = new R((long){0}); return Cuda.AtomicAdd(ref *(int*)r.X, 1);" },
    };

    [Theory]
    [MemberData(nameof(Cases))]
    public void TranspileFollowsTheBodyOfTheMember(string name, string types, string members, string body)
    {
        ArgumentNullException.ThrowIfNull(body);

        var own = CudaTestCompiler.Transpile(Source(types, members, body.Replace("{0}", "&x", StringComparison.Ordinal)));
        var shared = CudaTestCompiler.Transpile(
            Source(types, members, body.Replace("{0}", "cells", StringComparison.Ordinal)));

        Assert.True(shared.Succeeded, name + Environment.NewLine + string.Join(Environment.NewLine, shared.Diagnostics));
        CudaTestCompiler.AssertRefused(own, "CS2CUDA005");
    }

    // The initializers of a record are followed too; here they hold no address, so the atomic is accepted.
    [Fact]
    public void TranslatesAnAtomicBesideARecordWithAnInitializer()
    {
        var result = CudaTestCompiler.Transpile(Source(
            "internal record struct R(int X) { public int Y = X + 1; }",
            string.Empty,
            "R r = new(a); Cuda.AtomicAdd(ref cells[0], r.Y); return cells[0] + x;"));

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
    }

    private static string Source(string types, string members, string body) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        {{types}}

        [TranspileToCUDA]
        internal static unsafe class MeaningModule
        {
            {{members}}
            public static int Case(int* cells, int a, int b)
            {
                int x = 0;
                {{body}}
            }

            [CudaGlobal(Name = "k")]
            private static void K(int* input, int* result)
            {
                int* cells = Cuda.SharedArray<int>(8);
                result[0] = Case(cells, input[0], input[1]);
            }
        }
        """;
}
