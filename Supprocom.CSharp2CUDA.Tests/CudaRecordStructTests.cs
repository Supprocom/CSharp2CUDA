using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Record structs: construction, with, Deconstruct and equality.
// Translations/CudaRecordStructTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaRecordStructTests
{
    private const string Pairs = nameof(CudaRecordStructTests);

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var item in Cases)
            data.Add(item.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranslatesToTheExpectedCuda(string name)
    {
        var (_, types, body) = Array.Find(Cases, item => string.Equals(item.Name, name, StringComparison.Ordinal));

        CudaTranslationPairs.AssertPair(Pairs, name, types + "\n" + body, Transpile(types, body));
    }

    [Fact]
    public void EveryPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Cases.Select(static item => item.Name));

    [Theory]
    [InlineData("public record struct R(int X);", "R r = new R(a); return r.Equals((object)r) ? 1 : 0;", "CS2CUDA006")]
    [InlineData("public record struct R(int X);", "R r = new R(a); return r.GetHashCode();", "CS2CUDA006")]
    // An initializer of a property with accessors of its own sets storage that is not translated.
    [InlineData("public record struct R(int X) { public int X { get => field; set => field = value; } = X; }", "R r = new R(a); return r.X;", "CS2CUDA003")]
    [InlineData("public struct R { public int X = 5; public R() { } }", "R r = new R(); return r.X;", "CS2CUDA005")]
    [InlineData("public struct R { public int X; public R(int x) { X = x; } public R(int x, int y) : this(x + y) { } }", "R r = new R(a, b); return r.X;", "CS2CUDA005")]
    // ValueType.Equals of an ordinary struct compares by reflection.
    [InlineData("public struct S { public int V; } public record struct R(S V);", "R r = default; return r == r ? 1 : 0;", "CS2CUDA005")]
    // The record's own Equals takes the address of the left value, and here the packed struct misaligns it.
    [InlineData(
        "public record struct P { public long B; public bool Equals(P o) => B == o.B; } " +
        "[StructLayout(LayoutKind.Sequential, Pack = 1)] public record struct W(byte H, P I);",
        "W w = default; return w == w ? 1 : 0;",
        "CS2CUDA005")]
    public void TranspileRefusesWhatItCannotTranslate(string types, string body, string? id)
    {
        ArgumentNullException.ThrowIfNull(types);
        ArgumentNullException.ThrowIfNull(body);

        CudaTestCompiler.AssertRefused(Transpile(types, body), id);
    }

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

    private static CudaTranspilationResult Transpile(string types, string body) =>
        CudaTestCompiler.Transpile(Source(types, body));

    private static string Source(string types, string body) => $$"""
        using System;
        using System.Runtime.InteropServices;
        using Supprocom.CSharp2CUDA;
        {{types}}
        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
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

    private static readonly (string Name, string Types, string Body)[] Cases =
    [
        ("get_only_property_without_an_initializer",
            """
            public readonly record struct R(int X, int Y) { public int X { get; } }
            """,
            """
            R r = new R(a, b); return r.X * 100 + r.Y;
            """),
        ("in_parameter_of_a_record_with_an_initializer",
            """
            public readonly record struct R(in int X) { public int Y { get; } = X + 1; }
            """,
            """
            R r = new R(a); return r.X*10+r.Y;
            """),
        ("initializer_that_reads_the_thread_index",
            """
            public record struct R(int X) { public int Y = (int)Cuda.ThreadIdx.X + X; }
            """,
            """
            R r = new R(a); return r.Y;
            """),
        ("expression_bodied_property_in_place_of_a_parameter",
            """
            public readonly record struct R(int X, int Y) { public int X => 7; }
            """,
            """
            R r = new R(a, b); return r.X*100+r.Y;
            """),
        ("get_only_property_with_an_initializer",
            """
            public readonly record struct R(int X, int Y) { public int X { get; } = X + 1; }
            """,
            """
            R r = new(a, b); return r.X*100+r.Y;
            """),
        ("init_property_with_an_initializer_and_with",
            """
            public readonly record struct R(int X, int Y) { public int X { get; init; } = X; }
            """,
            """
            R r = new(a, b); R s = r with { X = 9 }; return r.X*1000+s.X*100+s.Y;
            """),
        ("field_in_place_of_a_property",
            """
            public record struct R(int X, int Y) { public int X = X * 3; }
            """,
            """
            R r = new(a, b); r.X += 1; r.Y++; return r.X*100+r.Y;
            """),
        ("initializers_run_in_the_order_written",
            """
            public record struct R(int X, int Y) { public int A = X++; public int B = X; public int Y { get; init; } = Y + X * 100; }
            """,
            """
            var r = new R(a, b); return r.X * 1000000 + r.A * 10000 + r.B * 100 + r.Y;
            """),
        ("generated_properties_are_set_before_initializers",
            """
            public record struct R(int X, int Y) { public int X = Y++; public int B = Y; }
            """,
            """
            var r = new R(a, b); return r.X * 1000000 + r.Y * 1000 + r.B;
            """),
        ("an_argument_without_a_member_is_still_evaluated",
            """
            public readonly record struct R(int X, int Y) { public int X => 7; }
            """,
            """
            int i = a; R r = new(i++, i); R s = new(Bump(ref i), i); return r.Y*100+i*10+s.Y; static int Bump(ref int v) { v += 3; return v; }
            """),
        ("an_argument_without_a_member_still_traps",
            """
            public readonly record struct R(int X, int Y) { public int X => 7; }
            """,
            """
            R r = new(a / b, b); return r.Y;
            """),
        ("named_arguments_and_an_initializer",
            """
            public readonly record struct R(int X, int Y) { public int Z { get; } = X * 10 + Y; }
            """,
            """
            int i = a; R r = new(Y: i++, X: i); return r.X*1000+r.Y*100+r.Z;
            """),
        ("object_initializer_after_the_constructor",
            """
            public record struct R(int X, int Y) { public int Z; public int W { get; set; } }
            """,
            """
            R r = new(a, b) { Z = 3, Y = 4 }; r.W = 2; return r.X*1000+r.Y*100+r.Z*10+r.W;
            """),
        ("object_initializer_after_initializers",
            """
            public record struct R(int X) { public int A = X + 1; public int Z; }
            """,
            """
            R r = new(a) { Z = b, A = 2 }; return r.X*100+r.A*10+r.Z;
            """),
        ("with_copies_then_assigns",
            """
            public readonly record struct R(int X, int Y);
            """,
            """
            R r = new(a, b); R s = r with { Y = r.X + 1 }; R t = s with { }; return r.Y*10000+s.X*100+s.Y+t.Y;
            """),
        ("with_that_reads_what_it_replaces",
            """
            public record struct R(int X, int Y);
            """,
            """
            R r = new(a, b); for (int i = 0; i < 3; i++) r = r with { X = r.Y, Y = r.X + i }; return r.X*100+r.Y;
            """),
        ("deconstruct_reads_the_declared_property",
            """
            public readonly record struct R(int X, int Y) { public int X => Y + 7; }
            """,
            """
            R r = new(a, b); var (x, y) = r; int p, q; r.Deconstruct(out p, out q); (p, q) = r; return x*1000+y*100+p*10+q;
            """),
        ("deconstruct_reads_the_declared_field",
            """
            public record struct R(int X, int Y) { public int Y = Y * 2; }
            """,
            """
            R r = new R(a, b); int p, q; r.Deconstruct(out p, out q); var (x, y) = r; return x*1000+y*100+p*10+q;
            """),
        ("deconstruct_into_its_own_fields",
            """
            public record struct R(int X, int Y) { public int X = X; public int Y = Y; }
            """,
            """
            R r = new(a, b); r.Deconstruct(out r.Y, out r.X); return r.X*100+r.Y;
            """),
        ("deconstruct_with_a_getter_that_writes",
            """
            public record struct R(int X, int Y) { int n; public int X { get { n++; return n * 10; } } public int N => n; }
            """,
            """
            R r = default; int p, q; var (x, _) = r; r.Deconstruct(out p, out q); return x*10000+p*100+r.N;
            """),
        ("generic_record",
            """
            public readonly record struct G<T>(T V, int N) where T : unmanaged { public int N { get; } = N + 1; public bool Has => N > 1; }
            """,
            """
            G<int> g = new(a, b); G<int> h = new(a, b); G<double> d = new(double.NaN, b); return (g==h?1:0)*1000+(d.Equals(d)?1:0)*100+g.N+(g.Has?10:0);
            """),
        ("two_constructions_of_a_generic_record",
            """
            public record struct P<T>(T A, T B) where T : unmanaged { public int Tag = 3; }
            """,
            """
            P<int> p = new P<int>(a, b); P<long> q = new P<long>(a, b); var (x, y) = p; var p2 = p with { A = y, B = x }; return (p == p2 ? 1 : 0) * 1000 + (int)q.B * 100 + p2.A * 10 + q.Tag;
            """),
        ("nested_records",
            """
            public static class Outer { public readonly record struct In(int A) { public int B { get; } = A * 2; } public readonly record struct Out(In I, int C); }
            """,
            """
            Outer.Out o = new Outer.Out(new Outer.In(a), b); Outer.Out p = o with { C = o.I.B }; return (o==p?1:0)*10000+(o!=p?1:0)*1000+p.I.B*100+p.C;
            """),
        ("own_equals_without_a_parameter_list",
            """
            public record struct K2 { public int X; public int Y; public bool Equals(K2 o) => X == o.X; }
            """,
            """
            K2 x=default; K2 y=default; x.X=a; y.X=a; y.Y=2; return (x==y?1:0)*100+(x!=y?1:0)*10+(x.Equals(y)?1:0);
            """),
        ("generated_equals_of_fields_and_properties",
            """
            public record struct K3 { public double D; public float F { get; set; } public int Y; }
            """,
            """
            K3 x=default; K3 y=default; x.D=double.NaN; y.D=double.NaN; x.F=0.0f; y.F=-0.0f; x.Y=a; y.Y=b; return (x==y?1:0)*100+(x!=y?1:0)*10+(x.Equals(y)?1:0);
            """),
        ("readonly_record_without_a_parameter_list",
            """
            public readonly record struct K4 { public int X { get; init; } public K4(int x) { X = x; } }
            """,
            """
            K4 x = new(a); K4 y = new() { X = b }; K4 z = y with { X = a }; return (x==y?1:0)*100+(x==z?1:0)*10+(x.Equals(z)?1:0);
            """),
        ("record_without_members",
            """
            public record struct E;
            """,
            """
            E x = default; E y = new(); return (x==y?1:0)*10+(x!=y?1:0);
            """),
        ("own_equals_of_a_member_gets_a_copy",
            """
            public record struct K { public int X; public int Calls; public bool Equals(K o) { Calls++; return X == o.X; } } public record struct W(K A, K B);
            """,
            """
            K k = default; k.X = a; W w = new(k, k); W v = w; K z = v.B; z.X = b; v = v with { B = z }; return (w==v?1:0)*1000+w.A.Calls*100+(w.Equals(v)?1:0)*10+w.B.Calls;
            """),
        ("generated_equals_of_a_tuple_member",
            """
            public record struct T((int, double) P, long L, bool B, char C);
            """,
            """
            T x = new((a, double.NaN), b, true, 'c'); T y = x; y.L = a; return (x==y?1:0)*10+((x, 1) != (y, 1)?1:0);
            """),
        ("nan_and_signed_zero_keys",
            """
            public readonly record struct F(float A, double B);
            """,
            """
            F x = new(float.NaN, -0.0); F y = new(float.NaN, 0.0); return (x==y?1:0)*100+(x.Equals(y)?1:0)*10+(x!=y?1:0);
            """),
        ("equals_reads_its_receiver_after_its_argument",
            """
            public record struct R(int X);
            """,
            """
            R r = new(a); bool e = r.Equals(Set(ref r, b)); return (e?1:0)*100+r.X; static R Set(ref R v, int n) { v.X = n; return new R(n); }
            """),
        ("equals_locates_its_receiver_before_its_argument",
            """
            public record struct R(int X);
            """,
            """
            R* s = stackalloc R[2]; int i = 0; s[0] = new R(a); s[1] = new R(b); bool e = s[i++].Equals(s[i++]); return (e ? 1 : 0) * 10 + i;
            """),
        ("custom_accessors_in_place_of_a_property",
            """
            public record struct R(int X) { private int n; public int X { readonly get => n + 1; set => n = value; } }
            """,
            """
            R r = new(a); R s = new(b); r.X = a; s.X = a; return (r==s?1:0)*100+r.X;
            """),
        ("backing_field_of_a_custom_property",
            """
            public record struct R(int X) { private int total = X * 10; public int X { readonly get => total; set => total = value; } }
            """,
            """
            R r = new R(a); r.X += b; R s = r with { X = 2 }; return r.X * 100 + s.X + (r == s ? 1000 : 0);
            """),
        ("initializer_that_calls_methods",
            """
            public readonly record struct R(int X) { public int Y { get; } = Twice(X) + Max(X, 3); private static int Twice(int v) => v * 2; private static int Max(int u, int v) => u > v ? u : v; }
            """,
            """
            R r = new(a); return r.X*100+r.Y;
            """),
        ("initializer_with_a_lambda",
            """
            public readonly record struct R(int X) { public readonly int Y = ((System.Func<int>)(() => X + 1))(); }
            """,
            """
            R r = new(a); return r.Y;
            """),
        ("initializer_with_a_switch_and_a_conditional",
            """
            public readonly record struct R(int X) { public readonly int Y = X switch { 1 => 2, var v when v > 1 => v * 3, _ => 0 }; public readonly int Z = X > 0 ? X : -X; }
            """,
            """
            R r = new(a); return r.Y*100+r.Z;
            """),
        ("initializer_with_a_params_call",
            """
            public readonly record struct R(int X) { public readonly int Y = Sum(X, X); static int Sum(params int[] v) => v[0] + v[1]; }
            """,
            """
            R r = new(a); return r.Y;
            """),
        ("initializer_that_constructs_a_record",
            """
            public readonly record struct I(int A) { public readonly int B = A + 1; } public readonly record struct R(int X) { public I Inner { get; } = new I(X * 2); }
            """,
            """
            R r = new(a); R s = new(a); return (r==s?1:0)*100+r.Inner.B;
            """),
        ("initializer_that_writes_a_parameter_by_ref",
            """
            public record struct R(int X, int Y) { public int A = Next(ref X); public int B = X + Y; static int Next(ref int v) { v++; return v * 2; } }
            """,
            """
            R r = new R(a, b); return r.X * 1000 + r.A * 100 + r.B;
            """),
        ("records_in_local_storage",
            """
            public record struct R(int X, int Y) { public int Z = X + Y; }
            """,
            """
            R* p = stackalloc R[2]; p[0] = new R(a, b); p[1] = p[0] with { X = 5 }; p->Y = 9; return (p[0]==p[1]?1:0)*1000+p[0].Z*100+p[0].Y*10+p[1].X;
            """),
        ("records_in_their_own_methods",
            """
            public record struct R(int X, int Y) { public void Grow() { X += Y; Y++; } public readonly R Next() => this with { X = X + 1 }; public static bool Same(in R l, in R r) => l == r; }
            """,
            """
            R r = new(a, b); r.Grow(); R s = r.Next(); return r.X*1000+s.X*100+s.Y+(R.Same(r, s)?10000:0);
            """),
        ("default_argument_and_parameterless_new",
            """
            public readonly record struct R(int X, int Y = 4) { public int Z { get; } = X + Y; }
            """,
            """
            R r = new(a); R s = new(); return r.Z*10+s.Z;
            """),
        ("packed_record_with_its_own_equals",
            """
            [StructLayout(LayoutKind.Sequential, Pack = 1)] public record struct P(byte A, long B) { public bool Equals(P o) => B == o.B; } public record struct W(byte H, P I);
            """,
            """
            W w = new W(1, new P(2, a)); return w==w?1:0;
            """),
        ("members_of_a_temporary",
            """
            public record struct R(int X, int Y) { public int X = X + 1; }
            """,
            """
            return new R(a, b).X * 10 + (new R(a, b) with { Y = 1 }).Y;
            """),
        ("with_on_default",
            """
            public record struct R(int X, int Y) { public int Y { get; set; } = Y + 1; }
            """,
            """
            R r = default(R) with { X = a }; return r.X*10+r.Y;
            """),
        ("equality_of_temporaries",
            """
            public readonly record struct R(int X, int Y) { public int Y { get; } = X; }
            """,
            """
            return (new R(a, b).Equals(new R(a, 7)) ? 1 : 0) * 10 + (new R(a, b) == new R(b, a) ? 1 : 0);
            """),
        ("equality_with_this",
            """
            public record struct R(int X) { public bool Is(R o) => this == o && Equals(o) && this.Equals(o with { X = X }); }
            """,
            """
            R r = new R(a); return r.Is(new R(b)) ? 1 : 0;
            """),
        ("equality_with_this_that_the_argument_changes",
            """
            public record struct R(int X) { public bool Is(int n) => this.Equals(Set(ref this, n)); static R Set(ref R v, int n) { v.X = n; return new R(n); } }
            """,
            """
            R r = new R(a); return (r.Is(b) ? 1 : 0) * 100 + r.X;
            """),
        ("records_from_conditionals",
            """
            public record struct R(int X, int Y) { public int Z = X - Y; }
            """,
            """
            R r = a > b ? new R(a, b) : new R(b, a); R s = a switch { 1 => r with { X = 5 }, _ => r }; return r.Z * 100 + s.X * 10 + (r == s ? 1 : 0);
            """),
        ("captured_record",
            """
            public record struct R(int X);
            """,
            """
            R r = new R(a); int F() => (r with { X = r.X + 1 }).X; r.X = b; return F();
            """),
        ("returned_and_in_parameter_records",
            """
            public record struct R(int X) { public int Y { get; init; } = X * 2; }
            """,
            """
            static R Make(int v) => new R(v) { Y = v + 1 }; static int Read(in R r) => r.Y * 10 + r.X; return Read(Make(a)) + Make(b).Y * 1000;
            """),
        ("declared_property_that_calls_a_method",
            """
            public readonly record struct R(int X, int Y) { public int X => Twice(Y); static int Twice(int v) => v * 2; }
            """,
            """
            R r = new R(a, b); var (x, y) = r; return x * 10 + y + (r.Equals(new R(b, b)) ? 100 : 0);
            """),
        ("record_in_a_struct_field",
            """
            public record struct R(int X) { public int Y = X; } public struct H { public R In; }
            """,
            """
            H h = default; h.In = new R(a); h.In.Y += b; H j = h; j.In = j.In with { X = 4 }; return h.In.X * 100 + h.In.Y * 10 + j.In.X;
            """),
        ("readonly_field_in_place_of_a_parameter",
            """
            public readonly record struct R(int X, int Y) { public readonly int X; }
            """,
            """
            R r = new(a, b); return r.X + r.Y;
            """),
        ("initializers_without_a_parameter_list",
            """
            public record struct R { public int X = 5; public int Y { get; set; } = 7; public R(int y) { Y += y; } }
            """,
            """
            R r = new R(a); R z = default; R n = new R(); return r.X*1000+r.Y*10+z.X+z.Y+n.X+n.Y;
            """),
        ("initializers_with_a_declared_parameterless_constructor",
            """
            public record struct R { public int X = 5; public int Y { get; } = 2; public R() { } }
            """,
            """
            R r = new R(); R z = default; return r.X*100+r.Y*10+z.X+a;
            """),
        ("initializers_run_by_each_constructor",
            """
            public record struct R { public static int Twice(int v) => v * 2; public int X = new System.Func<int, int>(v => Twice(v))(3); public int Y = Twice(4) is var t && t > 0 ? t : 0; public int Z; public R(int v) { Z = v; } public R(long w) { Z = (int)w + 1; } }
            """,
            """
            R r = new R(a); R s = new R((long)b); return r.X*1000+r.Y*100+r.Z+s.Z*10000+s.X;
            """),
        ("object_initializer_after_a_declared_constructor",
            """
            public record struct R { public int X = 5; public int Y; public int Z; public R() { Y = 1; } public R(int v) { Y = v; } }
            """,
            """
            R r = new R { Z = a }; R s = new R(b) { X = a, Z = 2 }; return r.X*10000+r.Y*1000+r.Z*100+s.X*10+s.Y+s.Z;
            """),
        ("generic_record_with_initializers_without_a_parameter_list",
            """
            public record struct G<T> where T : unmanaged { public int N = 4; public T V; public G(T v) { V = v; } }
            """,
            """
            G<int> g = new G<int>(a); G<long> h = new G<long>(b); return g.N*1000+g.V*10+(int)h.V;
            """),
        ("this_calls_the_record_constructor",
            """
            public readonly record struct R(int X, int Y) { public R(int x) : this(x, x + 1) { } }
            """,
            """
            R r = new R(a); return r.X*10+r.Y;
            """),
        ("this_calls_a_record_constructor_with_initializers",
            """
            public record struct R(int X, int Y) { public int Z = X * 10 + Y; public R(int x) : this(x, x + 1) { Z += 1; } public R() : this(2) { Z += 100; } }
            """,
            """
            R r = new R(a); R s = new R(); return r.Z*10000+s.Z+r.X;
            """),
        ("this_calls_a_declared_constructor",
            """
            public record struct R { public int X = 1; public int Y; public R(int v) { X += v; Y = X; } public R(int v, int w) : this(v + w) { Y += w; } }
            """,
            """
            R r = new R(a, b); return r.X*100+r.Y;
            """),
        ("this_with_named_and_ref_arguments",
            """
            public record struct R(int X, int Y) { public static int Bump(ref int v) { v++; return v; } public R(int a, int b, int c) : this(Y: Bump(ref a), X: a + b) { X += c; } }
            """,
            """
            R r = new R(a, b, 4); return r.X*100+r.Y;
            """),
        ("this_of_the_supplied_constructor_runs_initializers",
            """
            public record struct R { public int X = 5; public int Y; public R(int v) : this() { Y = v; } }
            """,
            """
            R r = new R(a); return r.X*100+r.Y;
            """),
        ("this_prefers_the_supplied_constructor_to_an_optional_parameter",
            """
            public record struct R { public int X = 5; public int Y; public R(int v = 9) { Y = v; } public R(int v, int w) : this() { Y = v + w; } }
            """,
            """
            R r = new R(a, b); R s = new R(); return r.X*1000+r.Y*10+s.X+s.Y;
            """),
        ("this_calls_a_declared_parameterless_constructor",
            """
            public record struct R { public int X = 5; public int Y; public R() { X += 1; } public R(int v) : this() { Y = v; } }
            """,
            """
            R r = new R(a); return r.X*100+r.Y;
            """),
        ("expression_bodied_constructor",
            """
            public record struct R { public int X; public R(int v) => X = v + 1; }
            """,
            """
            R r = new R(a); return r.X;
            """),
        ("return_in_a_constructor_of_a_record",
            """
            public record struct R { public int X = 3; public R(int v) { if (v > 0) return; X = v; } }
            """,
            """
            R r = new R(a); return r.X;
            """),
        ("expression_bodied_constructor_of_a_struct",
            """
            public struct P { public int X; public P(int v) => X = v + 1; }
            """,
            """
            P r = new P(a); return r.X;
            """),
        ("return_in_a_constructor_of_a_struct",
            """
            public struct P { public int X; public P(int v) { X = 3; if (v > 0) return; X = v; } }
            """,
            """
            P r = new P(a); return r.X;
            """),
    ];
}
