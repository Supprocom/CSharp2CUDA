using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Where C# names a variable, the CUDA works on the original; where C# has a value, it works on a copy.
// Translations/CudaOriginalOrCopyTests.txt holds the C# of every translated case and the CUDA it must produce.
public sealed class CudaOriginalOrCopyTests
{
    private const string Pairs = nameof(CudaOriginalOrCopyTests);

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
        var body = Array.Find(Cases, item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;

        CudaTranslationPairs.AssertPair(Pairs, name, body, CudaTestCompiler.Transpile(ModuleSource(body)));
    }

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

    [Fact]
    public void EveryTranslationPairIsUsed()
    {
        CudaTranslationPairs.AssertFrame(Pairs, ModuleTemplate);
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, Cases.Select(static item => item.Name));
    }

    // A property getter that changes the struct, a setter, a compound assignment, ++, a method, an indexer and a
    // reference argument, on a variable of type C.
    private static string Change(string receiver) =>
        $"{receiver}.P += {receiver}.Next; {receiver}.P++; {receiver}.Bump(); {receiver}[1] = {receiver}[2]; " +
        $"Twice(ref {receiver}); ";

    // What C# allows on a readonly variable and on a value: every member works on a copy of it.
    private static string Use(string receiver) =>
        $"r += {receiver}.Next; {receiver}.Bump(); r += {receiver}[2] + {receiver}.Peek() + Look({receiver}); ";

    // Depth 1, 2 and 3: a C itself, a C in an O, and a C in a struct in an O.
    private static string Variables(string setup, string first, string second, string third, string result) =>
        $"{setup} {Change(first)}{Change(second)}{Change(third)}return {result};";

    private static string Copies(string setup, string first, string second, string third) =>
        $"{setup} int r = 0; {Use(first)}{Use(second)}{Use(third)}return r;";

    private const string Roots = "C c = default; c.V = a; O o = default; o.I.V = b; o.J.K.V = a;";
    private const string Two = Roots + " C d = default; O y = default;";
    private const string Sum = "c.V * 10000 + o.I.V * 100 + o.J.K.V";
    private const string Cells =
        "C* s = stackalloc C[2]; s[1].V = a; O* t = stackalloc O[2]; t[1].I.V = b; t[1].J.K.V = a;";

    private static readonly (string Name, string Body)[] Cases =
    [
        ("locals", Variables(Roots, "c", "o.I", "o.J.K", Sum)),
        ("ref_parameters",
            $"{Roots} Run(ref c, ref o); return {Sum}; " +
            $"static void Run(ref C c, ref O o) {{ {Change("c")}{Change("o.I")}{Change("o.J.K")}}}"),
        ("ref_locals", Variables($"{Roots} ref C e = ref c; ref O f = ref o;", "e", "f.I", "f.J.K", Sum)),
        ("ref_returns", Variables(Roots, "Same(ref c)", "Get(ref o).I", "Get(ref o).J.K", Sum)),
        ("ref_returns_of_local_functions",
            Variables($"{Roots} ref C F() => ref c; ref O G() => ref o;", "F()", "G().I", "G().J.K", Sum)),
        ("ref_conditionals",
            Variables(Two, "(a > 0 ? ref c : ref d)", "(a > 0 ? ref o : ref y).I", "(a > 0 ? ref o : ref y).J.K", Sum)),
        ("nested_ref_conditionals",
            Variables(
                Two,
                "(a > 0 ? ref c : ref (b > 0 ? ref d : ref c))",
                "(a > 0 ? ref o.I : ref (b > 0 ? ref y.I : ref d))",
                "(a > 0 ? ref Get(ref o) : ref Get(ref y)).J.K",
                Sum)),
        ("ref_assignments",
            Variables($"{Two} ref C e = ref d; ref O f = ref y;", "(e = ref c)", "(f = ref o).I", "(f = ref o).J.K", Sum)),
        ("pointer_indirections", Variables($"{Roots} C* p = &c; O* q = &o;", "(*p)", "(*q).I", "(*q).J.K", Sum)),
        ("pointer_members", Variables($"{Roots} C* p = &c; O* q = &o;", "p[0]", "q->I", "q->J.K", Sum)),
        ("pointer_elements",
            Variables(Cells, "s[1]", "t[1].I", "t[b & 1].J.K", "s[1].V * 10000 + t[1].I.V * 100 + t[1].J.K.V")),
        ("span_elements",
            Variables(
                $"{Cells} var v = new Span<C>(s, 2); var w = new Span<O>(t, 2);",
                "v[1]", "w[1].I", "w[^1].J.K", "s[1].V * 10000 + t[1].I.V * 100 + t[1].J.K.V")),
        ("span_elements_of_method_results",
            Variables(
                $"{Cells} var v = new Span<C>(s, 2); var w = new Span<O>(t, 2);",
                "Items(v)[1]", "Rows(w)[1].I", "Rows(w)[^1].J.K", "s[1].V * 10000 + t[1].I.V * 100 + t[1].J.K.V")),
        ("inline_array_elements",
            Variables(
                "Slots l = default; l.Items[1].V = a;",
                "l.Items[1]", "Same(ref l).Items[1]", "(a > 0 ? ref l : ref Same(ref l)).Items[1]", "l.Items[1].V")),
        ("ref_returning_properties_and_indexers",
            Variables($"{Roots} Handle h = default; h.At = &o;", "h.Ref.I", "h[0].I", "h.Ref.J.K", Sum)),
        ("fields_of_this",
            "Keeper k = default; k.O.I.V = a; k.Run(); return k.C.V * 10000 + k.O.I.V * 100 + k.O.J.K.V;"),

        ("in_parameters",
            $"{Roots} return Run(in c, in o) + {Sum}; " +
            $"static int Run(in C c, in O o) {{ int r = 0; {Use("c")}{Use("o.I")}{Use("o.J.K")}return r; }}"),
        ("ref_readonly_locals",
            Copies($"{Roots} ref readonly C e = ref c; ref readonly O f = ref o;", "e", "f.I", "f.J.K")),
        ("ref_readonly_returns", Copies(Roots, "Frozen(ref c)", "Still(ref o).I", "Still(ref o).J.K")),
        ("readonly_fields",
            Copies("Held h = default; Shut u = default; h.G.V = a;", "h.F", "u.O.I", "u.O.J.K")),
        ("fields_of_readonly_this", "Keeper k = default; k.O.I.V = a; return k.Read() + k.C.V + k.O.I.V;"),
        ("readonly_span_elements",
            Copies(
                $"{Cells} ReadOnlySpan<C> v = new Span<C>(s, 2); ReadOnlySpan<O> w = new Span<O>(t, 2);",
                "v[1]", "w[1].I", "w[^1].J.K")),
        ("readonly_ref_conditionals",
            $"{Two} return Run(in c, in o, ref d, ref y, a); " +
            "static int Run(in C c, in O o, ref C d, ref O y, int a) { int r = 0; " +
            $"{Use("(a > 0 ? ref c : ref d)")}{Use("(a > 0 ? ref o : ref y).I")}" +
            $"{Use("(a > 0 ? ref o : ref y).J.K")}return r; }}"),

        ("method_results", Copies(Roots, "Val(c)", "Val(o).I", "Val(o).J.K")),
        ("property_results",
            Copies("Wrapper w = default; w.A = default; O o = default; w.B = o;", "w.A", "w.B.I", "w.B.J.K")),
        ("indexer_results", Copies("Shelf w = default; w.Row.I.V = a;", "w[0]", "w.Row.I", "w[1]")),
        ("casts", Copies(Roots, "((C)c)", "((O)o).I", "((O)o).J.K")),
        ("conditional_values", Copies(Two, "(a > 0 ? c : d)", "(a > 0 ? o : y).I", "(a > 0 ? o : y).J.K")),
        ("switch_values",
            Copies(Two, "(a switch { 1 => c, _ => d })", "(a switch { 1 => o, _ => y }).I", "(b switch { 1 => o, _ => y }).J.K")),

        ("field_written_through_a_ref_return", "O o = default; o.W = a; Get(ref o).W = 5; return o.W;"),
        ("field_compound_through_a_ref_return", "O o = default; o.W = a; Get(ref o).W += 5; return o.W;"),
        ("field_compound_through_a_ref_conditional",
            "O o = default, y = default; (a > 0 ? ref o : ref y).W += 5; return o.W * 100 + y.W;"),
        ("inner_field_through_a_ref_return",
            "O o = default; Get(ref o).I.V = a; Get(ref o).I.V += 5; Get(ref o).I.V++; return o.I.V;"),
        ("inner_field_through_a_ref_conditional",
            "O o = default, y = default; (a > 0 ? ref o : ref y).I.V = 5; (a > 0 ? ref o : ref y).I.V++; " +
            "return o.I.V * 100 + y.I.V;"),
        ("ref_local_and_ref_argument_of_a_returned_field",
            "O o = default; o.I.V = a; ref int r = ref Get(ref o).I.V; r += 9; Put(out Get(ref o).J.K.V); " +
            "return o.I.V * 100 + o.J.K.V; static void Put(out int v) => v = 9;"),
        ("field_of_a_ref_tuple",
            "(int A, int B) t = (a, b); Pick(ref t).A = 5; Pick(ref t).B++; return t.A * 10 + t.B; " +
            "static ref (int A, int B) Pick(ref (int A, int B) x) => ref x;"),
        ("deconstruction_into_returned_and_chosen_fields",
            "O o = default, y = default; (Get(ref o).I.V, (a > 0 ? ref o : ref y).W) = (a, b); " +
            "return o.I.V * 100 + o.W + y.W;"),
        ("whole_struct_assigned_through_a_ref_return",
            "O o = default, z = default; z.W = a; Get(ref o) = z; (a > 0 ? ref o : ref z).I = new C { V = 7 }; " +
            "return o.W * 100 + o.I.V;"),
        ("fields_written_through_elements_of_a_returned_span",
            "O* s = stackalloc O[2]; var v = new Span<O>(s, 2); Rows(v)[0].W = a; Rows(v)[0].W += 5; Rows(v)[^1].W++; " +
            "Rows(v)[0].I.V = 5; Rows(v)[0].I.V += b; Rows(v)[1].J.K.V++; (Rows(v)[1].W, Rows(v)[1].I.V) = (a, b); " +
            "return s[0].W * 10000 + s[0].I.V * 100 + s[1].W + s[1].J.K.V;"),
        ("fields_of_a_span_element_that_a_method_returns",
            "O* s = stackalloc O[2]; var v = new Span<O>(s, 2); First(v).W = a; First(v).W += 5; First(v).I.V++; " +
            "(First(v).I.V) += b; First(v).I.Bump(); return s[0].W * 100 + s[0].I.V;"),
        ("generic_ref_returns",
            "O o = default, y = default; o.I.V = a; Pick(ref o).I.V += 5; Pick(ref o).I.Bump(); " +
            "Choose(a > 0, ref o, ref y).I.P += 5; Choose(a > 0, ref o, ref y).W++; " +
            "return o.I.V * 100 + y.I.V + o.W * 10000;"),
        ("parenthesized_target_and_mixed_deconstruction",
            "O o = default; o.W = a; int z; (Get(ref o).W) = 5; (Get(ref o).I.V, z) = (o.W, 1); " +
            "return o.I.V * 10 + z;"),
        ("returned_reference_read_before_a_later_write",
            "O o = default; o.W = a; return Get(ref o).W + Poke(ref o) * 1000 + Get(ref o).I.V * 10000;"),
        ("returned_fixed_elements",
            "Slots l = default; int i = 0; Same(ref l).Items[i++].V = a; (a > 0 ? ref l : ref Same(ref l)).Items[i].V += 3; " +
            "return l.Items[0].V * 100 + l.Items[1].V;"),
        ("receiver_located_once_and_before_the_value",
            "O o = default; int n = 0; ref O At(ref O c, ref int m) { m = m * 10 + 1; return ref c; } " +
            "int Five(ref int m) { m = m * 10 + 2; return 5; } At(ref o, ref n).J.K.P += Five(ref n); " +
            "At(ref o, ref n).I.Add(Five(ref n)); At(ref o, ref n).I[Five(ref n)] = 3; return n * 100 + o.J.K.V;"),
        ("struct_read_before_a_getter_that_changes_it",
            "C c = default; c.V = a; return Pack(c, c.Next); static int Pack(C x, int n) => x.V * 100 + n;"),
        ("struct_read_before_a_method_that_changes_it",
            "C c = default; c.V = a; var t = (c, c.Add(10)); return t.Item1.V * 100 + t.Item2;"),
        ("struct_read_before_a_setter_that_changes_it",
            "C c = default; c.V = a; return Pack(c, c.P = 50); static int Pack(C x, int n) => x.V * 100 + n;"),
        ("struct_read_before_a_chosen_struct_changes",
            "O x = default, y = default; x.W = a; return Pack(x, (a > 0 ? ref x : ref y).I.Next); " +
            "static int Pack(O o, int n) => o.I.V * 100 + n + o.W * 10000;"),
        ("local_function_that_changes_a_captured_struct",
            "C c = default, d = default; c.V = a; void F() { c.Bump(); (a > 0 ? ref c : ref d).Bump(); } F(); " +
            "return c.V * 100 + d.V;"),
        ("extension_methods_with_this_ref",
            "O o = default, y = default; Get(ref o).I.Own().Bump(); (a > 0 ? ref o : ref y).I.Own().V += 2; " +
            "return o.I.V * 100 + y.I.V;"),
        ("foreach_references_and_copies",
            "C* s = stackalloc C[2]; var v = new Span<C>(s, 2); foreach (ref var x in v) x.Bump(); " +
            "foreach (var x in v) x.Bump(); foreach (ref readonly var x in v) x.Bump(); return s[0].V * 100 + s[1].V;"),
        ("view_parameter_changed_only_by_a_method",
            "C* s = stackalloc C[2]; Run(new Span<C>(s, 2)); return s[0].V * 100 + s[1].V; " +
            "static void Run(Span<C> v) { v[0].Bump(); _ = v[1].Next; }"),
        ("readonly_members_of_readonly_variables",
            "C c = default; c.V = a; return Run(in c); static int Run(in C p) { ref readonly C q = ref p; " +
            "return p.Peek() + q.Peek() * 100 + Look(in p) * 10000; }"),
        ("struct_that_changes_itself_through_this", "Keeper k = default; k.Pass(); return k.O.W + k.O.I.V * 100;"),
    ];

    private static string ModuleSource(string body) =>
        ModuleTemplate.Replace("{{body}}", body, StringComparison.Ordinal);

    private const string ModuleTemplate = """
        using System;
        using System.Runtime.CompilerServices;
        using Supprocom.CSharp2CUDA;

        internal struct C
        {
            public int V;
            public int A { get; set; }
            public int P { get => V; set => V = value; }
            public int Next { get { V++; return V; } }
            public void Bump() => V++;
            public int Add(int x) { V += x; return V; }
            public readonly int Peek() => V;
            public int this[int i] { get { V += i; return V; } set => V = value + i; }
        }

        internal struct J
        {
            public C K;
        }

        internal struct O
        {
            public J J;
            public C I;
            public int W;
        }

        internal struct Held
        {
            public readonly C F;
            public C G;
        }

        internal struct Shut
        {
            public readonly O O;
        }

        [InlineArray(2)]
        internal struct CSlots
        {
            private C _element0;
        }

        internal struct Slots
        {
            public CSlots Items;
        }

        internal unsafe struct Handle
        {
            public O* At;
            public ref O Ref => ref *At;
            public ref O this[int i] => ref At[i];
        }

        internal struct Wrapper
        {
            public C A { get; set; }
            public O B { get; set; }
        }

        internal struct Shelf
        {
            public O Row;
            public int Length => 2;
            public C this[int i] => Row.I;
        }

        internal struct Keeper
        {
            public C C;
            public O O;

            public void Run()
            {
                C.P += C.Next; C.P++; C.Bump(); C[1] = C[2];
                O.I.P += O.I.Next; O.I.P++; O.I.Bump(); O.I[1] = O.I[2];
                this.O.J.K.P += this.O.J.K.Next; this.O.J.K.P++; this.O.J.K.Bump(); this.O.J.K[1] = this.O.J.K[2];
            }

            public readonly int Read()
            {
                int r = C.Next + O.I.Next + O.J.K.Next;
                C.Bump(); O.I.Bump(); this.O.J.K.Bump();
                return r + C.Peek() + O.I.Peek() + this.O.J.K.Peek();
            }

            public void Pass()
            {
                Self(ref this).O.W++;
                Self(ref this).O.I.Bump();
            }

            private static ref Keeper Self(ref Keeper k) => ref k;
        }

        internal static class Extensions
        {
            public static ref C Own(this ref C c) => ref c;
        }

        [TranspileToCUDA]
        public static unsafe class MeaningModule
        {
            static ref C Same(ref C c) => ref c;
            static ref Slots Same(ref Slots s) => ref s;
            static ref O Get(ref O o) => ref o;
            static ref O First(Span<O> v) => ref v[0];
            static ref T Pick<T>(ref T x) => ref x;
            static ref T Choose<T>(bool first, ref T x, ref T y) => ref first ? ref x : ref y;
            static ref readonly C Frozen(ref C c) => ref c;
            static ref readonly O Still(ref O o) => ref o;
            static C Val(C c) => c;
            static O Val(O o) => o;
            static void Twice(ref C c) => c.V *= 2;
            static int Look(in C c) => c.V;
            static int Poke(ref O o) { o.W += 100; o.I.V += 100; return 1; }
            static Span<C> Items(Span<C> v) => v;
            static Span<O> Rows(Span<O> v) => v;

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
