using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// The smallest module for each line of the 0.3.7 release notes in which 0.3.6 showed a fault: a wrong value, an error
// or a crash. The module is translated to the CUDA in Translations/CudaReleaseShapeTests.txt, or is refused with the
// diagnostic named.
public sealed class CudaReleaseShapeTests
{
    private const string Pairs = nameof(CudaReleaseShapeTests);

    public static TheoryData<string> TranslatedShapes() => new()
    {
        "oi_called",
        "oi_kernel",
        "named_slice_literals",
        "named_slice_variables",
        "named_readonly_slice",
        "named_as_span",
        "named_new_span",
        "named_atomic_add",
        "named_atomic_exchange",
        "named_atomic_min",
        "named_atomic_xor",
        "named_atomic_compare_exchange_variables",
        "order_auto_first",
        "order_mixed",
        "order_pointer_index",
        "readonly_field_getter",
        "readonly_field_method",
        "ref_conditional_property",
        "ref_return_property",
        "ref_return_method",
        "ref_conditional_method",
        "in_parameter_getter",
        "in_parameter_method",
        "record_equals_readonly",
        "record_equals_default",
        "conversion_in_deconstruction_struct",
        "ro_conversion_in_deconstruction_record",
        "record_property_default",
        "ro_deconstruct_declared_record",
        "deconstruct_declared",
        "array_used_only_through_index",
        "foreach_constant_array",
        "constant_array_as_argument",
        "stackalloc_in_local_function",
        "local_functions_same_name",
        "delegate_without_list",
        "pointer_increment",
        "pointer_add_assign",
        "pointer_minus",
        "index_write_from_constant",
    };

    [Theory]
    [MemberData(nameof(TranslatedShapes))]
    public void TranslatesToTheExpectedCuda(string shape)
    {
        var source = Shapes[shape];

        CudaTranslationPairs.AssertPair(Pairs, shape, source, CudaTestCompiler.Transpile(source));
    }

    [Fact]
    public void EveryTranslationPairIsUsed() =>
        CudaTranslationPairs.AssertEveryPairIsUsed(Pairs, TranslatedShapes());

    [Theory]
    [InlineData("ro_record_property_auto", "CS2CUDA005")]
    [InlineData("stackalloc_argument_span", "CS2CUDA005")]
    [InlineData("stackalloc_argument_overload_int", "CS2CUDA005")]
    [InlineData("stackalloc_conditional", "CS2CUDA005")]
    [InlineData("inline_array_equality", "CS2CUDA005")]
    [InlineData("inline_array_inequality", "CS2CUDA005")]
    [InlineData("constant_changed_by_static_constructor", "CS2CUDA020")]
    [InlineData("constant_written_through_ref_local", "CS2CUDA020")]
    [InlineData("constant_written_through_ref_argument", "CS2CUDA020")]
    [InlineData("constant_written_through_returned_ref", "CS2CUDA020")]
    public void TranspileRefusesTheShape(string shape, string id)
    {
        var result = CudaTestCompiler.Transpile(Shapes[shape]);

        CudaTestCompiler.AssertRefused(result, id);
    }

    private static readonly Dictionary<string, string> Shapes = new(StringComparer.Ordinal)
    {
        ["oi_called"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct S { public int A; public int B; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    S x = new S { A = a }; return x.A * 100 + x.B;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["oi_kernel"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct S { public int A; public int B; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return a * 100;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    S x = new S { A = input[0] }; result[0] = x.A * 100 + x.B;
                }
            }
            """,
        ["named_slice_literals"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    Span<int> s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k * 3 + 1; Span<int> t = s.Slice(length: 4, start: 2); return t.Length * 1000 + t[0] + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["named_slice_variables"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    Span<int> s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k * 3 + 1; int i = a & 3; int n = i + 2; Span<int> t = s.Slice(length: n, start: i); return t.Length * 1000 + t[0];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["named_readonly_slice"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    Span<int> s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k * 3 + 1; ReadOnlySpan<int> r = s; ReadOnlySpan<int> t = r.Slice(length: 4, start: 2); return t.Length * 1000 + t[0] + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["named_as_span"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    int[] v = new int[8]; for (int k = 0; k < 8; k++) v[k] = k * 3 + 1; Span<int> t = v.AsSpan(length: 4, start: 2); return t.Length * 1000 + t[0] + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["named_new_span"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static int Use(int* p) { Span<int> t = new Span<int>(length: 6, pointer: p + 1); return t.Length * 1000 + t[0]; }
                public static int Case(int a, int b)
                {
                    int* p = stackalloc int[8]; for (int k = 0; k < 8; k++) p[k] = k * 3 + 1; return Use(p) + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["named_atomic_add"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return a + b;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = input[0]; Cuda.AtomicAdd(value: input[1], location: ref result[0]);
                }
            }
            """,
        ["named_atomic_exchange"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return b;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = input[0]; Cuda.AtomicExchange(value: input[1], location: ref result[0]);
                }
            }
            """,
        ["named_atomic_min"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return a < b ? a : b;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = input[0]; Cuda.AtomicMin(value: input[1], location: ref result[0]);
                }
            }
            """,
        ["named_atomic_xor"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return a ^ b;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = input[0]; Cuda.AtomicXor(value: input[1], location: ref result[0]);
                }
            }
            """,
        ["named_atomic_compare_exchange_variables"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return a == b ? a + 7 : a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = input[0]; int v = input[0] + 7; int c = input[1]; Cuda.AtomicCompareExchange(value: v, compare: c, location: ref result[0]);
                }
            }
            """,
        ["order_auto_first"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct S { public int A { get; set; } public int B; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    S s = default; int* p = (int*)&s; p[0] = a; p[1] = b; return s.A * 100 + s.B;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["order_mixed"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct S { public int A; public int B { get; set; } public int C; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    S s = default; s.A = a; s.B = b; s.C = 7; int* p = (int*)&s; return p[0] * 10000 + p[1] * 100 + p[2];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["order_pointer_index"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct S { public int A; public int B { get; set; } public int C; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    S* p = stackalloc S[1]; int* q = (int*)p; q[0] = a; q[1] = b; q[2] = 7; return p[0].A * 10000 + p[0].B * 100 + p[0].C;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["readonly_field_getter"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct C { public int V; public int Next { get { V++; return V; } } }
            public struct H { public readonly C C; public H(int v) { C x = default; x.V = v; C = x; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    H h = new H(a); int r = h.C.Next; return h.C.V * 100 + r;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["readonly_field_method"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct C { public int V; public void Bump() => V++; }
            public struct H { public readonly C C; public H(int v) { C x = default; x.V = v; C = x; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    H h = new H(a); h.C.Bump(); return h.C.V;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ref_conditional_property"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct C { public int V; public int Next { get { V++; return V; } } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    C x = default; C y = default; x.V = a; y.V = b; int r = (a > 0 ? ref x : ref y).Next; return x.V * 10000 + y.V * 100 + r;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ref_return_property"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct C { public int V; public int Next { get { V++; return V; } } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static ref C Get(ref C c) => ref c;
                public static int Case(int a, int b)
                {
                    C c = default; c.V = a; int r = Get(ref c).Next; return c.V * 100 + r;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ref_return_method"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct C { public int V; public void Bump() => V++; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static ref C Get(ref C c) => ref c;
                public static int Case(int a, int b)
                {
                    C c = default; c.V = a; Get(ref c).Bump(); return c.V;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ref_conditional_method"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct C { public int V; public void Bump() => V++; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    C x = default; C y = default; x.V = a; y.V = b; (a > 0 ? ref x : ref y).Bump(); return x.V * 100 + y.V;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["in_parameter_getter"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct C { public int V; public int Next { get { V++; return V; } } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static int Read(in C c) => c.Next;
                public static int Case(int a, int b)
                {
                    C c = default; c.V = a; int r = Read(in c); return c.V * 100 + r;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["in_parameter_method"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct C { public int V; public void Bump() => V++; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static void Read(in C c) => c.Bump();
                public static int Case(int a, int b)
                {
                    C c = default; c.V = a; Read(in c); return c.V;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["record_equals_readonly"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct K(int X, int Y) { public bool Equals(K o) => X == o.X; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    K x = new K(a, 1); K y = new K(a, 2); return x == y ? 1 : 0;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["record_equals_default"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct K(int X, int Y) { public bool Equals(K o) => X == o.X; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    K x = default; K y = new K(0, a); return (x == y ? 1 : 0) * 10 + (x != y ? 1 : 0);
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["conversion_in_deconstruction_struct"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct W { public int V; public static implicit operator W(int v) { W r = default; r.V = v * 2; return r; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    (int, int) t = (a, b); (W x, int y) = t; return x.V * 100 + y;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ro_conversion_in_deconstruction_record"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct W(int V) { public static implicit operator W(int v) => new W(v * 2); }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    (int, int) t = (a, b); (W x, int y) = t; return x.V * 100 + y;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ro_record_property_auto"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct R(int X, int Y) { public int X { get; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    R r = new R(a, b); return r.X * 100 + r.Y;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["record_property_default"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct R(int X, int Y) { public int X => 7; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    R r = default; return r.X * 100 + r.Y + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["ro_deconstruct_declared_record"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public readonly record struct P(int X, int Y) { public void Deconstruct(out int x, out int y) { x = Y; y = X; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    var (x, y) = new P(a, b); return x * 100 + y;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["deconstruct_declared"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public struct P { public int X; public int Y; public void Deconstruct(out int x, out int y) { x = Y; y = X; } }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    var (x, y) = new P { X = a, Y = b }; return x * 100 + y;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["array_used_only_through_index"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    int[] s = new int[4]; s[a & 3] = b; return s[a & 3];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["foreach_constant_array"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                public static int Case(int a, int b)
                {
                    int r = a; foreach (int v in Table) r += v; return r;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["constant_array_as_argument"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                static int Sum(int[] v) => v[0] + v[3];
                public static int Case(int a, int b)
                {
                    return Sum(Table) + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["stackalloc_in_local_function"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return F(a); static int F(int x) { int* v = stackalloc int[2]; v[0] = x; return v[0]; }
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["local_functions_same_name"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return F(a) + G(b); static int F(int x) { return L(x); static int L(int y) => y + 1; } static int G(int x) { return L(x); static int L(int y) => y + 2; }
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["delegate_without_list"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    return ((Func<int, int>)delegate { return a * 3; })(b);
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["pointer_increment"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    int* s = stackalloc int[4]; s[0] = a; s[1] = b; int* p = s; p++; return *p;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["pointer_add_assign"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    int* s = stackalloc int[4]; s[0] = a; s[2] = b; int* p = s; p += 2; return *p;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["pointer_minus"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    int* s = stackalloc int[4]; s[0] = a; int* p = s + 2; int* q = p - 2; return *q;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["index_write_from_constant"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                public static int Case(int a, int b)
                {
                    int* s = stackalloc int[64]; s[Table[0]] = 1; return s[Table[0]] + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["stackalloc_argument_span"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static int Use(Span<int> s) => 1000 + s.Length;
                public static int Case(int a, int b)
                {
                    return Use(stackalloc int[4]) + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["stackalloc_argument_overload_int"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                static int Use(Span<int> s) => 1000 + s.Length;
                static int Use(int n) => 2000 + n;
                public static int Case(int a, int b)
                {
                    return Use(stackalloc int[4]) + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["stackalloc_conditional"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    Span<int> s = a > 0 ? stackalloc int[4] : stackalloc int[8]; return s.Length * 100 + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["inline_array_equality"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct H { [CudaInlineArray(4)] public int* V; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    H x = default; H y = default; return (x.V == y.V ? 1 : 0) + a * 10;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["inline_array_inequality"] = """
            using System;
            using Supprocom.CSharp2CUDA;
            public unsafe struct H { [CudaInlineArray(4)] public int* V; }
            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {

                public static int Case(int a, int b)
                {
                    H x = default; H y = default; return (x.V != y.V ? 1 : 0) + a * 10;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["constant_changed_by_static_constructor"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                static MeaningModule() { Table[0] = 99; Table[1] = 98; Table[2] = 97; Table[3] = 96; }
                public static int Case(int a, int b)
                {
                    return Table[a & 3];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["constant_written_through_ref_local"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                public static int Case(int a, int b)
                {
                    ref int r = ref Table[a & 3]; r = 5; return Table[a & 3];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["constant_written_through_ref_argument"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                static void Set(ref int v) => v = 5;
                public static int Case(int a, int b)
                {
                    Set(ref Table[a & 3]); return Table[a & 3];
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
        ["constant_written_through_returned_ref"] = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class MeaningModule
            {
                [CudaConstant] private static readonly int[] Table = new int[] { 10, 20, 30, 40 };
                static ref int First() => ref Table[0];
                public static int Case(int a, int b)
                {
                    First() = 5; return Table[0] + a;
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """,
    };
}
