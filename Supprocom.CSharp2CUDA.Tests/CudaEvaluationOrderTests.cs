using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.RegularExpressions;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// C# evaluates operands left to right: every operand has the value it had at its place in that order.
// The expected value of every case is produced by the C# method itself, compiled and run by the test.
public sealed class CudaEvaluationOrderTests
{
    private static readonly (int A, int B)[] Inputs = [(1, 2), (0, 0), (-3, 7), (5, 5), (100, -100), (2, 1)];

    public static TheoryData<string> CaseNames()
    {
        var data = new TheoryData<string>();
        foreach (var item in Cases)
            data.Add(item.Name);
        return data;
    }

    [Theory]
    [MemberData(nameof(CaseNames))]
    public void TranspileAcceptsTheCase(string name)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(name));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [CudaTheory]
    [MemberData(nameof(CaseNames))]
    public void CudaGivesTheValueManagedCodeGives(string name)
    {
        var source = ModuleSource(name);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var managed = LoadManaged(source);
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var (a, b) in Inputs)
        {
            var expected = Assert.IsType<int>(managed.Invoke(null, [a, b]));
            var input = runtime.Allocate<int>([a, b]);
            var unused = runtime.Allocate<int>([0]);
            var output = runtime.Allocate<int>([int.MinValue]);
            try
            {
                runtime.Launch("k", 1, 1, 0, input, unused, output);
                var actual = runtime.Read<int>(output, 1)[0];
                Assert.True(
                    expected == actual,
                    string.Create(CultureInfo.InvariantCulture, $"{name}({a}, {b}): C# {expected}, CUDA {actual}"));
            }
            finally
            {
                runtime.Free(output);
                runtime.Free(unused);
                runtime.Free(input);
            }
        }
    }

    // A GPU run can pass by luck when C++ happens to evaluate arguments in the C# order: look at the text as well.
    // The call that C# runs first must be a declaration before the statement that runs the second operand's effect.
    [Theory]
    [InlineData("local_function_changes_captured", @"Chg")]
    [InlineData("var_plus_bump_ref", @"Bump")]
    [InlineData("struct_call_plus_struct_call_postinc", @"Of_\w+\(i\)")]
    [InlineData("struct_call_plus_struct_call_inc_ref", @"Inc_\w+\(")]
    [InlineData("pair_inc_ref", @"Inc_\w+\(")]
    public void TranspileOrdersTheCallsOfTheCaseBeforeTheCombiningStatement(string name, string forbiddenInReturn)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(name));
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));

        var body = Regex.Match(
            result.Source,
            @"OrderModule_Case_\w+\(int a, int b\)\r?\n(?:#line[^\n]*\n)?\{(?<body>.*?)\n\}",
            RegexOptions.Singleline,
            TimeSpan.FromSeconds(10));
        Assert.True(body.Success, result.Source);
        var returns = Regex.Matches(
            body.Groups["body"].Value,
            @"^\s*return [^\n]*$",
            RegexOptions.Multiline,
            TimeSpan.FromSeconds(10));
        Assert.NotEmpty(returns);
        foreach (Match line in returns)
        {
            Assert.False(
                Regex.IsMatch(
                    line.Value,
                    forbiddenInReturn,
                    RegexOptions.None,
                    TimeSpan.FromSeconds(10)),
                "A call that must run before a later operand is evaluated inside the combining expression: " + line.Value);
        }
    }

    [Theory]
    [InlineData("inline_array_path_index_postinc", @"Box\w*\* csharp2cuda_temp_\w+ = &\(")]
    [InlineData("inline_array_element_write_after_struct_argument", @"csharp2cuda_temp_\w+ = x;")]
    public void TranspileSavesWhatALaterOperandChangesInInlineArrayCases(string name, string saved)
    {
        var result = CudaTestCompiler.Transpile(ModuleSource(name));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Matches(saved, result.Source);
    }

    private static MethodInfo LoadManaged(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        stream.Position = 0;
        var context = new AssemblyLoadContext(null, isCollectible: true);
        var assembly = context.LoadFromStream(stream);
        var type = assembly.RequireType("OrderModule");
        return type.RequireMethod("Case", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static string ModuleSource(string name)
    {
        var body = Cases.Single(item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;
        return $$"""
            using System;
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            internal struct Pt
            {
                public int A;
                public int B;
                public Pt(int a, int b) { A = a; B = b; }
                public static Pt operator +(Pt l, Pt r) => new Pt(l.A * 10 + r.A, l.B * 10 + r.B);
                public static bool operator <(Pt l, Pt r) => l.A < r.A;
                public static bool operator >(Pt l, Pt r) => l.A > r.A;
            }

            internal struct Vec
            {
                public int X;
                public static Vec Of(int x) { Vec v; v.X = x; return v; }
                public static Vec operator +(Vec l, Vec r) { Vec v; v.X = l.X * 10 + r.X; return v; }
            }

            internal readonly record struct Rec(int X, int Y);

            [InlineArray(4)]
            internal struct Four { private int _e0; }

            internal struct Box { public Four Items; }

            [InlineArray(2)]
            internal struct Boxes { private Box _e0; }

            [TranspileToCUDA]
            internal static unsafe class OrderModule
            {
                static int Bump(ref int c) { c += 10; return 1; }
                static int Inc(ref int c) { return ++c; }
                static int Add3(int x, int y, int z) => x * 100 + y * 10 + z;
                static int Pair(int x, int y) => x * 10 + y;
                static int InArg(in int x, int y) => x * 10 + y;
                static int Write(int* p) { *p = 77; return 1; }
                static int First(Span<int> s, int d) => s[0] * 10 + d;
                            static int UsePt(Pt p, int d) => p.A * 10 + d;
                static int ChangePt(ref Pt p) { p.A += 5; return 1; }
                static int UseBox(Box x, int d) => x.Items[0] * 100 + d;

                public static int Case(int a, int b)
                {
            {{body}}
                }

                [CudaGlobal(Name = "k")]
                private static void K(int* input, int* unused, int* result)
                {
                    result[0] = Case(input[0], input[1]);
                }
            }
            """;
    }

    private const string Q = "int* q = stackalloc int[8]; for (int k = 0; k < 8; k++) q[k] = k * 3 + (a & 3);\n";

    private static readonly (string Name, string Body)[] Cases =
    [
        ("struct_call_plus_struct_call_postinc", "int i = a; return (Vec.Of(i) + Vec.Of(i++)).X;"),
        ("struct_call_plus_struct_call_inc_ref", "int i = a; return (Vec.Of(i) + Vec.Of(Inc(ref i))).X;"),
        ("non_short_circuit_or", "int i = a; return (i == 1 | i++ == 1) ? 1 : 0;"),
        ("non_short_circuit_and_arithmetic", "int i = a; return (i & 3) + (i++ & 1) * 10;"),
        ("negation_plus_postinc", "int i = a; return -i + i++;"),
        ("double_cast_plus_postinc", "int i = a; return (int)((double)i + i++);"),
        ("three_operands_postinc_in_middle", "int i = a; return i + i++ + i;"),
        ("effect_inside_one_branch", "int i = a; return i > 0 ? i + i++ : 0;"),
        ("named_arguments_with_ref_call", "int i = a; return Pair(y: i, x: Inc(ref i));"),
        ("greater_than_postinc", "int i = a; return i > i++ ? 1 : 0;"),
        ("not_equal_postinc", "int i = a; return i != i++ ? 1 : 0;"),
        ("greater_equal_preinc", "int i = a; return i >= ++i ? 1 : 0;"),
        ("pure_no_write", "int i = a; return i + b * 3 - (i << 1);"),
        ("var_plus_postinc", "int i = a; return i + i++;"),
        ("postinc_plus_var", "int i = a; return i++ + i;"),
        ("var_plus_preinc", "int i = a; return i + ++i;"),
        ("var_minus_postdec", "int i = a; return i - i--;"),
        ("var_shl_postinc", "int i = a & 7; return i << i++;"),
        ("var_plus_bump_ref", "int x = a; return x + Bump(ref x);"),
        ("pair_inc_ref", "int i = a; return Pair(i, Inc(ref i));"),
        ("add3_postinc_preinc", "int i = a; return Add3(i, i++, ++i);"),
        ("parenthesized_plus_postinc", "int i = a; return (i + 1) + i++;"),
        ("long_cast_plus_postinc", "int i = a; return (int)((long)i + i++);"),
        ("byte_cast_plus_postinc", "int i = a; return (byte)i + (byte)i++;"),
        ("var_plus_assignment", "int x = a; return x + (x = 5);"),
        ("var_times_assignment", "int x = a; return (x + 1) * (x = b);"),
        ("compound_with_bump", "int x = a; x += Bump(ref x); return x;"),
        ("compound_with_postinc", "int x = a; x += x++; return x;"),
        ("assign_sum_postinc", "int x = a; x = x + x++; return x;"),
        ("less_than_postinc", "int i = a; return i < i++ ? 1 : 0;"),
        ("equals_postinc", "int i = a; return i == i++ ? 1 : 0;"),
        ("user_operator_plus", "Pt v = new Pt(a, 1); Pt w = v + (v = new Pt(b, 2)); return w.A * 100 + w.B;"),
        ("user_operator_less", "Pt v = new Pt(a, 1); return v < (v = new Pt(b, 2)) ? 1 : 0;"),
        ("named_arguments_out_of_order_y_first", "int i = a; return Pair(y: i, x: i++);"),
        ("named_arguments_out_of_order_x_second", "int i = a; return Pair(y: i++, x: i);"),
        ("in_argument", "int i = a; return InArg(in i, i++);"),
        ("pair_with_calls", "int i = a; return Pair(i, Inc(ref i)) + Pair(Inc(ref i), i);"),
        ("constructor_arguments", "int i = a; Pt p = new Pt(i, i++); return p.A * 10 + p.B;"),
        ("tuple_elements", "int i = a; var t = (i, i++); return t.Item1 * 10 + t.Item2;"),
        ("record_struct_arguments", "int i = a; Rec r = new Rec(i, i++); return r.X * 10 + r.Y;"),
        ("element_plus_postinc", Q + "int i = a & 3; return q[i] + i++;"),
        ("element_assign_postinc", Q + "int i = a & 3; q[i] = i++; return q[0] * 1000 + q[1] * 100 + q[2] * 10 + i;"),
        ("element_postinc_index_assign", Q + "int i = a & 3; q[i++] = i; return q[0] * 1000 + q[1] * 100 + q[2] * 10 + i;"),
        ("element_postinc_index_assign_element", Q + "int i = a & 3; q[i++] = q[i]; return q[0] * 1000 + q[1] * 100 + q[2] * 10 + i;"),
        ("span_element_assign_postinc", "Span<int> s = stackalloc int[8]; for (int k = 0; k < 8; k++) s[k] = k * 3 + (a & 3); int i = a & 3; s[i] = i++; return s[0] * 1000 + s[1] * 100 + s[2] * 10 + i;"),
        ("range_start_then_postinc", "Span<int> s = stackalloc int[16]; for (int k = 0; k < 16; k++) s[k] = k * 3 + 1; int i = a & 3; Span<int> r = s[i..(i++ + 4)]; return r.Length * 1000 + i * 100 + r[0];"),
        ("short_circuit_and", "int i = a; return (i > 0 && i++ > 0) ? i : -i;"),
        ("operand_then_conditional_write", "int i = a; return i + (b > 0 ? i++ : 0);"),
        ("switch_input", "int i = a; switch (i + i++) { case 2: return 1; case 3: return 2; default: return 0; }"),
        ("switch_expression_input", "int i = a; return (i + i++) switch { 2 => 1, 3 => 2, _ => 0 };"),
        ("pattern_input", "int i = a; return (i + i++) is > 2 ? 1 : 0;"),
        ("local_function_changes_captured", "int x = a; int Chg() { x += 100; return 1; } return x + Chg();"),
        ("pointer_read_then_write", "int x = a; int* p = &x; return *p + Write(p);"),
        ("pointer_var_then_write", "int x = a; int* p = &x; return x + Write(p);"),
        ("ref_local_then_bump", "int x = a; ref int r = ref x; return r + Bump(ref x);"),
        ("span_variable_reassigned", "Span<int> s = stackalloc int[4]; Span<int> t = stackalloc int[4]; s[0] = a; t[0] = b; return First(s, (s = t).Length);"),
        ("struct_argument_then_ref_change", "Pt p = new Pt(a, 1); return UsePt(p, ChangePt(ref p));"),
        ("long_local_assignment", "long y = a; return (int)(y + (y = 3));"),
        ("nested_calls", "int i = a; return Add3(i, Inc(ref i), i);"),
        ("conditional_condition_then_branch", "int i = a; return (i > 0 ? i : -i) + i++;"),
        ("inline_array_path_index_postinc", "Boxes s = default; for (int k = 0; k < 2; k++) for (int m = 0; m < 4; m++) s[k].Items[m] = k * 10 + m + (b & 7); int i = a & 1; return s[i].Items[i++] * 10 + i;"),
        ("inline_array_element_write_after_struct_argument", "Box x = default; x.Items[0] = a; return UseBox(x, x.Items[0] = b);")
    ];
}
