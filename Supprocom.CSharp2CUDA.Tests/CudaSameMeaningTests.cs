using System.Globalization;
using System.Reflection;
using System.Runtime.Loader;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Forms that were accepted and meant something else on the GPU.
// The expected value of every case is produced by the C# method itself, compiled and run by the test.
public sealed class CudaSameMeaningTests
{
    private static readonly (int A, int B)[] Inputs = [(0, 0), (1, 2), (2, -1), (3, 1), (-3, 3), (5, -2)];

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
        var result = CudaTestCompiler.Transpile(ModuleSource(Body(name)));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
    }

    [CudaTheory]
    [MemberData(nameof(CaseNames))]
    public void CudaGivesTheValueManagedCodeGives(string name)
    {
        var source = ModuleSource(Body(name));
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        var managed = LoadManaged(source);
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var (a, b) in Inputs)
        {
            var expected = (int)managed.Invoke(null, [a, b])!;
            var input = runtime.Allocate<int>([a, b]);
            var output = runtime.Allocate<int>([int.MinValue]);
            try
            {
                runtime.Launch("k", 1, 1, 0, input, output);
                var actual = runtime.Read<int>(output, 1)[0];
                Assert.True(
                    expected == actual,
                    string.Create(CultureInfo.InvariantCulture, $"{name}({a}, {b}): C# {expected}, CUDA {actual}"));
            }
            finally
            {
                runtime.Free(output);
                runtime.Free(input);
            }
        }
    }

    private static string Body(string name) =>
        Cases.Single(item => string.Equals(item.Name, name, StringComparison.Ordinal)).Body;

    private static MethodInfo LoadManaged(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        using var stream = new MemoryStream();
        var emit = compilation.Emit(stream);
        Assert.True(emit.Success, FormatDiagnostics(emit.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error)));
        stream.Position = 0;
        var context = new AssemblyLoadContext(null, isCollectible: true);
        var assembly = context.LoadFromStream(stream);
        var type = assembly.GetType("MeaningModule", throwOnError: true)!;
        return type.GetMethod("Case", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic)!;
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static string ModuleSource(string body, string types = "") => $$"""
        using System;
        using Supprocom.CSharp2CUDA;

        internal struct Item
        {
            public int A;
            public int B;
            private int c;
            public int C { get; set; }
            public int Wrapped { get => c; set => c = value * 10; }
            public int Total() => A * 1000 + B * 100 + C * 10 + c;
        }

        {{types}}

        [TranspileToCUDA]
        internal static unsafe class MeaningModule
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

    private static readonly (string Name, string Body)[] Cases =
    [
        ("object_initializer", """
            var x = new Item { A = a, B = b + 1, C = 3, Wrapped = a + b };
            return x.Total();
            """),
        ("object_initializer_values_in_order", """
            int i = a;
            var x = new Item { A = i++, B = i++, C = i };
            return x.Total() + i * 7;
            """),
        ("constant_floating_to_integer_out_of_range", """
            const double huge = 1e20;
            int r = unchecked((int)huge);
            r = r * 31 + unchecked((int)-1e20f);
            r = r * 31 + (int)unchecked((uint)-5.5);
            r = r * 31 + unchecked((byte)300.7);
            r = r * 31 + unchecked((sbyte)-200.0);
            r = r * 31 + unchecked((char)70000.0);
            r = r * 31 + (int)unchecked((long)1e30);
            r = r * 31 + unchecked((int)double.NaN);
            r = r * 31 + unchecked((int)2.5);
            return r + a;
            """),
        ("nan_constant_pattern", """
            double d = a > 1 ? double.NaN : a;
            float f = b > 0 ? float.NaN : b;
            int r = d is double.NaN ? 1 : 0;
            r = r * 3 + (d is not double.NaN ? 1 : 0);
            r = r * 3 + (f is float.NaN or 0f ? 1 : 0);
            r = r * 3 + (d switch { double.NaN when a > 0 => 1, > 0 => 2, _ => 0 });
            switch (d)
            {
                case double.NaN: r = r * 3 + 1; break;
                case < 0: r = r * 3 + 2; break;
                default: r = r * 3; break;
            }
            return r;
            """),
        ("deconstruction_locates_targets_first", """
            int* s = stackalloc int[8];
            for (int k = 0; k < 8; k++) s[k] = k;
            int i = a & 3;
            (i, s[i]) = (i + 1, 50);
            int r = i;
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            (s[i++], s[i]) = (i, i + 20);
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            int* p = s;
            (p, *p) = (s + 3, 70);
            (s[i], s[i - 1]) = (s[i - 1], s[i]);
            for (int k = 0; k < 8; k++) r = r * 31 + s[k];
            return r * 31 + *p + i;
            """),
        ("local_function_writes_by_deconstruction", """
            int x = a, y = b;
            void Swap() { (x, y) = (y, x); }
            Swap();
            return x * 100 + y;
            """),
        ("local_function_binds_a_captured_variable_by_ref", """
            int x = a, y = b;
            void Add() { ref int r = ref x; r += 10; }
            ref int Pick() => ref y;
            Add();
            Pick() += 20;
            return x * 100 + y;
            """),
        ("local_function_reads_a_variable_passed_to_it_by_ref", """
            int x = a, z = b;
            int Change(ref int other) { other += 3; return z * 100 + x; }
            ref int r = ref x;
            return Change(ref z) * 1000 + Change(ref r);
            """),
        // CASES
    ];
}
