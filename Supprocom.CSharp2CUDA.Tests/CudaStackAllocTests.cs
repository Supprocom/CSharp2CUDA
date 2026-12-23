using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaStackAllocTests
{
    [Fact]
    public void TranspileClearsStackAllocWithoutInitializer()
    {
        var result = CudaTestCompiler.Transpile(Source(string.Empty, string.Empty));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("[16] = {};", result.Source, StringComparison.Ordinal);
        Assert.Contains("[4] = {};", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TranspileKeepsInitializerOfStackAllocWithInitializer()
    {
        var result = CudaTestCompiler.Transpile(Source(string.Empty, string.Empty));

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("[4] = { 1, 2, 3, 4 };", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("type")]
    [InlineData("module")]
    public void TranspileDoesNotClearStackAllocWhenSkipLocalsInitApplies(string placement)
    {
        var result = CudaTestCompiler.Transpile(placement switch
        {
            "type" => Source("[SkipLocalsInit]", string.Empty),
            _ => Source(string.Empty, "[module: SkipLocalsInit]"),
        });

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.DoesNotContain("[16] = {};", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("[4] = {};", result.Source, StringComparison.Ordinal);
        Assert.Contains("[4] = { 1, 2, 3, 4 };", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("method")]
    [InlineData("property")]
    [InlineData("accessor")]
    [InlineData("constructor")]
    [InlineData("type")]
    [InlineData("module")]
    [InlineData("local_function_in_method")]
    [InlineData("local_function")]
    [InlineData("local_function_type")]
    [InlineData("local_function_module")]
    public void TranspileStackAllocClearFollowsSkipLocalsInitPlacement(string placement)
    {
        var without = CudaTestCompiler.Transpile(PlacementSource(placement, withAttribute: false));
        var with = CudaTestCompiler.Transpile(PlacementSource(placement, withAttribute: true));

        Assert.True(without.Succeeded, FormatDiagnostics(without.Diagnostics));
        Assert.True(with.Succeeded, FormatDiagnostics(with.Diagnostics));
        Assert.Contains("[6] = {};", without.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("[6] = {};", with.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("argument_span", "r[0] = Use(stackalloc int[4]);")]
    [InlineData("argument_read_only_span", "r[0] = Read(stackalloc int[4]);")]
    [InlineData("argument_with_initializer", "r[0] = Use(stackalloc int[] { 7, 8 });")]
    [InlineData("argument_implicit", "r[0] = Use(stackalloc[] { 7 });")]
    [InlineData("argument_generic", "r[0] = First<int>(stackalloc int[4]);")]
    [InlineData("conditional_span", "Span<int> s = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = s.Length;")]
    [InlineData("conditional_read_only_span", "ReadOnlySpan<int> s = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = s.Length;")]
    [InlineData("switch_expression", "Span<int> s = p0 switch { 0 => stackalloc int[4], _ => stackalloc int[8] }; r[0] = s.Length;")]
    [InlineData("assignment", "scoped Span<int> s = default; s = stackalloc int[4]; r[0] = s.Length;")]
    [InlineData("nested_length", "r[0] = (stackalloc int[4]).Length;")]
    [InlineData("nested_element", "r[0] = (stackalloc[] { 1, 2 })[1] + p0;")]
    [InlineData("return", "r[0] = Returns();")]
    [InlineData("parenthesized", "Span<int> s = (stackalloc int[4]); r[0] = s.Length;")]
    [InlineData("sliced", "Span<int> s = (stackalloc int[8]).Slice(2); r[0] = s.Length;")]
    [InlineData("for_initializer", "for (Span<int> s = stackalloc int[4]; r[0] < s.Length; r[0]++) { }")]
    [InlineData("implicit_declaration", "int* s = stackalloc[] { 1, 2 }; r[0] = s[0];")]
    [InlineData("variable_length", "int* p = stackalloc int[p0]; r[0] = p[0];")]
    [InlineData("in_local_function", "int L() => Use(stackalloc int[4]); r[0] = L();")]
    public void TranspileRefusesStackAllocWhereItIsNotADeclarationInitializer(string name, string statement)
    {
        ArgumentNullException.ThrowIfNull(statement);
        var source = RefusedSource(statement);

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded, name);
        Assert.Empty(result.Source);
        var errors = result.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error).ToArray();
        Assert.True(
            errors.All(static d => string.Equals(d.Id, "CS2CUDA005", StringComparison.Ordinal)),
            FormatDiagnostics(errors));
        Assert.Equal(
            StackAllocPositions(source),
            errors.Select(static d => d.Location.GetLineSpan().StartLinePosition).Order());
    }

    private static string RefusedSource(string statement)
    {
        // Returns() holds a stackalloc of its own, so it is there only when it is called.
        var returns = statement.Contains("Returns()", StringComparison.Ordinal)
            ? "private static int Returns() { return (stackalloc int[3]).Length; }"
            : string.Empty;
        return $$"""
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class RefusedModule
            {
                private static int Use(Span<int> s) => s[0];
                private static int Read(ReadOnlySpan<int> s) => s[0];
                private static int First<T>(Span<T> s) => s.Length;
                {{returns}}

                [CudaGlobal(Name = "k")]
                private static void K(int* r, int p0)
                {
                    {{statement}}
                }
            }
            """;
    }

    private static List<LinePosition> StackAllocPositions(string source)
    {
        var lines = SourceText.From(source).Lines;
        var positions = new List<LinePosition>();
        for (var index = source.IndexOf("stackalloc", StringComparison.Ordinal);
             index >= 0;
             index = source.IndexOf("stackalloc", index + 1, StringComparison.Ordinal))
        {
            positions.Add(lines.GetLinePosition(index));
        }
        return positions;
    }

    [CudaTheory]
    [InlineData("static_local", "static int L(int i) { int* v = stackalloc int[4]; var read = v[i]; v[i] = 7; return read; } r[0] = L(p0) + L(p0);")]
    [InlineData("span_local", "int L(int i) { Span<int> v = stackalloc int[4]; var read = v[i] + v.Length; v[i] = 7; return read; } r[0] = L(p0) + L(p0);")]
    [InlineData("initialized", "int L(int i) { int* v = stackalloc int[4] { 1, 2, 3, 4 }; return v[i]; } r[0] = L(p0);")]
    [InlineData("in_loop", "int L(int i) { var sum = 0; for (var k = 0; k < 3; k++) { int* v = stackalloc int[4]; sum += v[i]; v[i] = 5; } return sum; } r[0] = L(p0);")]
    [InlineData("nested", "int L(int i) { int M(int j) { Span<int> w = stackalloc int[4]; w[j] += j + 1; return w[j]; } int* v = stackalloc int[4]; v[i] += M(i); return v[i]; } r[0] = L(p0);")]
    public unsafe void CudaStackAllocInLocalFunctionReadsAsManagedCodeDoes(string name, string statement)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class LocalModule
            {
                [CudaGlobal(Name = "k")]
                private static void K(int* index, int* unused, int* r)
                {
                    int p0 = index[0];
                    {{statement}}
                }
            }
            """);
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        foreach (var index in new[] { 0, 3 })
            Assert.Equal(ManagedLocal(name, index), Run(runtime, "k", index));
    }

    private static unsafe int ManagedLocal(string name, int p0)
    {
        static int Static(int i) { int* v = stackalloc int[4]; var read = v[i]; v[i] = 7; return read; }
        int Spanned(int i) { Span<int> v = stackalloc int[4]; var read = v[i] + v.Length; v[i] = 7; return read; }
        int Initialized(int i) { int* v = stackalloc int[4] { 1, 2, 3, 4 }; return v[i]; }
        int InLoop(int i) { var sum = 0; for (var k = 0; k < 3; k++) { sum += Fresh(i); } return sum; }
        static int Fresh(int i) { int* v = stackalloc int[4]; var read = v[i]; v[i] = 5; return read; }
        int Nested(int i)
        {
            int M(int j) { Span<int> w = stackalloc int[4]; w[j] += j + 1; return w[j]; }
            int* v = stackalloc int[4];
            v[i] += M(i);
            return v[i];
        }
        return name switch
        {
            "static_local" => Static(p0) + Static(p0),
            "span_local" => Spanned(p0) + Spanned(p0),
            "initialized" => Initialized(p0),
            "in_loop" => InLoop(p0),
            _ => Nested(p0),
        };
    }

    [CudaFact]
    public void CudaStackAllocAndNewArrayReadZeroAsManagedCodeDoes()
    {
        var result = CudaTestCompiler.Transpile(Source(string.Empty, string.Empty));
        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);

        var failures = new List<string>();
        foreach (var index in new[] { 0, 7, 15 })
        {
            Check(failures, "s_ptr_int", index, ManagedPointerInt(index), Run(runtime, "s_ptr_int", index));
            Check(failures, "s_span_int", index, ManagedSpanInt(index), Run(runtime, "s_span_int", index));
            Check(failures, "s_ptr_double", index, ManagedPointerDouble(index), Run(runtime, "s_ptr_double", index));
            Check(failures, "s_new_array", index, ManagedNewArray(index), Run(runtime, "s_new_array", index));
        }
        foreach (var index in new[] { 0, 3 })
        {
            Check(failures, "s_ptr_struct", index, ManagedPointerStruct(index), Run(runtime, "s_ptr_struct", index));
            Check(failures, "s_span_struct", index, ManagedSpanStruct(index), Run(runtime, "s_span_struct", index));
        }
        foreach (var index in new[] { 1, 2, 3 })
            Check(failures, "s_span_write", index, ManagedSpanWrite(index), Run(runtime, "s_span_write", index));
        Check(failures, "s_loop", 0, ManagedLoop(), Run(runtime, "s_loop", 0));
        Check(failures, "s_default_struct", 0, 0, Run(runtime, "s_default_struct", 0));
        Check(failures, "s_branch", 0, 0, Run(runtime, "s_branch", 0));
        Assert.True(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static int ManagedSpanWrite(int index)
    {
        FillInts();
        Span<int> a = stackalloc int[4];
        a[0] = 9;
        return a[index];
    }

    private static unsafe int ManagedLoop()
    {
        var sum = 0;
        for (var k = 0; k < 3; k++)
            sum += ManagedLoopBody();
        return sum;
    }

    private static unsafe int ManagedLoopBody()
    {
        int* v = stackalloc int[4];
        var read = v[0] + v[1];
        v[0] = 5;
        v[1] = 10;
        return read;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct Pair
    {
        public int A;
        public double B;
    }

    private static unsafe int ManagedPointerInt(int index)
    {
        FillInts();
        int* values = stackalloc int[16];
        return values[index];
    }

    private static int ManagedSpanInt(int index)
    {
        FillInts();
        Span<int> values = stackalloc int[16];
        return values[index];
    }

    private static unsafe int ManagedPointerDouble(int index)
    {
        FillDoubles();
        double* values = stackalloc double[16];
        return values[index] == 0.0 ? 0 : 1;
    }

    private static int ManagedNewArray(int index)
    {
        FillInts();
        var values = new int[18];
        return values[index];
    }

    private static unsafe int ManagedPointerStruct(int index)
    {
        FillPairs();
        Pair* values = stackalloc Pair[4];
        return values[index].A;
    }

    private static int ManagedSpanStruct(int index)
    {
        FillPairs();
        Span<Pair> values = stackalloc Pair[4];
        return values[index].A;
    }

    private static unsafe void FillInts()
    {
        int* values = stackalloc int[16];
        for (var index = 0; index < 16; index++)
            values[index] = 7;
    }

    private static unsafe void FillDoubles()
    {
        double* values = stackalloc double[16];
        for (var index = 0; index < 16; index++)
            values[index] = 7.5;
    }

    private static unsafe void FillPairs()
    {
        Pair* values = stackalloc Pair[4];
        for (var index = 0; index < 4; index++)
        {
            values[index].A = 7;
            values[index].B = 7.5;
        }
    }

    private static void Check(List<string> failures, string kernel, int index, int managed, int cuda)
    {
        if (managed != cuda)
            failures.Add($"{kernel}[{index}]: C# {managed}, CUDA {cuda}");
    }

    private static int Run(CudaTestRuntime runtime, string kernel, int argument)
    {
        var input = runtime.Allocate<int>([argument]);
        var unused = runtime.Allocate<int>([0]);
        var output = runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, input, unused, output);
            return runtime.Read<int>(output, 1)[0];
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(unused);
            runtime.Free(input);
        }
    }

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));

    private static string Source(string typeAttribute, string moduleAttribute) =>
        string.Join(
            Environment.NewLine,
            SourceHeaderAndHelpers(typeAttribute, moduleAttribute),
            SourcePointerKernels(),
            SourceOtherKernels(),
            SourceControlKernels());

    private static string SourceHeaderAndHelpers(string typeAttribute, string moduleAttribute) =>
        $$"""
        using System;
        using System.Runtime.CompilerServices;
        using Supprocom.CSharp2CUDA;

        {{moduleAttribute}}

        internal struct Pair
        {
            public int A;
            public double B;
        }

        {{typeAttribute}}
        [TranspileToCUDA]
        internal static unsafe class StackModule
        {
            [CudaDevice]
            private static void FillInts()
            {
                int* values = stackalloc int[16];
                for (int i = 0; i < 16; i++)
                    values[i] = 7;
            }

            [CudaDevice]
            private static void FillDoubles()
            {
                double* values = stackalloc double[16];
                for (int i = 0; i < 16; i++)
                    values[i] = 7.5;
            }

            [CudaDevice]
            private static void FillPairs()
            {
                Pair* values = stackalloc Pair[4];
                for (int i = 0; i < 4; i++)
                {
                    values[i].A = 7;
                    values[i].B = 7.5;
                }
            }
        """;

    private static string SourcePointerKernels() =>
        $$"""
            [CudaGlobal(Name = "s_ptr_int")]
            private static void PointerInt(int* index, int* unused, int* result)
            {
                FillInts();
                int* values = stackalloc int[16];
                result[0] = values[index[0]];
            }

            [CudaGlobal(Name = "s_span_int")]
            private static void SpanInt(int* index, int* unused, int* result)
            {
                FillInts();
                Span<int> values = stackalloc int[16];
                result[0] = values[index[0]];
            }

            [CudaGlobal(Name = "s_ptr_double")]
            private static void PointerDouble(int* index, int* unused, int* result)
            {
                FillDoubles();
                double* values = stackalloc double[16];
                result[0] = values[index[0]] == 0.0 ? 0 : 1;
            }

            [CudaGlobal(Name = "s_ptr_struct")]
            private static void PointerStruct(int* index, int* unused, int* result)
            {
                FillPairs();
                Pair* values = stackalloc Pair[4];
                result[0] = values[index[0]].A;
            }

            [CudaGlobal(Name = "s_span_struct")]
            private static void SpanStruct(int* index, int* unused, int* result)
            {
                FillPairs();
                Span<Pair> values = stackalloc Pair[4];
                result[0] = values[index[0]].A;
            }
        """;

    private static string SourceOtherKernels() =>
        $$"""
            [CudaGlobal(Name = "s_span_write")]
            private static void SpanWrite(int* index, int* unused, int* result)
            {
                FillInts();
                Span<int> a = stackalloc int[4];
                a[0] = 9;
                result[0] = a[index[0]];
            }

            [CudaGlobal(Name = "s_loop")]
            private static void Loop(int* index, int* unused, int* result)
            {
                int sum = 0;
                for (int k = 0; k < 3; k++)
                {
                    int* v = stackalloc int[4];
                    sum += v[0] + v[1];
                    v[0] = 5;
                    v[1] = 10;
                }
                result[0] = sum;
            }
        """;

    private static string SourceControlKernels() =>
        $$"""

            [CudaGlobal(Name = "s_new_array")]
            private static void NewArray(int* index, int* unused, int* result)
            {
                FillInts();
                int[] values = new int[18];
                result[0] = values[index[0]];
            }

            [CudaGlobal(Name = "s_default_struct")]
            private static void DefaultStruct(int* index, int* unused, int* result)
            {
                FillPairs();
                Pair value = default;
                result[0] = value.A;
            }

            [CudaGlobal(Name = "s_branch")]
            private static void Branch(int* index, int* unused, int* result)
            {
                int x;
                if (index[0] > 0)
                    x = 5;
                else
                    x = 6;
                int y = 0;
                if (index[0] > 100)
                    y = 3;
                result[0] = x + y - 6;
            }

            [CudaGlobal(Name = "s_initialized")]
            private static void Initialized(int* index, int* unused, int* result)
            {
                FillInts();
                int* values = stackalloc int[4] { 1, 2, 3, 4 };
                result[0] = values[index[0]];
            }
        }
        """;

    private static string PlacementSource(string placement, bool withAttribute)
    {
        var attribute = withAttribute ? "[SkipLocalsInit]" : string.Empty;
        string At(string name) => string.Equals(placement, name, StringComparison.Ordinal) ? attribute : string.Empty;
        const string Body = "int* v = stackalloc int[6];";
        var local = placement is "local_function_in_method" or "local_function" or
            "local_function_type" or "local_function_module";
        var holderPlacement = placement is "property" or "accessor" or "constructor";
        var constructorBody = placement is "constructor" ? $"{Body} X = v[0] + x;" : "X = x;";
        // A struct member that nothing reaches is refused, so the property is there only when it is called.
        var holderProperty = placement is "property" or "accessor"
            ? $"{At("property")} public int Prop {{ {At("accessor")} get {{ {Body} return v[0]; }} }}"
            : string.Empty;
        var methodBody = placement switch
        {
            _ when local => $"{At("local_function")} int Local() {{ {Body} return v[0]; }} return Local();",
            _ when holderPlacement => "return 0;",
            _ => $"{Body} return v[0];",
        };
        var call = placement switch
        {
            "property" or "accessor" => "new Holder(p0).Prop",
            "constructor" => "new Holder(p0).X",
            _ => "Prop()",
        };
        return $$"""
            using System;
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;

            {{(placement is "module" or "local_function_module" ? (withAttribute ? "[module: SkipLocalsInit]" : string.Empty) : string.Empty)}}

            internal unsafe struct Holder
            {
                public int X;

                {{At("constructor")}}
                public Holder(int x) { {{constructorBody}} }

                {{holderProperty}}
            }

            {{(placement is "type" or "local_function_type" ? attribute : string.Empty)}}
            [TranspileToCUDA]
            internal static unsafe class PlacementModule
            {
                {{(placement is "method" or "local_function_in_method" ? attribute : string.Empty)}}
                private static int Prop() { {{methodBody}} }

                [CudaGlobal(Name = "k")]
                private static void K(int* r, int p0)
                {
                    r[0] = {{call}};
                }
            }
            """;
    }
}
