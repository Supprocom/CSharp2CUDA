using System.Runtime.InteropServices;
using Microsoft.CodeAnalysis;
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
    [InlineData("assigned_later", "int* p; p = stackalloc int[4]; r[0] = p[0];")]
    [InlineData("conditional", "int* p = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = p[0];")]
    [InlineData("argument", "r[0] = Use(stackalloc int[4]);")]
    [InlineData("implicit_argument", "r[0] = Use(stackalloc[] { 7 });")]
    [InlineData("conditional_span", "System.Span<int> s = p0 > 0 ? stackalloc int[4] : stackalloc int[8]; r[0] = s[0];")]
    [InlineData("variable_length", "int* p = stackalloc int[p0]; r[0] = p[0];")]
    public void TranspileRefusesStackAllocWhereItIsNotADeclarationInitializer(string name, string statement)
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class RefusedModule
            {
                private static int Use(Span<int> s) => s[0];

                [CudaGlobal(Name = "k")]
                private static void K(int* r, int p0)
                {
                    {{statement}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded, name);
        Assert.NotEmpty(result.Diagnostics.Where(static d => d.Severity == DiagnosticSeverity.Error));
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
        var holderPlacement = placement is "property" or "accessor" or "constructor";
        var constructorBody = placement is "constructor" ? $"{Body} X = v[0] + x;" : "X = x;";
        // A struct member that nothing reaches is refused, so the property is there only when it is called.
        var holderProperty = placement is "property" or "accessor"
            ? $"{At("property")} public int Prop {{ {At("accessor")} get {{ {Body} return v[0]; }} }}"
            : string.Empty;
        var methodBody = placement switch
        {
            "local_function_in_method" => $"int Local() {{ {Body} return v[0]; }} return Local();",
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

            {{(string.Equals(placement, "module", StringComparison.Ordinal) ? (withAttribute ? "[module: SkipLocalsInit]" : string.Empty) : string.Empty)}}

            internal unsafe struct Holder
            {
                public int X;

                {{At("constructor")}}
                public Holder(int x) { {{constructorBody}} }

                {{holderProperty}}
            }

            {{At("type")}}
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
