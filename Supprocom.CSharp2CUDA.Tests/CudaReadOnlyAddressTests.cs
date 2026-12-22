using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaReadOnlyAddressTests
{
    [Theory]
    [InlineData("[CudaReadOnly] Block* blocks", "Probe(blocks)", "return Take(in blocks[0]);", "Block", true)]
    [InlineData("[CudaReadOnly] Block* blocks", "Probe(blocks)", "return TakeInt(in blocks[0].rows);", "int", true)]
    [InlineData("[CudaReadOnly] Block* blocks", "Probe(blocks)", "return TakeInt(in blocks->rows);", "int", true)]
    [InlineData("[CudaReadOnly] Block* blocks", "Probe(blocks)", "return TakeInt(in (*blocks).rows);", "int", true)]
    [InlineData(
        "[CudaReadOnly] Block* blocks",
        "Probe(blocks)",
        "ref readonly Block local = ref blocks[1]; return Take(in local);",
        "Block", true)]
    [InlineData(
        "[CudaReadOnly] Block* blocks",
        "Probe(blocks)",
        "ulong address = (ulong)&blocks[0]; return (int)address;",
        "Block", true)]
    [InlineData(
        "[CudaReadOnly] Block* blocks",
        "Probe(blocks)",
        "ulong address = (ulong)(blocks + 1); return (int)address;",
        "Block",
        false)]
    [InlineData("in Block value", "Probe(in blocks[0])", "return Take(in value);", "Block", true)]
    [InlineData("in Block value", "Probe(in blocks[0])", "return TakeInt(in value.rows);", "int", true)]
    [InlineData("in Block value", "Probe(in blocks[0])", "return TakeInt(in value.fixedValue);", "int", true)]
    [InlineData("Block* blocks", "Probe(blocks)", "return TakeInt(in blocks->fixedValue);", "int", true)]
    public void TranspileDeclaresConstPointerTemporariesForReadOnlyPlaces(
        string parameter,
        string call,
        string body,
        string pointee,
        bool expectsTemporary)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            internal struct Block
            {
                public int rows;
                public readonly int fixedValue;
            }

            [TranspileToCUDA]
            internal static unsafe class ReadOnlyAddressModule
            {
                [CudaDevice]
                private static int Take(in Block value) => value.rows;

                [CudaDevice]
                private static int TakeInt(in int value) => value;

                [CudaDevice]
                private static int Probe({{parameter}})
                {
                    {{body}}
                }

                [CudaGlobal(Name = "read_only_address")]
                private static void Run([CudaReadOnly] Block* blocks, int* output)
                {
                    output[0] = {{call}};
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var probe = ExtractProbeDefinition(result.Source);
        Assert.DoesNotContain(
            probe,
            line => line.TrimStart().StartsWith(
                $"{pointee}* csharp2cuda_temp_",
                StringComparison.Ordinal));
        if (expectsTemporary)
        {
            Assert.Contains(
                probe,
                line => line.TrimStart().StartsWith(
                    $"const {pointee}* csharp2cuda_temp_",
                    StringComparison.Ordinal));
        }
        else
        {
            Assert.Contains("const Block* blocks", probe[0], StringComparison.Ordinal);
        }
    }

    // A pointer variable declared as a pointer to const is reassigned, passed by ref, and saved before a later
    // operand changes it, and is incremented: every temporary has the variable's own type. NVRTC rejects the module otherwise.
    [CudaFact]
    public void CudaCompilesAndRunsChangesOfReadOnlyPointerVariables()
    {
        var result = CudaTestCompiler.Transpile(PointerVariableSource);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var input = runtime.Allocate<int>([0, 1, 2, 3, 4, 5, 6, 7]);
        var output = runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch("walk", 1, 1, 0, input, output);
            Assert.Equal(40304, runtime.Read<int>(output, 1)[0]);
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(input);
        }
    }

    // &q and a ref local of a pointer variable declared as a pointer to const have the type const T**.
    [CudaFact]
    public void CudaCompilesAndReadsThroughTheAddressOfAReadOnlyPointerVariable() =>
        Assert.Equal(33, RunOnce(PointerAliasSource, "alias"));

    // C# runs Bump on a copy of an element of a readonly inline array.
    [CudaFact]
    public void CudaCallsAMemberOfAReadOnlyInlineArrayElementOnACopy() =>
        Assert.Equal(708, RunOnce(ReadOnlyElementSource, "element"));

    // The emitted cast gives a plain T*, so the value saved before Step changes p is one too.
    [CudaFact]
    public void CudaPassesACastOfAReadOnlyPointerToAPlainPointerParameter() =>
        Assert.Equal(304, RunOnce(PointerCastSource, "cast"));

    [Theory]
    [InlineData("*(uint*)p = 1u;")]
    [InlineData("((uint*)p)[1] = 1u;")]
    [InlineData("*((uint*)p + 1) += 1u;")]
    [InlineData("uint* w = (uint*)p; *w = 1u;")]
    [InlineData("uint* w = (uint*)p + 1; w[0]++;")]
    [InlineData("Set(ref *(uint*)p);")]
    public void TranspileRefusesAWriteThroughACastOfAReadOnlyPointer(string statement)
    {
        var result = CudaTestCompiler.Transpile($$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class ReadOnlyCastWriteModule
            {
                [CudaDevice]
                private static void Set(ref uint value)
                {
                    value = 1u;
                }

                [CudaGlobal(Name = "write")]
                private static void Run([CudaReadOnly] int* p)
                {
                    {{statement}}
                }
            }
            """);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static item => string.Equals(item.Id, "CS2CUDA031", StringComparison.Ordinal));
    }

    private static int RunOnce(string source, string kernel)
    {
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        using var runtime = CudaTestRuntime.Create(result.Source);
        var input = runtime.Allocate<int>([0, 1, 2, 3, 4, 5, 6, 7]);
        var output = runtime.Allocate<int>([-1]);
        try
        {
            runtime.Launch(kernel, 1, 1, 0, input, output);
            return runtime.Read<int>(output, 1)[0];
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(input);
        }
    }

    private const string PointerAliasSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ReadOnlyPointerAliasModule
        {
            [CudaDevice]
            private static int Alias([CudaReadOnly] int* p)
            {
                int* q = p + 1;
                int** address = &q;
                ref int* alias = ref q;
                alias = alias + 2;
                return **address * 10 + *alias;
            }

            [CudaGlobal(Name = "alias")]
            private static void Run([CudaReadOnly] int* input, int* output)
            {
                output[0] = Alias(input);
            }
        }
        """;

    private const string ReadOnlyElementSource = """
        using System.Runtime.CompilerServices;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ReadOnlyElementModule
        {
            public struct Counter
            {
                public int V;
                public void Bump()
                {
                    V++;
                }
            }

            [InlineArray(2)]
            public struct Two
            {
                private Counter _element;
            }

            public struct Holder
            {
                public Two Items;
            }

            [CudaDevice]
            private static int Read(in Holder holder)
            {
                holder.Items[0].Bump();
                return holder.Items[0].V;
            }

            [CudaGlobal(Name = "element")]
            private static void Run(int* input, int* output)
            {
                Holder holder = default;
                holder.Items[0].V = input[7];
                int copied = Read(in holder);
                holder.Items[0].Bump();
                output[0] = copied * 100 + holder.Items[0].V;
            }
        }
        """;

    private const string PointerCastSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ReadOnlyPointerCastModule
        {
            [CudaDevice]
            private static int Step([CudaReadOnly] ref int* p)
            {
                p = p + 1;
                return 0;
            }

            [CudaDevice]
            private static int First(uint* x, int d) => (int)*x * 10 + d;

            [CudaDevice]
            private static int Cast([CudaReadOnly] int* p) => First((uint*)p, Step(ref p)) * 10 + *p;

            [CudaGlobal(Name = "cast")]
            private static void Run([CudaReadOnly] int* input, int* output)
            {
                output[0] = Cast(input + 3);
            }
        }
        """;

    private const string PointerVariableSource = """
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class ReadOnlyPointerVariableModule
        {
            [CudaDevice]
            private static int Step([CudaReadOnly] ref int* p)
            {
                p = p + 1;
                return 0;
            }

            [CudaDevice]
            private static int First([CudaReadOnly] int* x, int d) => *x * 10 + d;

            [CudaDevice]
            private static int Walk([CudaReadOnly] int* p)
            {
                int* q = p + 1;
                q = q + 1;
                Step(ref q);
                q++;
                p = p + 1;
                Step(ref p);
                p += 1;
                return *q * 10000 + First(p, Step(ref p)) * 10 + *p;
            }

            [CudaGlobal(Name = "walk")]
            private static void Run([CudaReadOnly] int* input, int* output)
            {
                output[0] = Walk(input);
            }
        }
        """;

    private static string[] ExtractProbeDefinition(string source)
    {
        var lines = source.Split('\n');
        var start = Array.FindIndex(
            lines,
            static line => line.StartsWith("__device__", StringComparison.Ordinal) &&
                line.Contains(" Probe(", StringComparison.Ordinal) &&
                !line.TrimEnd().EndsWith(';'));
        Assert.True(start >= 0, "Probe definition not found.");
        var end = Array.FindIndex(
            lines,
            start,
            static line => string.Equals(line.TrimEnd(), "}", StringComparison.Ordinal));
        Assert.True(end > start, "Probe definition is not closed.");
        return lines[start..(end + 1)];
    }
}
