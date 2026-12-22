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
    // operand changes it: every temporary has the variable's own type. NVRTC rejects the module otherwise.
    // Pointer increment is not translated, so it has no case here.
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
            Assert.Equal(30203, runtime.Read<int>(output, 1)[0]);
        }
        finally
        {
            runtime.Free(output);
            runtime.Free(input);
        }
    }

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
                p = p + 1;
                Step(ref p);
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
