using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaAdvancedContractsTests
{
    [Fact]
    public void AssemblyUsesSupprocomIdentity()
    {
        var assembly = typeof(Cuda).Assembly;

        Assert.Equal("Supprocom.CSharp2CUDA", assembly.GetName().Name);
        Assert.All(assembly.GetExportedTypes(), type => Assert.True(
            type.Namespace?.StartsWith("Supprocom.CSharp2CUDA", StringComparison.Ordinal) == true,
            type.FullName));
    }

    private const string TranspileEmitsAdvancedCudaContractsSource1 = """
            using System;
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static unsafe class AdvancedModule
            {
                [CudaConstant]
                private static readonly int[] RoundOffsets = [1, -2, int.MinValue];

                [CudaGlobal(Name = "advanced_contracts")]
                private static void Run(
                    int* signed32,
                    uint* unsigned32,
                    long* signed64,
                    ulong* unsigned64,
                    double* output)
                {
                    ref int sharedCount = ref shared<int>("sharedCount_buf");
                    Span<int> sharedValues = sharedArray<int>("sharedValues_buf", 8);
                    Span<double> dynamicDoubles = sharedDynamic<double>();
                    Span<int> dynamicIntegers = sharedDynamic<int>();

                    sharedCount = RoundOffsets[0] + AdvancedModule.RoundOffsets[1];
                    sharedValues[0] = sharedCount;
                    dynamicDoubles[0] = 1.0;
                    dynamicIntegers[0] = 2;

                    __threadfence();
                    __threadfence_system();
                    __syncwarp();
                    __syncwarp(0x0000ffffu);
                    int shuffled = __shfl_down_sync(0x0000ffffu, sharedCount, 1u, 16);
                    __nanosleep(32u);

                    atomicAdd(ref signed32[0], 0);
                    atomicExch(ref signed32[0], shuffled);
                    atomicCAS(ref signed32[0], 0, 1);
                    atomicXor(ref signed32[0], 2);
                    atomicMin(ref signed32[0], 3);

                    atomicAdd(ref unsigned32[0], 0u);
                    atomicExch(ref unsigned32[0], 1u);
                    atomicCAS(ref unsigned32[0], 1u, 2u);
                    atomicXor(ref unsigned32[0], 3u);
                    atomicMin(ref unsigned32[0], 4u);

                    _ = (long)atomicAdd(ref *(ulong*)&signed64[0], 0UL);
                    _ = (long)atomicExch(ref *(ulong*)&signed64[0], 1UL);
                    _ = (long)atomicCAS(ref *(ulong*)&signed64[0], 1UL, 2UL);
                    _ = (long)atomicXor(ref *(ulong*)&signed64[0], 3UL);
                    atomicMin(ref signed64[0], 4L);

                    atomicAdd(ref unsigned64[0], 0UL);
                    atomicExch(ref unsigned64[0], 1UL);
                    atomicCAS(ref unsigned64[0], 1UL, 2UL);
                    atomicXor(ref unsigned64[0], 3UL);
                    atomicMin(ref unsigned64[0], 4UL);

                    double a = output[0];
                    double b = output[1];
                    double exact = (a - 2.0) + ((b * 4.0) / 2.0);
                    output[0] = exact + log1p(0.5) + Math.Sqrt(4.0) +
                        exp(1.0) + pow(2.0, 3.0) + double.NaN;
                }
            }
            """;

    [Fact]
    public void TranspileEmitsAdvancedCudaContracts()
    {
        const string source = TranspileEmitsAdvancedCudaContractsSource1;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains(
            "__device__ __constant__ int RoundOffsets[3] = { 1, -2, (-2147483647 - 1) };",
            result.Source,
            StringComparison.Ordinal);
        Assert.Contains("__shared__ int sharedCount_buf;", result.Source, StringComparison.Ordinal);
        Assert.Contains("__shared__ int sharedValues_buf[8];", result.Source, StringComparison.Ordinal);
        Assert.Contains("extern __shared__ double ", result.Source, StringComparison.Ordinal);
        Assert.Contains("extern __shared__ int ", result.Source, StringComparison.Ordinal);
        Assert.Contains("__threadfence();", result.Source, StringComparison.Ordinal);
        Assert.Contains("__threadfence_system();", result.Source, StringComparison.Ordinal);
        Assert.Contains("__syncwarp(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__shfl_down_sync(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__nanosleep(", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicCAS(", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicXor(", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i64_from_bits(", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicAdd(", result.Source, StringComparison.Ordinal);
        Assert.Contains("atomicMin(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dadd_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dsub_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dmul_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__ddiv_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("log1p(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__dsqrt_rn(", result.Source, StringComparison.Ordinal);
        Assert.Contains("exp(", result.Source, StringComparison.Ordinal);
        Assert.Contains("pow(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__longlong_as_double(csharp2cuda_i64_from_bits(0xfff8000000000000ull))", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [MemberData(nameof(InvalidSources))]
    public void TranspileRejectsInvalidAdvancedContract(string statements, string diagnosticId)
    {
        var source = $$"""
            using System;
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static unsafe class InvalidModule
            {
                [CudaGlobal]
                private static void Run(int runtimeValue)
                {
                    {{statements}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(InvalidConstantSources))]
    public void TranspileRejectsInvalidConstantArray(string declaration, string diagnosticId)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class InvalidModule
            {
                {{declaration}}

                [CudaGlobal]
                private static void Run()
                {
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, diagnostic => string.Equals(diagnostic.Id, diagnosticId, StringComparison.Ordinal));
    }

    [Theory]
    [MemberData(nameof(ConstantMutationSources))]
    public void TranspileRejectsConstantArrayMutation(string statement)
    {
        var source = $$"""
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static unsafe class InvalidModule
            {
                [CudaConstant]
                private static readonly int[] Values = [1];

                [CudaGlobal]
                private static void Run()
                {
                    {{statement}}
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);
        var errors = result.Diagnostics
            .Where(static diagnostic => diagnostic.Severity == DiagnosticSeverity.Error)
            .ToArray();

        Assert.False(result.Succeeded);
#pragma warning disable HLQ005 // Exactly one element is a validation invariant; First would silently accept duplicates.
        Assert.Single(errors);
#pragma warning restore HLQ005
        Assert.Equal("CS2CUDA020", errors[0].Id);
        Assert.Empty(result.Source);
    }

    [Fact]
    public void TranspileAllowsSharedStorageInDeviceFunction()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static unsafe class DeviceSharedModule
            {
                [CudaDevice]
                private static int Run()
                {
                    ref int value = ref shared<int>("dev_shared");
                    value = 1;
                    return value;
                }
            }
            """;

        var result = CudaTestCompiler.Transpile(source);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("__shared__ int dev_shared;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ManagedCudaContractsKeepExpectedBehavior()
    {
        Assert.Throws<InvalidOperationException>(static () => _ = Cuda.GlobalTimer());
        Cuda.Unroll();
        Cuda.Unroll(4);
        Cuda.AnyOrder();
    }

    public static TheoryData<string, string> InvalidSources => new()
    {
        { "ref decimal value = ref shared<decimal>(\"dec_scalar\"); _ = value;", "CS2CUDA004" },
        { "Span<decimal> values = sharedArray<decimal>(\"dec_arr\", 8); _ = values;", "CS2CUDA004" },
        { "Span<decimal> values = sharedDynamic<decimal>(); _ = values;", "CS2CUDA004" },
        { "Span<int> values = sharedArray<int>(\"zero_arr\", 0); _ = values;", "CS2CUDA005" },
        { "Span<int> values = sharedArray<int>(\"dyn_arr\", runtimeValue); _ = values;", "CS2CUDA005" },
        { "ref int a = ref shared<int>(\"123bad\"); _ = a;", "CS2CUDA010" },
        { "int x = 0; ref int a = ref shared<int>(\"x\"); _ = a + x;", "CS2CUDA010" },
        { "ref int a = ref shared<int>(\"dup\"); Span<int> b = sharedArray<int>(\"dup\", 4); _ = a + b[0];", "CS2CUDA005" }
    };

    public static TheoryData<string, string> InvalidConstantSources => new()
    {
        { "[CudaConstant] private static int[] Values = [1];", "CS2CUDA013" },
        { "[CudaConstant] private static readonly string[] Values = [\"a\"];", "CS2CUDA014" },
        { "[CudaConstant] private static readonly decimal[] Values = [1m];", "CS2CUDA014" },
        { "[CudaConstant] private static readonly int[,] Values = new int[,] { { 1 } };", "CS2CUDA014" },
        { "[CudaConstant] private static readonly int[] Values = [];", "CS2CUDA016" },
        {
            "[CudaConstant] private static readonly int[] Values = [GetValue()]; private static int GetValue() => 1;",
            "CS2CUDA016"
        }
    };

    public static TheoryData<string> ConstantMutationSources => new()
    {
        "Values[0] = 2;",
        "InvalidModule.Values[0] += 2;",
        "++Values[0];",
        "Values[0]++;",
        "--Values[0];",
        "Values[0]--;",
        "atomicAdd(ref Values[0], 1);",
        "atomicExch(ref Values[0], 1);",
        "atomicCAS(ref Values[0], 0, 1);",
        "atomicXor(ref Values[0], 1);",
        "atomicMin(ref Values[0], 1);"
    };

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
