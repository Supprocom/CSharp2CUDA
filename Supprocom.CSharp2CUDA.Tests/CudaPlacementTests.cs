using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaPlacementTests
{
    private static CudaTranspilationResult Transpile(string members, CudaTranspilationOptions? options = null) =>
        CudaTestCompiler.Transpile(
            $$"""
            using System.Runtime.CompilerServices;
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            namespace Demo;

            [TranspileToCUDA]
            internal static unsafe class Placed
            {
                {{members}}
            }
            """,
            options,
            "/placement/demo.cs");

    private static string Describe(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Theory]
    [InlineData("NoInlining", "__noinline__")]
    [InlineData("AggressiveInlining", "__forceinline__")]
    public void DeviceFunctionCarriesTheKeywordInPrototypeAndDefinition(string inlining, string keyword)
    {
        var result = Transpile($$"""
            [CudaDevice, MethodImpl(MethodImplOptions.{{inlining}})]
            private static int Twice(int value) => value * 2;

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = Twice(3); }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Equal(2, Count(result.Source, "__device__ " + keyword + " int Twice("));
        var other = string.Equals(keyword, "__noinline__", StringComparison.Ordinal) ? "__forceinline__" : "__noinline__";
        Assert.DoesNotContain("__device__ " + other + " int Twice", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InferredFunctionCarriesTheKeyword()
    {
        var result = Transpile("""
            [MethodImpl(MethodImplOptions.NoInlining)]
            private static int Twice(int value) => value * 2;

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = Twice(3); }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Equal(2, Count(result.Source, "__device__ __noinline__ int "));
    }

    [Fact]
    public void FunctionsWithoutTheAttributeAreUnchanged()
    {
        var result = Transpile("""
            [CudaDevice]
            private static int Twice(int value) => value * 2;

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = Twice(3); }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Equal(2, Count(result.Source, "__device__ int Twice("));
        Assert.DoesNotContain("__noinline__", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ __forceinline__ int Twice", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void InlineOnAKernelIsReported()
    {
        var result = Transpile("""
            [CudaGlobal, MethodImpl(MethodImplOptions.NoInlining)]
            private static void Kernel(int* output) { output[0] = 1; }
            """);
        CudaTestCompiler.AssertRefused(result);
        Assert.Contains(result.Diagnostics, static d => d.Id is "CS2CUDA013" or "CS2CUDA067");
    }

    [Theory]
    [InlineData("CudaExternal")]
    [InlineData("CudaExternalDevice")]
    public void InlineOnAnExternalIsReported(string external)
    {
        var result = Transpile($$"""
            [{{external}}, MethodImpl(MethodImplOptions.AggressiveInlining)]
            private static extern int Outside(int value);

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = Outside(1); }
            """);
        CudaTestCompiler.AssertRefused(result);
        Assert.Contains(result.Diagnostics, static d => d.Id is "CS2CUDA013" or "CS2CUDA067");
    }

    [Fact]
    public void ConstantInitializedReadOnlyArrayEmitsDeviceConstantInitializer()
    {
        var result = Transpile("""
            [CudaConstant]
            private static readonly int[] T = [1, 2, 3];

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = T[1]; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int T[3] = { 1, 2, 3 };", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstantScalarEmitsDeviceConstantWithoutCS2CUDA013()
    {
        var result = Transpile("""
            [CudaConstant]
            private static int T = 5;

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = T; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int T = 5;", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA013", StringComparison.Ordinal));
    }

    [Fact]
    public void ConstantLengthDeclaredArrayEmitsUninitializedDeviceConstantArray()
    {
        var result = Transpile("""
            [CudaConstant(Length = 3)]
            private static int[] T = new int[3];

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = T[0]; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int T[3];", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void KernelWritingToConstantScalarReportsCS2CUDA031()
    {
        var result = Transpile("""
            [CudaConstant]
            private static int T = 5;

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                T = 7;
                output[0] = T;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void KernelWritingToConstantArrayReportsCS2CUDA031()
    {
        var result = Transpile("""
            [CudaConstant(Length = 3)]
            private static int[] T = new int[3];

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                T[0] = 7;
                output[0] = T[0];
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void DeviceMemoryReadOnlyArrayWithInitializerEmitsDeviceArrayInitializer()
    {
        var result = Transpile("""
            [CudaDeviceMemory]
            private static readonly int[] T = [1, 2, 3];

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = T[1]; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ int T[3] = { 1, 2, 3 };", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__ int T", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ParametersDefaultToConstantMemory()
    {
        var result = Transpile("""
            [CudaParameter] public static int[] Weights = [4, 5, 6];
            [CudaGlobal] private static void Kernel(int* output) { output[0] = Weights[1]; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int Weights[3] = { 4, 5, 6 };", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Weights)[1]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ConstantArrayLengthFoldsToTheLiteral()
    {
        var result = Transpile("""
            [CudaConstant]
            private static readonly int[] Table = [1, 2, 3, 4, 5];

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                System.Span<int> shared = sharedArray<int>("shared_buf", Table.Length);
                shared[0] = Table.Length;
                int sum = 0;
                for (var i = 0; i < Table.Length; i++) sum += Table[i];
                output[0] = sum + shared[0];
            }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.DoesNotContain("Table.length", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("(csharp2cuda_readonly_array_view<int>(Table, 5)).get_length()", result.Source, StringComparison.Ordinal);
        Assert.Contains("shared_buf[5];", result.Source, StringComparison.Ordinal);
    }
}
