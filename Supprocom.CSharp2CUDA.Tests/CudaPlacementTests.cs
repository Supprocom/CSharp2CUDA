using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaPlacementTests
{
    private static CudaTranspilationResult Transpile(string members, CudaTranspilationOptions? options = null) =>
        CudaTranspiler.TranspileSources(
            [new CudaSourceText("/placement/demo.cs", $$"""
                using Supprocom.CSharp2CUDA;

                namespace Demo;

                [TranspileToCUDA]
                internal static unsafe class Placed
                {
                    {{members}}
                }
                """)],
            options: options);

    private static string Describe(CudaTranspilationResult result) =>
        string.Join(Environment.NewLine, result.Diagnostics.Select(static diagnostic => diagnostic.ToString()));

    private static void AssertFailsWith(CudaTranspilationResult result, string id)
    {
        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, diagnostic =>
            string.Equals(diagnostic.Id, id, StringComparison.Ordinal));
    }

    private static int Count(string text, string value) =>
        text.Split(value, StringSplitOptions.None).Length - 1;

    [Theory]
    [InlineData("Never", "__noinline__")]
    [InlineData("Always", "__forceinline__")]
    public void DeviceFunctionCarriesTheKeywordInPrototypeAndDefinition(string inlining, string keyword)
    {
        var result = Transpile($$"""
            [CudaDevice, CudaInline(CudaInlining.{{inlining}})]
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
            [CudaInline(CudaInlining.Never)]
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
            [CudaGlobal, CudaInline(CudaInlining.Never)]
            private static void Kernel(int* output) { output[0] = 1; }
            """);
        AssertFailsWith(result, "CS2CUDA013");
    }

    [Theory]
    [InlineData("CudaExternal")]
    [InlineData("CudaExternalDevice")]
    public void InlineOnAnExternalIsReported(string external)
    {
        var result = Transpile($$"""
            [{{external}}, CudaInline(CudaInlining.Always)]
            private static extern int Outside(int value);

            [CudaGlobal]
            private static void Kernel(int* output) { output[0] = Outside(1); }
            """);
        AssertFailsWith(result, "CS2CUDA013");
    }

    [Theory]
    [InlineData("int", "[1, 2, 3]", "int")]
    [InlineData("double", "[0.5, 1.5]", "double")]
    public void GlobalConstantTableIsReadOnlyGlobalMemory(string type, string initializer, string ctype)
    {
        var result = Transpile($$"""
            [CudaConstant(Memory = CudaMemory.Global)]
            private static readonly {{type}}[] Table = {{initializer}};

            [CudaConstant]
            private static readonly {{type}}[] Other = {{initializer}};

            [CudaGlobal]
            private static void Kernel({{type}}* output) { output[0] = Table[1] + Other[0]; }
            """);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains($"__device__ const {ctype} Table[", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain($"__constant__ {ctype} Table[", result.Source, StringComparison.Ordinal);
        Assert.Contains($"__device__ __constant__ {ctype} Other[", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Table)[1]", result.Source, StringComparison.Ordinal);
        Assert.Equal(
            [("Other", CudaMemory.Constant), ("Table", CudaMemory.Global)],
            result.Manifest.ConstantArrays.Select(static array => (array.CudaName, array.Memory)));
    }

    private const string BakedArray =
        "[CudaParameter(Memory = CudaMemory.Global)] public static int[] Weights = [4, 5, 6];";

    private const string SumKernel =
        "[CudaGlobal] private static void Kernel(int* output) { output[0] = Weights[1]; }";

    [Fact]
    public void BakedArrayParameterInGlobalMemory()
    {
        var result = Transpile(BakedArray + SumKernel);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ const int Weights[3] = ", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__constant__ int Weights", result.Source, StringComparison.Ordinal);
        Assert.Contains("(Weights)[1]", result.Source, StringComparison.Ordinal);
        Assert.True(result.Manifest.Parameters.Length is 1);
        var parameter = result.Manifest.Parameters[0];
        Assert.Equal(CudaMemory.Global, parameter.Memory);
        Assert.Equal(CudaParameterMode.Baked, parameter.Mode);
    }

    [Fact]
    public void ParametersDefaultToConstantMemory()
    {
        var result = Transpile(
            "[CudaParameter] public static int[] Weights = [4, 5, 6];" + SumKernel);
        Assert.True(result.Succeeded, Describe(result));
        Assert.Contains("__device__ __constant__ int Weights[3]", result.Source, StringComparison.Ordinal);
        Assert.True(result.Manifest.Parameters.Length is 1);
        Assert.Equal(CudaMemory.Constant, result.Manifest.Parameters[0].Memory);
    }

    [Fact]
    public void RuntimeParameterInGlobalMemoryIsReported()
    {
        var result = Transpile(
            BakedArray + SumKernel,
            new CudaTranspilationOptions { RuntimeParameters = ["Demo.Placed.Weights"] });
        AssertFailsWith(result, "CS2CUDA013");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ScalarParameterInGlobalMemoryIsReported(bool runtime)
    {
        var result = Transpile(
            """
            [CudaParameter(Memory = CudaMemory.Global)] public static int Width = 4;
            [CudaGlobal] private static void Kernel(int* output) { output[0] = Width; }
            """,
            runtime ? new CudaTranspilationOptions { RuntimeParameters = ["Demo.Placed.Width"] } : null);
        AssertFailsWith(result, "CS2CUDA013");
    }

    [Theory]
    [InlineData("Constant", "")]
    [InlineData("Global", "(Memory = CudaMemory.Global)")]
    public void ConstantArrayLengthFoldsToTheLiteral(string placement, string arguments)
    {
        var result = Transpile($$"""
            [CudaConstant{{arguments}}]
            private static readonly int[] Table = [1, 2, 3, 4, 5];

            [CudaGlobal]
            private static void Kernel(int* output)
            {
                int* shared = Cuda.SharedArray<int>(Table.Length);
                shared[0] = Table.Length;
                int sum = 0;
                for (var i = 0; i < Table.Length; i++) sum += Table[i];
                output[0] = sum + shared[0];
            }
            """);
        Assert.True(result.Succeeded, placement + ": " + Describe(result));
        Assert.DoesNotContain("Table.length", result.Source, StringComparison.OrdinalIgnoreCase);
        Assert.Contains("(csharp2cuda_readonly_array_view<int>(Table, 5)).get_length()", result.Source, StringComparison.Ordinal);
        Assert.Contains("shared[5];", result.Source, StringComparison.Ordinal);
    }
}
