using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaNestedLaunchTests
{
    private const string Stubs = """
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All, Inherited = false)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [CudaName("dim3")]
            public struct dim3
            {
                public uint x, y, z;
                [CudaName("dim3")] public dim3(uint a) { x = a; y = 1; z = 1; }
                [CudaName("dim3")] public dim3(uint a, uint b, uint c = 1) { x = a; y = b; z = c; }
            }

            public static class CudaCalls
            {
                [CudaName("<<<grid, block, sharedBytes>>>")] public static void launch(dim3 grid, dim3 block, Action kernel) { }
                [CudaName("<<<grid, block, sharedBytes>>>")] public static void launch(dim3 grid, dim3 block, int sharedBytes, Action kernel) { }
            }
        }
        """;

    private static CudaTranspilationResult Transpile(string body, string extraMembers = "") =>
        CudaTestCompiler.Transpile(Stubs + "\n" + $$"""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal(Name = "Child")]
                public static void Child(int* a, int n) { a[0] = n; }

                [CudaGlobal(Name = "Child0")]
                public static void Child0() { }

                [CudaDevice(Name = "Next")]
                public static int Next(ref int n) { n++; return n; }

                {{extraMembers}}

                [CudaGlobal(Name = "k")]
                public static void K(int* a, int n)
                {
                    {{body}}
                }
            }
            """);

    [Fact]
    public void Row1LambdaLaunchWithArgs()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => Child(a, n));");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Child<<<(dim3(((unsigned int)(1u)))), (dim3(((unsigned int)(32u))))>>>(a, n)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2ExpressionsEvaluatedBeforeLaunch()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => Child(a + 1, n * 2));");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var launchIndex = result.Source.IndexOf("Child<<<", StringComparison.Ordinal);
        Assert.True(launchIndex > 0, result.Source);
        var before = result.Source[..launchIndex];
        Assert.Contains("csharp2cuda_i32_mul(n, 2)", before, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_pointer_add(a", before, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3SideEffectingArgCalledOnceBeforeLaunch()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => Child(a, Next(ref n)));");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var launchIndex = result.Source.IndexOf("Child<<<", StringComparison.Ordinal);
        var nextIndex = result.Source.IndexOf("Next(csharp2cuda_temp_", StringComparison.Ordinal);
        Assert.True(nextIndex >= 0 && nextIndex < launchIndex, result.Source);
        Assert.Equal(1, result.Source.Split("Next(csharp2cuda_temp_").Length - 1);
    }

    [Fact]
    public void Row4SharedBytesConfigValue()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), 64, () => Child(a, n));");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Child<<<(dim3(((unsigned int)(1u)))), (dim3(((unsigned int)(32u)))), (64)>>>(a, n)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5BlockBodyLambdaAccepted()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => { Child(a, n); });");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Child<<<(dim3(((unsigned int)(1u)))), (dim3(((unsigned int)(32u))))>>>(a, n)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6TwoCallsInLambdaRefused()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => { Child(a, n); Child(a, n); });");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void Row7DeviceCallInLambdaRefused()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), () => Next(ref n));");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void Row8MethodGroupNoParams()
    {
        var result = Transpile("CudaCalls.launch(new dim3(1u), new dim3(32u), Child0);");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("Child0<<<(dim3(((unsigned int)(1u)))), (dim3(((unsigned int)(32u))))>>>()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row9ValueCapturedBeforeSubsequentIncrement()
    {
        var result = Transpile("int m = n; CudaCalls.launch(new dim3(1u), new dim3(32u), () => Child(a, m)); m++;");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        var launchIndex = result.Source.IndexOf("Child<<<", StringComparison.Ordinal);
        var incIndex = result.Source.IndexOf("csharp2cuda_i32_post_increment(", launchIndex, StringComparison.Ordinal);
        Assert.True(launchIndex >= 0 && incIndex > launchIndex, result.Source);
    }

    [Fact]
    public void Row10ExplicitKernelNameUsed()
    {
        var result = Transpile(
            "CudaCalls.launch(new dim3(1u), new dim3(32u), () => ExplicitChild(a, n));",
            "[CudaGlobal(Name = \"child_k\")] public static void ExplicitChild(int* a, int n) { a[0] = n; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("child_k<<<", result.Source, StringComparison.Ordinal);
    }
}
