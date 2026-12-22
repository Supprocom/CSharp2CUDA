using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaSilentSkipTests
{
    [Fact]
    public void AParenthesizedExpressionBodyIsSearchedForCalls()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Module
            {
                private static int Twice(int value) => value * 2;

                [CudaDevice]
                private static int Run(int value) => (Twice(value));
            }
            """);

        Assert.True(result.Succeeded, string.Join("; ", result.Diagnostics));
        Assert.Contains("Twice", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void RecursionInAParenthesizedExpressionBodyIsRefused()
    {
        AssertRefused(
            """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Module
            {
                [CudaDevice]
                private static int Run(int value) => (value > 0 ? Run(value - 1) : 0);
            }
            """,
            CudaDiagnostics.RecursiveCall);
    }

    [Fact]
    public void AKernelInANestedClassIsRefused()
    {
        AssertRefused(
            """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class Module
            {
                private static class Inner
                {
                    [CudaGlobal]
                    private static void Run(int* output) => output[0] = 1;
                }
            }
            """,
            CudaDiagnostics.UnsupportedMember);
    }

    [Fact]
    public void AnAutomaticLayoutGivenAsANumberIsRefused()
    {
        AssertRefused(
            """
            using System.Runtime.InteropServices;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Module
            {
                [StructLayout(3)]
                private struct Pair
                {
                    public int Left;
                    public int Right;
                }

                [CudaDevice]
                private static int Run(int value)
                {
                    var pair = new Pair();
                    pair.Left = value;
                    return pair.Left + pair.Right;
                }
            }
            """,
            CudaDiagnostics.InvalidStructureLayout);
    }

    [Theory]
    [InlineData("[CudaDevice, CudaInline((CudaInlining)5)] private static int Run() => 1;")]
    [InlineData("[CudaConstant(Memory = (CudaMemory)5)] private static readonly int[] Table = [1];")]
    [InlineData("[CudaParameter(Memory = (CudaMemory)5)] private static int[] Table = [1];")]
    public void ANumberOutsideAnAttributeEnumIsRefused(string member)
    {
        AssertRefused(
            $$"""
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static class Module
            {
                {{member}}
            }
            """,
            CudaDiagnostics.InvalidStorage);
    }

    private static void AssertRefused(string source, DiagnosticDescriptor descriptor)
    {
        var result = CudaTestCompiler.Transpile(source);

        Assert.False(result.Succeeded);
        Assert.Contains(
            result.Diagnostics,
            diagnostic => string.Equals(diagnostic.Id, descriptor.Id, StringComparison.Ordinal));
    }
}
