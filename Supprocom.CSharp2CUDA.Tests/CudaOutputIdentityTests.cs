using System.Security.Cryptography;
using System.Text;
using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaOutputIdentityTests
{
    private const string BrokenSource =
        "public static class Broken { public static int Value() => missing; }";

    private const string SampleModuleSource = """
        using System;
        using Supprocom.CSharp2CUDA;

        [TranspileToCUDA]
        internal static unsafe class IdentityModule
        {
            public struct Slot
            {
                public double value;
                public int valid;
            }

            [CudaConstant]
            private static readonly int[] Offsets = [1, 2, 3];

            [CudaExternalDevice(Name = "external_dispatch")]
            private static void Dispatch(int opcode, [CudaReadOnly] Slot** inputs, Slot* output) => throw new NotSupportedException();

            [CudaDevice]
            private static int Add(int left, int right)
            {
                return left + right + Offsets[0];
            }

            [CudaGlobal(Name = "identity_kernel")]
            private static void Run(Slot** inputs, Slot* output, int count)
            {
                Dispatch(Add(count, 1), inputs, output);
            }
        }
        """;

    [Fact]
    public void EmittedSourceHasLowercaseHexSha256()
    {
        var result = TranspileInMemory(SampleModuleSource, "/memory/Identity.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.NotEmpty(result.Source);
        var hash = Hash(result.Source);
        Assert.Equal(64, hash.Length);
        Assert.DoesNotContain(hash, char.IsAsciiLetterUpper);
    }

    [Fact]
    public void EmittedSourceHashIsEqualForTwoIdenticalTranspiles()
    {
        var first = TranspileInMemory(SampleModuleSource, "/memory/Identity.cs");
        var second = TranspileInMemory(SampleModuleSource, "/memory/Identity.cs");

        Assert.Equal(first.Source, second.Source);
        Assert.Equal(Hash(first.Source), Hash(second.Source));
    }

    [Fact]
    public void EmittedSourceAndHashAreIndependentOfTheSourceRoot()
    {
        var first = TranspileInMemory(
            SampleModuleSource,
            "/a/root/X.cs",
            new CudaTranspilationOptions { SourceRoot = "/a/root" });
        var second = TranspileInMemory(
            SampleModuleSource,
            "/b/other/X.cs",
            new CudaTranspilationOptions { SourceRoot = "/b/other" });

        Assert.True(first.Succeeded, FormatDiagnostics(first.Diagnostics));
        Assert.True(second.Succeeded, FormatDiagnostics(second.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(Hash(first.Source), Hash(second.Source));
    }

    [Fact]
    public void AFailedTranspileProducesEmptySourceAndNoEntryPoints()
    {
        var result = TranspileInMemory(BrokenSource, "/memory/Broken.cs");

        Assert.False(result.Succeeded);
        Assert.Empty(result.Source);
        Assert.Empty(result.EntryPoints);
        Assert.Equal(Hash(string.Empty), Hash(result.Source));
    }

    [Fact]
    public void EmittedSourceDescribesKernelsFunctionsConstantsAndStructures()
    {
        var result = TranspileInMemory(SampleModuleSource, "/memory/Identity.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.True(result.EntryPoints.Length == 1, $"Expected 1 entry point, got {result.EntryPoints.Length}.");
        var entry = result.EntryPoints[0];
        Assert.Equal("identity_kernel", entry.CudaName);
        Assert.Contains("Run", entry.ManagedName, StringComparison.Ordinal);
        Assert.Contains("identity_kernel(", result.Source, StringComparison.Ordinal);
        Assert.Contains("int count", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ void external_dispatch(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ int Add(", result.Source, StringComparison.Ordinal);
        Assert.Contains("__device__ __constant__ int Offsets[3] = ", result.Source, StringComparison.Ordinal);
        Assert.Contains("struct Slot", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(sizeof(Slot) == 16", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(alignof(Slot) == 8", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void EmittedSourceMatchesInlineArrayStructureLayout()
    {
        var compilation = CudaTestCompiler.AddSource(
            CudaTestCompiler.CreateCompilation(InlineArrayProbeSources.AlgoSource, "/memory/Algo.cs"),
            InlineArrayProbeSources.KernelsSource,
            "/memory/Kernels.cs");
        var result = CudaTranspiler.Transpile(compilation);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("static_assert(sizeof(DType) == 44", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(alignof(DType) == 4", result.Source, StringComparison.Ordinal);
        Assert.Contains("static_assert(sizeof(Int4) == 16", result.Source, StringComparison.Ordinal);
        Assert.Equal(3, result.EntryPoints.Length);
    }

    [Theory]
    [InlineData("Geometry")]
    [InlineData("Graph")]
    [InlineData("Matrix")]
    [InlineData("Probability")]
    [InlineData("Scalar")]
    [InlineData("SequencePath")]
    [InlineData("Statistics")]
    [InlineData("Transport")]
    [InlineData("Vector")]
    public void GoldenCatalogsTranspileAndEmitAllEntryPoints(string catalog)
    {
        var path = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory,
            "Golden",
            $"{catalog}Module.cs"));

        var result = TranspileInMemory(File.ReadAllText(path), path);

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        foreach (var entry in result.EntryPoints)
            Assert.Contains(entry.CudaName, result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void PropertyStructEmitsWithoutKernelAbiSizeAssertion()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class PropertyModule
            {
                public struct Counter
                {
                    public int Value { get; set; }

                    public Counter(int value)
                    {
                        Value = value;
                    }
                }

                [CudaGlobal(Name = "property_kernel")]
                private static void Run(int* output)
                {
                    var counter = new Counter(3);
                    output[0] = counter.Value;
                }
            }
            """;

        var result = TranspileInMemory(source, "/memory/Property.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("struct Counter", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("static_assert(sizeof(Counter)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void ExternalWithoutADeclarationEmitsNoDevicePrototype()
    {
        const string source = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            internal static unsafe class ExternalModule
            {
                [CudaExternal]
                private static int external_helper(int value) => throw new NotSupportedException();

                [CudaGlobal(Name = "external_kernel")]
                private static void Run(int* output)
                {
                    output[0] = external_helper(1);
                }
            }
            """;

        var result = TranspileInMemory(source, "/memory/External.cs");

        Assert.True(result.Succeeded, FormatDiagnostics(result.Diagnostics));
        Assert.Contains("external_helper(1)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ int external_helper", result.Source, StringComparison.Ordinal);
    }

    private static CudaTranspilationResult TranspileInMemory(
        string text,
        string path,
        CudaTranspilationOptions? options = null) =>
        CudaTranspiler.Transpile(CudaTestCompiler.CreateCompilation(text, path), options);

    private static string Hash(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));

    private static string FormatDiagnostics(IEnumerable<Diagnostic> diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static diagnostic =>
            diagnostic.ToString()));
}
