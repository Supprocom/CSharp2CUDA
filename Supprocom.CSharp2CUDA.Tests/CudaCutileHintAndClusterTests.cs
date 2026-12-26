using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaCutileHintAndClusterTests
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

            [CudaName("__cluster_dims__")]
            [AttributeUsage(AttributeTargets.Method)]
            public sealed class ClusterDimsAttribute : Attribute
            {
                public ClusterDimsAttribute() { }
                public ClusterDimsAttribute(uint x) : this(x, 1, 1) { }
                public ClusterDimsAttribute(uint x, uint y) : this(x, y, 1) { }
                public ClusterDimsAttribute(uint x, uint y, uint z)
                {
                    X = x;
                    Y = y;
                    Z = z;
                }

                public uint X { get; }
                public uint Y { get; }
                public uint Z { get; }
            }

            [CudaName("cutile::hint")]
            [AttributeUsage(
                AttributeTargets.Method
                | AttributeTargets.Class
                | AttributeTargets.Struct
                | AttributeTargets.Property
                | AttributeTargets.Field
                | AttributeTargets.Parameter,
                AllowMultiple = true)]
            public sealed class CutileHintAttribute(int arch) : Attribute
            {
                public int Arch { get; } = arch;
                public int NumCtaInCga { get; set; }
                public int Occupancy { get; set; }
                public int NumWorkerWarpsPerCta { get; set; }
                public int Latency { get; set; }
                public bool AllowTma { get; set; } = true;
            }
        }
        """;

    [Fact]
    public void CutileHintEmitsAllClausesOnTileGlobalAndDevice()
    {
        var result = Transpile("""
            [CudaDevice(Tile = true)]
            [CutileHint(900, AllowTma = true)]
            public static int Helper(int x) => x + 1;

            [CudaGlobal(Name = "k", Tile = true)]
            [CutileHint(100, NumCtaInCga = 2, Occupancy = 4, NumWorkerWarpsPerCta = 8, Latency = 3, AllowTma = false)]
            public static unsafe void K(int* output) => output[0] = Helper(1);
            """);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(
            2,
            Count(
                result.Source,
                "extern \"C\"\n[[cutile::hint(100, num_cta_in_cga=2, occupancy=4, num_worker_warps_per_cta=8, latency=3, allow_tma=false)]]\n__tile_global__ void k("));
        Assert.Equal(
            2,
            Count(
                result.Source,
                "[[cutile::hint(900, allow_tma=true)]]\n__tile__ int Helper("));
    }

    [Fact]
    public void CutileHintSupportsMultipleAttributesAndZeroArch()
    {
        var result = Transpile("""
            [CudaGlobal(Name = "k", Tile = true)]
            [CutileHint(0, Occupancy = 2)]
            [CutileHint(1200, NumCtaInCga = 4)]
            public static unsafe void K(int* output) => output[0] = 1;
            """);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(
            2,
            Count(
                result.Source,
                "extern \"C\"\n[[cutile::hint(0, occupancy=2)]]\n[[cutile::hint(1200, num_cta_in_cga=4)]]\n__tile_global__ void k("));
        Assert.DoesNotContain("allow_tma", result.Source, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("[CudaGlobal(Name = \"k\"), CutileHint(100)]")]
    [InlineData("[CudaGlobal(Name = \"k\", Tile = true), CutileHint(-1)]")]
    [InlineData("[CudaGlobal(Name = \"k\", Tile = true), CutileHint(100, NumCtaInCga = 3)]")]
    [InlineData("[CudaGlobal(Name = \"k\", Tile = true), CutileHint(100, Occupancy = 33)]")]
    [InlineData("[CudaGlobal(Name = \"k\", Tile = true), CutileHint(100, NumWorkerWarpsPerCta = 6)]")]
    [InlineData("[CudaGlobal(Name = \"k\", Tile = true), CutileHint(100, Latency = 11)]")]
    public void CutileHintRejectsNonTileAndOutOfRangeValues(string attributes)
    {
        var result = Transpile($$"""
            {{attributes}}
            public static unsafe void K(int* output) => output[0] = 1;
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Theory]
    [InlineData("[ClusterDims(4)]", "void __cluster_dims__(4, 1, 1) k(")]
    [InlineData("[ClusterDims(2, 4)]", "void __cluster_dims__(2, 4, 1) k(")]
    [InlineData("[ClusterDims(2, 2, 2)]", "void __cluster_dims__(2, 2, 2) k(")]
    [InlineData("[ClusterDims()]", "void __cluster_dims__() k(")]
    public void ClusterDimsSupportsAllFourConstructors(string attribute, string expected)
    {
        ArgumentNullException.ThrowIfNull(expected);
        var result = Transpile($$"""
            [CudaGlobal(Name = "k")]
            {{attribute}}
            public static unsafe void K(int* output) => output[0] = 1;
            """);

        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Equal(2, Count(result.Source, expected));
    }

    [Theory]
    [InlineData("[ClusterDims(0)]")]
    [InlineData("[ClusterDims(2, 0)]")]
    [InlineData("[ClusterDims(2, 2, 0)]")]
    public void ClusterDimsRejectsZeroDimensions(string attribute)
    {
        var result = Transpile($$"""
            [CudaGlobal(Name = "k")]
            {{attribute}}
            public static unsafe void K(int* output) => output[0] = 1;
            """);

        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    private static CudaTranspilationResult Transpile(string members)
    {
        var source = Stubs + $$"""

            [TranspileToCUDA]
            public static class Module
            {
                {{members}}
            }
            """;
        return CudaTestCompiler.Transpile(source, new CudaTranspilationOptions
        {
            EmitLineDirectives = false,
            NewLine = "\n"
        });
    }

    private static int Count(string text, string value)
    {
        var count = 0;
        var index = 0;
        while ((index = text.IndexOf(value, index, StringComparison.Ordinal)) >= 0)
        {
            count++;
            index += value.Length;
        }
        return count;
    }
}
