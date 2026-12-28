using System.Security.Cryptography;
using System.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaEmissionPlanPerfRegressionTests
{
    private const string FunctionsStubs = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Struct)]
            public sealed class CudaAlignAttribute(int bytes) : Attribute
            {
                public int Bytes { get; } = bytes;
            }

            [AttributeUsage(AttributeTargets.Field)]
            public sealed class CudaNoUniqueAddressAttribute : Attribute;

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [AttributeUsage(AttributeTargets.Method)]
            public sealed class ClusterDimsAttribute(uint x, uint y = 1, uint z = 1) : Attribute
            {
                public uint X { get; } = x;
                public uint Y { get; } = y;
                public uint Z { get; } = z;
            }

            [CudaName("dim3")]
            public struct dim3
            {
                public uint x;
                public uint y;
                public uint z;
                public dim3(uint x) { this.x = x; y = 1; z = 1; }
            }

            [CudaName("float2")]
            public struct float2
            {
                public float x;
                public float y;
            }

            [CudaName("__nv_bfloat16")]
            public struct BFloat16
            {
                public ushort raw;
            }

            [CudaName("cuda::atomic_ref")]
            public struct CudaAtomicRef<T> where T : unmanaged
            {
                public CudaAtomicRef(ref T value) { }
                [CudaName("fetch_add")] public T fetch_add(T value) => value;
            }
        }
        """;

    [Fact]
    public void MultiFileGenericStructsTuplesAndSpansProduceDeterministicOutput()
    {
        var fileA = """
            using System;
            using Supprocom.CSharp2CUDA;

            public struct Pair<T> where T : unmanaged
            {
                public T First;
                public T Second;
            }

            [TranspileToCUDA]
            public static unsafe class FirstUnit
            {
                [CudaDevice]
                public static T PickFirst<T>(Pair<T> p) where T : unmanaged => p.First;

                [CudaDevice]
                public static (int, float) MakeTuple(int a, float b) => (a, b);
            }
            """;
        var fileB = """
            using System;
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static unsafe class SecondUnit
            {
                [CudaGlobal(Name = "multi_kernel")]
                public static void Run(
                    int* input,
                    int* output,
                    Pair<int>* pairs,
                    Pair<float> fp,
                    int count)
                {
                    var inputSpan = new ReadOnlySpan<int>(input, count);
                    var outputSpan = new Span<int>(output, count);
                    var local = new int[4];
                    for (int i = 0; i < count; i++)
                    {
                        var pair = pairs[i];
                        var t = FirstUnit.MakeTuple(FirstUnit.PickFirst(pair) + inputSpan[i], FirstUnit.PickFirst(fp));
                        local[i & 3] = t.Item1 + pair.Second;
                        outputSpan[i] = local[i & 3];
                    }
                }
            }
            """;
        var options = new CudaTranspilationOptions { EmitLineDirectives = false };
        var comp1 = CudaTestCompiler.AddSource(CudaTestCompiler.CreateCompilation(fileA, "a.cs"), fileB, "b.cs");
        var comp2 = CudaTestCompiler.AddSource(CudaTestCompiler.CreateCompilation(fileA, "a.cs"), fileB, "b.cs");
        var first = CudaTestCompiler.Transpile(comp1, options);
        var second = CudaTestCompiler.Transpile(comp2, options);
        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.True(second.Succeeded, string.Join(Environment.NewLine, second.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(Sha256Hex(first.Source), Sha256Hex(second.Source));
        Assert.Contains("csharp2cuda_tuple2<int, float>", first.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_readonly_array_view<int>", first.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_array_view<int>", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void FunctionsHeavyModuleProducesDeterministicOutputAndHeaders()
    {
        var source = $$"""
            using System;
            using System.Diagnostics.CodeAnalysis;
            using Supprocom.CSharp2CUDA;
            using Supprocom.CSharp2CUDA.Functions;

            {{FunctionsStubs}}

            public struct EmptyTag { }

            [CudaAlign(16)]
            public struct AlignedPayload
            {
                [CudaNoUniqueAddress]
                public EmptyTag Tag;
                public float X;
                public float Y;
                public Half H;
            }

            [TranspileToCUDA]
            public static unsafe class FunctionsPerfModule
            {
                [Obsolete("test")]
                [SuppressMessage("Design", "CA1062")]
                [CudaDevice]
                public static float2 Scale(float2 v, float k)
                {
                    v.x *= k;
                    v.y *= k;
                    return v;
                }

                [ClusterDims(2, 1, 1)]
                [CudaGlobal(Name = "fn_kernel")]
                public static void Run(AlignedPayload* items, float2* pairs, BFloat16* bfloats, int* counter, int index)
                {
                    var scaled = Scale(pairs[index], 2.0f);
                    pairs[index] = scaled;
                    items[index].X = scaled.x;
                    items[index].Y = scaled.y;
                    var bf = bfloats[index];
                    bfloats[index] = bf;
                    var atom = new CudaAtomicRef<int>(ref counter[0]);
                    _ = atom.fetch_add(1);
                }
            }
            """;
        var options = new CudaTranspilationOptions { EmitLineDirectives = false };
        var first = CudaTestCompiler.Transpile(source, options);
        var second = CudaTestCompiler.Transpile(source, options);
        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.True(second.Succeeded, string.Join(Environment.NewLine, second.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(Sha256Hex(first.Source), Sha256Hex(second.Source));
        Assert.Contains("#include <cuda_fp16.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda_bf16.h>", first.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cuda/atomic>", first.Source, StringComparison.Ordinal);
        Assert.Contains("__align__(16)", first.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::atomic_ref<int>", first.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void DuplicateStructViewsMergeToSingleCanonicalNameDeterministically()
    {
        const string fileA = """
            using Supprocom.CSharp2CUDA;
            namespace One { public struct Sample { public int Value; } [TranspileToCUDA] public static unsafe class UnitOne { [CudaGlobal(Name = "k1")] public static void K1(Sample* data) => data[0].Value = 1; } }
            """;
        const string fileB = """
            using Supprocom.CSharp2CUDA;
            namespace Two { public struct Sample { public int Value; } [TranspileToCUDA] public static unsafe class UnitTwo { [CudaGlobal(Name = "k2")] public static void K2(Sample* data) => data[0].Value = 2; } }
            """;
        var options = new CudaTranspilationOptions { EmitLineDirectives = false };
        var comp1 = CudaTestCompiler.AddSource(CudaTestCompiler.CreateCompilation(fileA, "one.cs"), fileB, "two.cs");
        var comp2 = CudaTestCompiler.AddSource(CudaTestCompiler.CreateCompilation(fileA, "one.cs"), fileB, "two.cs");
        var first = CudaTestCompiler.Transpile(comp1, options);
        var second = CudaTestCompiler.Transpile(comp2, options);
        Assert.True(first.Succeeded, string.Join(Environment.NewLine, first.Diagnostics));
        Assert.True(second.Succeeded, string.Join(Environment.NewLine, second.Diagnostics));
        Assert.Equal(first.Source, second.Source);
        Assert.Equal(Sha256Hex(first.Source), Sha256Hex(second.Source));
        int structDefs = first.Source.Split("struct Sample\n{").Length - 1;
        Assert.Equal(1, structDefs);
    }

    [Fact]
    public void UnsupportedTypeStillReportsDiagnosticsAtEveryDistinctSite()
    {
        var source = """
            using Supprocom.CSharp2CUDA;

            [TranspileToCUDA]
            public static class UnsupportedSitesModule
            {
                [CudaGlobal(Name = "k")]
                public static void K(decimal first, decimal second)
                {
                    _ = first;
                    _ = second;
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source, new CudaTranspilationOptions { EmitLineDirectives = false });
        Assert.False(result.Succeeded);
        var count = 0;
        foreach (var diagnostic in result.Diagnostics)
        {
            if (string.Equals(diagnostic.Id, "CS2CUDA007", StringComparison.Ordinal))
                count++;
        }
        Assert.True(count >= 2, $"Expected at least 2 CS2CUDA007 diagnostics, got {count}: {string.Join(Environment.NewLine, result.Diagnostics)}");
    }

    private static string Sha256Hex(string text) =>
        Convert.ToHexStringLower(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
}
