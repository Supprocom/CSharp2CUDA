using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaClusterTileTextureTests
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

            [AttributeUsage(AttributeTargets.Method, Inherited = false)]
            [CudaName("__cluster_dims__")]
            public sealed class ClusterDimsAttribute : Attribute
            {
                public ClusterDimsAttribute() { }
                public ClusterDimsAttribute(uint x, uint y = 1, uint z = 1) { }
            }

            [CudaName("float4")] public struct float4 { public float x, y, z, w; }
            [CudaName("__half")] public struct HalfStub { public ushort bits; }
            [CudaName("dim3")]
            public struct dim3
            {
                public uint x, y, z;
                [CudaName("dim3")] public dim3(uint a) { x = a; y = 1; z = 1; }
                [CudaName("dim3")] public dim3(uint a, uint b, uint c = 1) { x = a; y = b; z = c; }
            }
            [CudaName("uint3")] public struct uint3 { public uint x, y, z; }
            [CudaName("cudaTextureObject_t")] public struct cudaTextureObject_t { public ulong value; }
            [CudaName("cudaSurfaceObject_t")] public struct cudaSurfaceObject_t { public ulong value; }
            [CudaName("cudaSurfaceBoundaryMode")]
            public enum cudaSurfaceBoundaryMode
            {
                [CudaName("cudaBoundaryModeTrap")] cudaBoundaryModeTrap = 0,
                [CudaName("cudaBoundaryModeClamp")] cudaBoundaryModeClamp = 1
            }

            [CudaName("cooperative_groups::cluster_group")]
            public struct cluster_group
            {
                [CudaName("sync")] public void sync() { }
                [CudaName("map_shared_rank")] public ref T map_shared_rank<T>(ref T addr, int rank) => ref addr;
                [CudaName("map_shared_rank")] public Span<T> map_shared_rank<T>(Span<T> addr, int rank) => addr;
                [CudaName("map_shared_rank")] public ReadOnlySpan<T> map_shared_rank<T>(ReadOnlySpan<T> addr, int rank) => addr;
                [CudaName("map_shared_rank")] public T[] map_shared_rank<T>(T[] addr, int rank) => addr;
            }

            [CudaName("nvcuda::wmma::matrix_a")] public struct matrix_a;
            [CudaName("nvcuda::wmma::matrix_b")] public struct matrix_b;
            [CudaName("nvcuda::wmma::accumulator")] public struct accumulator;
            [CudaName("nvcuda::wmma::row_major")] public struct row_major;
            [CudaName("void")] public struct no_layout;
            [CudaName("16, 16, 16")] public struct m16n16k16;
            [CudaName("nvcuda::wmma::fragment")] public struct fragment<TUse, TShape, T, TLayout> { }

            public static unsafe class wmma
            {
                [CudaName("nvcuda::wmma::layout_t")]
                public enum layout_t
                {
                    [CudaName("nvcuda::wmma::mem_row_major")] mem_row_major = 0,
                    [CudaName("nvcuda::wmma::mem_col_major")] mem_col_major = 1
                }
                [CudaName("nvcuda::wmma::mma_sync")] public static void mma_sync<S, T, A, B>(ref fragment<accumulator, S, T, no_layout> d, in fragment<matrix_a, S, A, row_major> a, in fragment<matrix_b, S, B, row_major> b, in fragment<accumulator, S, T, no_layout> c) { }
                [CudaName("nvcuda::wmma::store_matrix_sync")] public static void store_matrix_sync<S, T>(ref T mptr, in fragment<accumulator, S, T, no_layout> a, uint ldm, layout_t layout) { }
            }

            [CudaName("4")] public struct _4;
            [CudaName("8")] public struct _8;
            [CudaName("cuda::tiles::shape")] public struct shape<D0> { }
            [CudaName("cuda::tiles::shape")] public struct shape<D0, D1> { }
            [CudaName("cuda::tiles::tile")] public struct tile<T, TShape> { }
            [CudaName("*")] public struct ptr<T> { }
            [CudaName("cuda::tiles::extents")] public struct extents { }
            [CudaName("cuda::tiles::tensor_span")] public struct tensor_span<T> { }
            [CudaName("cuda::tiles::partition_view")] public struct partition_view<T, TTile> { }

            public static class ct
            {
                [CudaName("<<<grid, 1>>>")] public static void launchTile(dim3 grid, Action kernel) { }
                [CudaName("cuda::tiles::zeros")] public static tile<T, S> zeros<T, S>() => default;
                [CudaName("cuda::tiles::full")] public static tile<T, S> full<T, S>(T v) => default;
                [CudaName("cuda::tiles::iota")] public static tile<T, S> iota<T, S>() => default;
                [CudaName("cuda::tiles::cat")] public static tile<T, SR> cat<T, SA, SB, SR>(in tile<T, SA> a, in tile<T, SB> b, int axis) => default;
                [CudaName("cuda::tiles::add")] public static tile<T, S> add<T, S>(in tile<T, S> x, in tile<T, S> y) => default;
                [CudaName("&")] public static ptr<T> make_ptr<T>(Memory<T> data) => default;
                [CudaName("cuda::tiles::extents")] public static extents extents(params uint[] sizes) => default;
                [CudaName("cuda::tiles::tensor_span")] public static tensor_span<T> tensor_span<T>(Memory<T> data, extents e) => default;
                [CudaName("cuda::tiles::partition_view")] public static partition_view<T, TTile> partition_view<T, TTile>(tensor_span<T> s) => default;
                [CudaName("cuda::tiles::bid")] public static uint3 bid() => default;
            }

            public static class CudaCalls
            {
                [CudaName("tex2D")] public static T tex2D<T>(cudaTextureObject_t t, float x, float y) where T : unmanaged => default;
                [CudaName("tex2D")] public static T tex2D<T>(cudaTextureObject_t t, float x, float y, out bool isResident) where T : unmanaged { isResident = true; return default; }
                [CudaName("surf2Dread")] public static void surf2Dread<T>(out T data, cudaSurfaceObject_t s, int x, int y, cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap) where T : unmanaged { data = default; }
                [CudaName("surf2Dwrite")] public static void surf2Dwrite<T>(T data, cudaSurfaceObject_t s, int x, int y, cudaSurfaceBoundaryMode boundaryMode = cudaSurfaceBoundaryMode.cudaBoundaryModeTrap) where T : unmanaged { }
                [CudaName("cooperative_groups::this_cluster")] public static cluster_group this_cluster() => default;
                [CudaName("cudaLaunchAttributeClusterDimension")] public static void launchCluster(dim3 grid, dim3 block, dim3 cluster, Action kernel, int sharedBytes = 0) { }
            }
        }
        """;

    private static CudaTranspilationResult TranspileModule(string members) =>
        CudaTestCompiler.Transpile(Stubs + "\n" + $$"""
            [TranspileToCUDA]
            public static unsafe class M
            {
                {{members}}
            }
            """);

    [Fact]
    public void Row1Tex2DFloat4()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(cudaTextureObject_t t, float4* o, float x, float y) { o[0] = CudaCalls.tex2D<float4>(t, x, y); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("tex2D<float4>(t, ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row2Tex2DWithOutBoolResident()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(cudaTextureObject_t t, float* o, float x, float y) { o[0] = CudaCalls.tex2D<float>(t, x, y, out bool r); if (r) o[1] = 1f; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("tex2D<float>(t, ", result.Source, StringComparison.Ordinal);
        Assert.Contains("((bool*)(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row3Surf2DReadPreserves039EnumDefault()
    {
        // Preserves published 0.3.9 behavior for omitted trailing optional arg (with enum [CudaName]);
        // documented under "Not as ordered" against work order item 4 row 3.
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(cudaSurfaceObject_t s, float* o) { CudaCalls.surf2Dread(out float d, s, 1, 2); o[0] = d; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("float d;", result.Source, StringComparison.Ordinal);
        Assert.Contains("&(d)", result.Source, StringComparison.Ordinal);
        Assert.Contains("surf2Dread(((float*)(csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("surf2Dread<", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_invalid", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row4Surf2DWriteUsesEnumCudaName()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(cudaSurfaceObject_t s, float v) { CudaCalls.surf2Dwrite(v, s, 1, 2, cudaSurfaceBoundaryMode.cudaBoundaryModeClamp); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cudaBoundaryModeClamp)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("cudaSurfaceBoundaryMode.cudaBoundaryModeClamp", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row5ClusterGroupSyncAndHeader()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K() { var g = CudaCalls.this_cluster(); g.sync(); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cooperative_groups::cluster_group g", result.Source, StringComparison.Ordinal);
        Assert.Contains("this_cluster()", result.Source, StringComparison.Ordinal);
        Assert.Contains(".sync()", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <cooperative_groups.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row6MapSharedRankRefReturnsAssignableRef()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(int* o) { var g = CudaCalls.this_cluster(); int x = 0; g.map_shared_rank(ref x, 1) = 2; o[0] = x; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(".map_shared_rank(((int*)(", result.Source, StringComparison.Ordinal);
        Assert.Contains("*(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row7FragmentMatrixATypeAndMmaHeader()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K() { fragment<matrix_a, m16n16k16, HalfStub, row_major> frag = default; _ = frag; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major>", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include <mma.h>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row8ClusterLaunchMatchingClusterDimsOmitsThirdChevron()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "C"), ClusterDims(2, 1, 1)]
            public static void C(int* a) { a[0] = 1; }
            [CudaGlobal(Name = "k")]
            public static void K(int* a) { CudaCalls.launchCluster(new dim3(2u), new dim3(32u), new dim3(2u, 1u, 1u), () => C(a)); }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("C<<<(dim3(((unsigned int)(2u)))), (dim3(((unsigned int)(32u))))>>>(a)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row8bClusterLaunchWithExplicitSharedBytesEmitsThirdChevron()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "C"), ClusterDims(2, 1, 1)]
            public static void C(int* a) { a[0] = 1; }
            [CudaGlobal(Name = "k")]
            public static void K(int* a) { CudaCalls.launchCluster(new dim3(2u), new dim3(32u), new dim3(2u, 1u, 1u), () => C(a), 256); }
            """);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("C<<<(dim3(((unsigned int)(2u)))), (dim3(((unsigned int)(32u)))), (256)>>>(a)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row9ClusterLaunchWithoutClusterDimsRefused()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "C")]
            public static void C(int* a) { a[0] = 1; }
            [CudaGlobal(Name = "k")]
            public static void K(int* a) { CudaCalls.launchCluster(new dim3(2u), new dim3(32u), new dim3(2u, 1u, 1u), () => C(a)); }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row10TileGlobalEmitsTileGlobalAndHeader()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K(int* a) { a[0] = 1; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("extern \"C\" __tile_global__ void k(", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include \"cuda_tile.h\"", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row11TileDeviceEmitsTileWithoutDevice()
    {
        var result = TranspileModule("[CudaDevice(Tile = true)] public static int F(int x) => x + 1; [CudaGlobal(Name = \"k\", Tile = true)] public static void K(int* a) { a[0] = F(1); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__tile__ int ", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("__device__ __tile__", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row12TileZerosTakesWholeTileType()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K() { var z = ct.zeros<float, shape<_4, _4>>(); _ = z; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::tiles::zeros<cuda::tiles::tile<float, cuda::tiles::shape<4, 4>>>()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row13LaunchTileRefused()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "T", Tile = true)]
            public static void T(int* a) { a[0] = 1; }
            [CudaGlobal(Name = "k")]
            public static void K(int* a) { ct.launchTile(new dim3(4u), () => T(a)); }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row14TextureObjectKernelParameter()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(cudaTextureObject_t t, float* o) { o[0] = 1f; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("k(cudaTextureObject_t t, ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row15TileMemoryVariableEmitsTileQualifier()
    {
        var result = TranspileModule("[CudaTileMemory] private static int X; [CudaGlobal(Name = \"k\", Tile = true)] public static void K() { X = 1; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("__tile__ int X;", result.Source, StringComparison.Ordinal);
        Assert.Contains("#include \"cuda_tile.h\"", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row16FragmentAccumulatorWithNoLayoutEmitsVoid()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K() { fragment<accumulator, m16n16k16, float, no_layout> frag = default; _ = frag; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float, void>", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row17TileFullAndIotaTakeWholeTileType()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K() { var a = ct.full<float, shape<_4>>(1f); var b = ct.iota<int, shape<_8>>(); _ = a; _ = b; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::tiles::full<cuda::tiles::tile<float, cuda::tiles::shape<4>>>(", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::tiles::iota<cuda::tiles::tile<int, cuda::tiles::shape<8>>>()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row18TileCatUsesAxisAsTemplateArgument()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K() { tile<int, shape<_4>> a = default; tile<int, shape<_4>> b = default; var c = ct.cat<int, shape<_4>, shape<_4>, shape<_8>>(a, b, 0); _ = c; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::tiles::cat<0>(a, b)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row19MemoryParameterAndMakePtr()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K(Memory<float> m) { var p = ct.make_ptr(m); _ = p; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("float* m", result.Source, StringComparison.Ordinal);
        Assert.Contains("&(m)[0]", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row20TileExtentsTensorSpanPartitionViewUseBracesAndAuto()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K(Memory<float> m, uint n) { var sp = ct.tensor_span(m, ct.extents(n)); var pv = ct.partition_view<float, tile<float, shape<_8>>>(sp); _ = pv; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("auto sp =", result.Source, StringComparison.Ordinal);
        Assert.Contains("auto pv =", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::tiles::tensor_span{", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::tiles::extents{", result.Source, StringComparison.Ordinal);
        Assert.Contains("cuda::tiles::partition_view{", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row21TileBidUsesCudaTilesBid()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K(uint* o) { o[0] = ct.bid().x; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::tiles::bid()", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row22MapSharedRankSpanPassesDataAndKeepsLength()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(int* o) { var g = CudaCalls.this_cluster(); Span<int> s = new Span<int>(o, 4); Span<int> r = g.map_shared_rank(s, 1); o[0] = r[0] + r.Length; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains(".map_shared_rank((", result.Source, StringComparison.Ordinal);
        Assert.Contains(".data)", result.Source, StringComparison.Ordinal);
        Assert.Contains(".length)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row22bMapSharedRankReadOnlySpanEmitsReadOnlyView()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(int* o) { var g = CudaCalls.this_cluster(); ReadOnlySpan<int> ro = new ReadOnlySpan<int>(o, 4); ReadOnlySpan<int> r = g.map_shared_rank(ro, 1); o[0] = r[0] + r.Length; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("csharp2cuda_readonly_array_view<int>(", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_array_view<int>(", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row22cMapSharedRankReadOnlyArrayRefusesWrite()
    {
        var result = TranspileModule("[CudaDevice] private static void WriteMapped(int[] ro) { var g = CudaCalls.this_cluster(); var r = g.map_shared_rank(ro, 1); r[0] = 2; } [CudaGlobal(Name = \"k\")] public static void K(int* o) { int[] a = [1, 2, 3, 4]; WriteMapped(a); _ = o; }");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA031");
    }

    [Fact]
    public void NonLiteralExtentsParamsRefused()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K(uint n) { uint[] sizes = [n]; _ = ct.extents(sizes); }");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void Row23TileKernelCallingNonTileDeviceRefused()
    {
        var result = TranspileModule("[CudaDevice] public static int Helper() => 1; [CudaGlobal(Name = \"k\", Tile = true)] public static void K(int* o) { o[0] = Helper(); }");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row24NormalKernelCallingTileDeviceRefused()
    {
        var result = TranspileModule("[CudaDevice(Tile = true)] public static int Helper() => 1; [CudaGlobal(Name = \"k\")] public static void K(int* o) { o[0] = Helper(); }");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row25ClusterDimsOnTileKernelRefused()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true), ClusterDims(2)] public static void K(int* o) { o[0] = 1; }");
        CudaTestCompiler.AssertRefused(result, "CS2CUDA067");
    }

    [Fact]
    public void Row26WmmaMmaSyncPassesFragmentsWithoutAddressOf()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K() { fragment<accumulator, m16n16k16, float, no_layout> d = default; fragment<matrix_a, m16n16k16, HalfStub, row_major> a = default; fragment<matrix_b, m16n16k16, HalfStub, row_major> b = default; wmma.mma_sync(ref d, in a, in b, in d); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("nvcuda::wmma::mma_sync(d, a, b, d)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row27TileAddPassesTilesWithoutAddressOf()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\", Tile = true)] public static void K() { tile<float, shape<_4>> x = default; tile<float, shape<_4>> y = default; var z = ct.add<float, shape<_4>>(in x, in y); _ = z; }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("cuda::tiles::add(x, y)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void Row28WmmaStoreMatrixSyncLayoutEnum()
    {
        var result = TranspileModule("[CudaGlobal(Name = \"k\")] public static void K(float* c) { fragment<accumulator, m16n16k16, float, no_layout> frag = default; wmma.store_matrix_sync(ref c[0], in frag, 16, wmma.layout_t.mem_row_major); }");
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.Contains("nvcuda::wmma::mem_row_major)", result.Source, StringComparison.Ordinal);
    }
}
