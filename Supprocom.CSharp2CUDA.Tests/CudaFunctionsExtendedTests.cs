using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaFunctionsExtendedTests
{
    private const string Stubs = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [AttributeUsage(AttributeTargets.Parameter)]
            public sealed class CudaTemplateArgumentAttribute : Attribute;

            [CudaName("cutile::hint")]
            [AttributeUsage(AttributeTargets.Method)]
            public sealed class CutileHintAttribute(int arch) : Attribute
            {
                public int Arch { get; } = arch;
            }

            [CudaName("dim3")]
            public struct dim3
            {
                public uint x;
                public uint y;
                public uint z;
                public dim3(uint x) { this.x = x; y = 1; z = 1; }
                public dim3(uint x, uint y, uint z = 1) { this.x = x; this.y = y; this.z = z; }
                [CudaName("dim3")] public static implicit operator dim3(uint x) => new(x);
            }

            [CudaName("cudaStream_t")]
            public struct cudaStream_t
            {
                public nint Value;
            }

            [CudaName("cuda::thread_scope")]
            public enum cuda_thread_scope
            {
                [CudaName("cuda::thread_scope_thread")] thread = 0,
                [CudaName("cuda::thread_scope_block")] block = 1,
                [CudaName("cuda::thread_scope_cluster")] cluster = 2,
                [CudaName("cuda::thread_scope_device")] device = 3,
                [CudaName("cuda::thread_scope_system")] system = 4
            }

            [CudaName("cuda::std::memory_order")]
            public enum cuda_memory_order
            {
                [CudaName("cuda::std::memory_order_relaxed")] relaxed = 0,
                [CudaName("cuda::std::memory_order_consume")] consume = 1,
                [CudaName("cuda::std::memory_order_acquire")] acquire = 2,
                [CudaName("cuda::std::memory_order_release")] release = 3,
                [CudaName("cuda::std::memory_order_acq_rel")] acq_rel = 4,
                [CudaName("cuda::std::memory_order_seq_cst")] seq_cst = 5
            }

            [CudaName("cuda::device::address_space")]
            public enum cuda_device_address_space
            {
                [CudaName("cuda::device::address_space::global")] global = 0,
                [CudaName("cuda::device::address_space::shared")] shared = 1,
                [CudaName("cuda::device::address_space::constant")] constant = 2,
                [CudaName("cuda::device::address_space::local")] local = 3,
                [CudaName("cuda::device::address_space::grid_constant")] grid_constant = 4,
                [CudaName("cuda::device::address_space::cluster_shared")] cluster_shared = 5
            }

            [CudaName("__nv_bfloat16")]
            public struct BFloat16
            {
                public ushort raw;
                public BFloat16(float value) { raw = 0; }
            }

            [CudaName("__float128")]
            public struct __float128
            {
                public ulong lo;
                public ulong hi;
                public static implicit operator __float128(int value) => default;
                public static implicit operator __float128(float value) => default;
                public static implicit operator __float128(double value) => default;
                public static explicit operator int(__float128 value) => 0;
                public static explicit operator float(__float128 value) => 0f;
                public static explicit operator double(__float128 value) => 0d;
                public static __float128 operator +(__float128 value) => value;
                public static __float128 operator -(__float128 value) => value;
                public static __float128 operator ++(__float128 value) => value;
                public static __float128 operator --(__float128 value) => value;
                public static __float128 operator +(__float128 left, __float128 right) => left;
                public static __float128 operator -(__float128 left, __float128 right) => left;
                public static __float128 operator *(__float128 left, __float128 right) => left;
                public static __float128 operator /(__float128 left, __float128 right) => left;
                public static bool operator ==(__float128 left, __float128 right) => false;
                public static bool operator !=(__float128 left, __float128 right) => false;
                public static bool operator <(__float128 left, __float128 right) => false;
                public static bool operator <=(__float128 left, __float128 right) => false;
                public static bool operator >(__float128 left, __float128 right) => false;
                public static bool operator >=(__float128 left, __float128 right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<float>")]
            public struct CudaComplexFloat
            {
                public float re;
                public float im;
                public CudaComplexFloat(float re) { this.re = re; im = 0f; }
                public CudaComplexFloat(float re, float im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly float real() => re;
                [CudaName("real")] public void real(float value) => re = value;
                [CudaName("imag")] public readonly float imag() => im;
                [CudaName("imag")] public void imag(float value) => im = value;
                public static explicit operator CudaComplexFloat(CudaComplexDouble value) => default;
                public static implicit operator CudaComplexFloat(CudaComplexHalf value) => default;
                public static implicit operator CudaComplexFloat(CudaComplexBFloat16 value) => default;
                public static CudaComplexFloat operator +(CudaComplexFloat value) => value;
                public static CudaComplexFloat operator -(CudaComplexFloat value) => value;
                public static CudaComplexFloat operator +(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator +(CudaComplexFloat left, float right) => left;
                public static CudaComplexFloat operator +(float left, CudaComplexFloat right) => right;
                public static CudaComplexFloat operator -(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator *(CudaComplexFloat left, CudaComplexFloat right) => left;
                public static CudaComplexFloat operator /(CudaComplexFloat left, float right) => left;
                public static bool operator ==(CudaComplexFloat left, CudaComplexFloat right) => false;
                public static bool operator !=(CudaComplexFloat left, CudaComplexFloat right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<double>")]
            public struct CudaComplexDouble
            {
                public double re;
                public double im;
                public CudaComplexDouble(double re) { this.re = re; im = 0d; }
                public CudaComplexDouble(double re, double im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly double real() => re;
                [CudaName("imag")] public readonly double imag() => im;
                public static implicit operator CudaComplexDouble(CudaComplexFloat value) => default;
                public static CudaComplexDouble operator +(CudaComplexDouble left, CudaComplexDouble right) => left;
                public static bool operator ==(CudaComplexDouble left, CudaComplexDouble right) => false;
                public static bool operator !=(CudaComplexDouble left, CudaComplexDouble right) => false;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::std::complex<__half>")]
            public struct CudaComplexHalf
            {
                public Half re;
                public Half im;
                public CudaComplexHalf(Half re) { this.re = re; im = default; }
                public CudaComplexHalf(Half re, Half im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly Half real() => re;
                [CudaName("imag")] public readonly Half imag() => im;
                public static explicit operator CudaComplexHalf(CudaComplexFloat value) => default;
                public static CudaComplexHalf operator +(CudaComplexHalf left, CudaComplexHalf right) => left;
                public static CudaComplexHalf operator -(CudaComplexHalf left, CudaComplexHalf right) => left;
                public static CudaComplexHalf operator *(CudaComplexHalf left, CudaComplexHalf right) => left;
                public static CudaComplexHalf operator /(CudaComplexHalf left, CudaComplexHalf right) => left;
            }

            [CudaName("cuda::std::complex<__nv_bfloat16>")]
            public struct CudaComplexBFloat16
            {
                public BFloat16 re;
                public BFloat16 im;
                public CudaComplexBFloat16(BFloat16 re) { this.re = re; im = default; }
                public CudaComplexBFloat16(BFloat16 re, BFloat16 im) { this.re = re; this.im = im; }
                [CudaName("real")] public readonly BFloat16 real() => re;
                [CudaName("imag")] public readonly BFloat16 imag() => im;
                public static explicit operator CudaComplexBFloat16(CudaComplexFloat value) => default;
                public static CudaComplexBFloat16 operator +(CudaComplexBFloat16 left, CudaComplexBFloat16 right) => left;
                public static CudaComplexBFloat16 operator -(CudaComplexBFloat16 left, CudaComplexBFloat16 right) => left;
                public static CudaComplexBFloat16 operator *(CudaComplexBFloat16 left, CudaComplexBFloat16 right) => left;
                public static CudaComplexBFloat16 operator /(CudaComplexBFloat16 left, CudaComplexBFloat16 right) => left;
            }

            [CudaName("cudaChannelFormatKind")]
            public enum cudaChannelFormatKind
            {
                [CudaName("cudaChannelFormatKindSignedBlockCompressed4")]
                cudaChannelFormatKindSignedBlockCompressed4 = 10
            }

            [CudaName("CUarraySparseSubresourceType")]
            public enum CUarraySparseSubresourceType
            {
                [CudaName("CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL")]
                CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL = 0
            }

            [CudaName("CUtensorMapDataType")]
            public enum CUtensorMapDataType
            {
                [CudaName("CU_TENSOR_MAP_DATA_TYPE_FLOAT32")]
                CU_TENSOR_MAP_DATA_TYPE_FLOAT32 = 9
            }

            [CudaName("CUtensorMap")]
            public struct CUtensorMap { public ulong opaque; }

            [CudaName("cudaTextureObject_t")]
            public struct cudaTextureObject_t { public ulong handle; }

            [CudaName("cudaSurfaceObject_t")]
            public struct cudaSurfaceObject_t { public ulong handle; }

            [CudaName("nvcuda::wmma::accumulator")]
            public struct accumulator;

            [CudaName("nvcuda::wmma::matrix_a")]
            public struct matrix_a;

            [CudaName("nvcuda::wmma::matrix_b")]
            public struct matrix_b;

            [CudaName("nvcuda::wmma::row_major")]
            public struct row_major;

            [CudaName("nvcuda::wmma::col_major")]
            public struct col_major;

            [CudaName("no_layout")]
            public struct no_layout;

            [CudaName("16, 16, 16")]
            public struct m16n16k16;

            [CudaName("16")]
            public struct Dim16;

            [CudaName("nvcuda::wmma::fragment")]
            public struct fragment<TUse, TShape, TElement, TLayout> { }

            [CudaName("cuda::tiles::extents")]
            public struct extents { public extents(int d0, int d1) { } }

            [CudaName("cuda::tiles::tile")]
            public struct tile<T, TShape>
            {
                public static tile<T, TShape> operator +(tile<T, TShape> left, tile<T, TShape> right) => left;
                public static tile<T, TShape> operator +(tile<T, TShape> left, T right) => left;
                public static tile<T, TShape> operator +(T left, tile<T, TShape> right) => right;
                public static tile<T, TShape> operator -(tile<T, TShape> left, tile<T, TShape> right) => left;
                public static tile<T, TShape> operator *(tile<T, TShape> left, tile<T, TShape> right) => left;
                public static tile<T, TShape> operator /(tile<T, TShape> left, tile<T, TShape> right) => left;
                public static tile<bool, TShape> operator <(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<bool, TShape> operator <=(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<bool, TShape> operator >(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<bool, TShape> operator >=(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<bool, TShape> operator ==(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<bool, TShape> operator !=(tile<T, TShape> left, tile<T, TShape> right) => default;
                public static tile<T, TShape> operator >>>(tile<T, TShape> left, int shift) => left;
                public override bool Equals(object? obj) => false;
                public override int GetHashCode() => 0;
            }

            [CudaName("cuda::tiles::tensor_span")]
            public struct tensor_span<T>
            {
                public tensor_span(Memory<T> data, extents shape) { }
            }

            [CudaName("cuda::tiles::partition_view")]
            public struct partition_view<T>
            {
                public partition_view(tensor_span<T> span, extents shape) { }
            }

            [CudaName("cooperative_groups::plus")]
            public struct plus<T> { }

            [CudaName("cooperative_groups::cluster_group")]
            public struct cluster_group
            {
                [CudaName("sync")] public void sync() { }
            }

            [CudaName("cooperative_groups::thread_block")]
            public struct thread_block
            {
                [CudaName("sync")] public void sync() { }
            }

            [CudaName("cudaGraphConditionalHandle")]
            public sealed class cudaGraphConditionalHandle
            {
                public cudaGraphConditionalHandle() { }
                public cudaGraphConditionalHandle(uint defaultValue) { }
            }

            [CudaName("cudaGraphExec_t")]
            public sealed class cudaGraphExec_t
            {
                public cudaGraphExec_t(Action graph) { }
            }

            [CudaName("__mbarrier_t")]
            public struct __mbarrier_t { public ulong state; }

            [CudaName("cuda::aligned_size_t")]
            public readonly struct aligned_size_t
            {
                public aligned_size_t([CudaTemplateArgument] nuint align, nuint size) { }
            }

            [CudaName("cuda::barrier")]
            public struct CudaBarrier
            {
                [CudaName("max")] public static long max() => 0;
            }

            [CudaName("cuda::binary_semaphore")]
            public sealed class CudaBinarySemaphore
            {
                public CudaBinarySemaphore([CudaTemplateArgument] cuda_thread_scope scope) { }
                public CudaBinarySemaphore([CudaTemplateArgument] cuda_thread_scope scope, nint desired) { }
                [CudaName("release")] public void release() { }
                [CudaName("acquire")] public void acquire() { }
            }

            [CudaName("cuda::counting_semaphore")]
            public sealed class CudaCountingSemaphore
            {
                public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope) { }
                public CudaCountingSemaphore([CudaTemplateArgument] cuda_thread_scope scope, nint desired) { }
                public CudaCountingSemaphore(
                    [CudaTemplateArgument] cuda_thread_scope scope,
                    nint desired,
                    [CudaTemplateArgument] nint leastMaxValue) { }
                [CudaName("release")] public void release(nint update) { }
            }

            [CudaName("cuda::pipeline_shared_state")]
            public struct CudaPipelineSharedState
            {
                public CudaPipelineSharedState([CudaTemplateArgument] int stages) { }
            }

            [CudaName("cuda::pipeline")]
            public struct CudaPipeline
            {
                [CudaName("producer_acquire")] public void producer_acquire() { }
            }

            [CudaName("cuda::device::lane_mask")]
            public readonly struct lane_mask
            {
                public lane_mask() { }
                public lane_mask(uint bits) { }
                [CudaName("all")] public static lane_mask all() => default;
                [CudaName("operator uint32_t")] public static explicit operator uint(lane_mask mask) => 0u;
            }

            [CudaName("cuda::device::warp_shuffle_result")]
            public readonly struct warp_shuffle_result<T>
            {
                public readonly T data;
                public readonly bool pred;
                [CudaName("operator T")] public static implicit operator T(warp_shuffle_result<T> result) => result.data;
            }

            [CudaName("cuda::arch_traits")]
            public readonly struct arch_traits
            {
                [CudaName("max_threads_per_block")] public readonly int max_threads_per_block;
            }

            public static unsafe partial class CudaCalls
            {
                [CudaName("<<<grid, block, sharedBytes, stream>>>")]
                public static void launch(dim3 grid, dim3 block, int sharedBytes, cudaStream_t stream, Action kernel) { }

                [CudaName("__nv_fp128_add")]
                public static __float128 __nv_fp128_add(__float128 a, __float128 b) => a;

                [CudaName("__nv_fp128_sin")]
                public static __float128 __nv_fp128_sin(__float128 a) => a;

                [CudaName("cuda::std::sin")]
                public static CudaComplexFloat sin(CudaComplexFloat value) => value;

                [CudaName("cuda::std::exp")]
                public static CudaComplexDouble exp(CudaComplexDouble value) => value;

                [CudaName("cuda::std::polar")]
                public static CudaComplexFloat polar(float r, float theta) => default;

                [CudaName("cuda::std::abs")]
                public static float abs(CudaComplexFloat value) => 0f;

                [CudaName("tex2D")]
                public static float tex2D(cudaTextureObject_t obj, float x, float y) => 0f;

                [CudaName("surf2Dread")]
                public static float surf2Dread(cudaSurfaceObject_t obj, int x, int y) => 0f;

                [CudaName("cudaCreateTextureObject")]
                public static int cudaCreateTextureObject(out cudaTextureObject_t obj, cudaChannelFormatKind kind) { obj = default; return 0; }

                [CudaName("cuMemMapArrayAsync")]
                public static int cuMemMapArrayAsync(CUarraySparseSubresourceType type) => 0;

                [CudaName("nvcuda::wmma::fill_fragment")]
                public static void fill_fragment<TUse, TShape, TElement, TLayout>(
                    ref fragment<TUse, TShape, TElement, TLayout> frag, TElement v) { }

                [CudaName("nvcuda::wmma::load_matrix_sync")]
                public static void load_matrix_sync<TUse, TShape, TElement, TLayout>(
                    ref fragment<TUse, TShape, TElement, TLayout> frag, TElement* ptr, uint ldm) { }

                [CudaName("nvcuda::wmma::mma_sync")]
                public static void mma_sync<TShape, TE, TL1, TL2, TOut>(
                    ref fragment<accumulator, TShape, TOut, no_layout> d,
                    in fragment<matrix_a, TShape, TE, TL1> a,
                    in fragment<matrix_b, TShape, TE, TL2> b,
                    in fragment<accumulator, TShape, TOut, no_layout> c) { }

                [CudaName("nvcuda::wmma::experimental::bmma_sync")]
                public static void bmma_sync<TShape, TE, TL1, TL2, TOut>(
                    ref fragment<accumulator, TShape, TOut, no_layout> d,
                    in fragment<matrix_a, TShape, TE, TL1> a,
                    in fragment<matrix_b, TShape, TE, TL2> b,
                    in fragment<accumulator, TShape, TOut, no_layout> c) { }

                [CudaName("nvcuda::wmma::store_matrix_sync")]
                public static void store_matrix_sync<TShape, TElement>(
                    TElement* ptr, in fragment<accumulator, TShape, TElement, no_layout> frag, uint ldm) { }

                [CudaName("cuda::tiles::zeros")]
                public static tile<T, TShape> zeros<T, TShape>() => default;

                [CudaName("cooperative_groups::this_cluster")]
                public static cluster_group this_cluster() => default;

                [CudaName("cooperative_groups::this_thread_block")]
                public static thread_block this_thread_block() => default;

                [CudaName("cooperative_groups::reduce")]
                public static T reduce<TGroup, T, TOp>(TGroup group, T value, TOp op) => value;

                [CudaName("cooperative_groups::reduce_store_async")]
                public static void reduce_store_async<TGroup, T, TOp>(TGroup group, T* dst, T value, TOp op) { }

                [CudaName("cooperative_groups::inclusive_scan")]
                public static T inclusive_scan<TGroup, T, TOp>(TGroup group, T value, TOp op) => value;

                [CudaName("cooperative_groups::exclusive_scan_update")]
                public static T exclusive_scan_update<TGroup, T, TOp>(TGroup group, ref T dst, T value, TOp op) => value;

                [CudaName("cooperative_groups::memcpy_async")]
                public static void memcpy_async<TGroup>(TGroup group, void* dst, void* src, nuint bytes) { }

                [CudaName("cooperative_groups::wait_prior")]
                public static void wait_prior<TGroup>(TGroup group, nuint n) { }

                [CudaName("printf")]
                public static int printf(string format, params object[] args) => 0;

                [CudaName("assert")]
                public static void assert(bool condition) { }

                [CudaName("__brkpt")]
                public static void __brkpt() { }

                [CudaName("__prof_trigger")]
                public static void __prof_trigger(int counter) { }

                [CudaName("cudaGraphSetConditional")]
                public static void cudaGraphSetConditional(cudaGraphConditionalHandle handle, uint value) { }

                [CudaName("cudaGraphLaunch")]
                public static int cudaGraphLaunch(cudaGraphExec_t? graphExec, cudaStream_t stream) => 0;

                [CudaName("__mbarrier_init")]
                public static void __mbarrier_init(ref __mbarrier_t bar, uint expectedCount) { }

                [CudaName("cuda::make_pipeline")]
                public static CudaPipeline make_pipeline() => default;

                [CudaName("cuda::memcpy_async")]
                public static void memcpy_async(void* dst, void* src, aligned_size_t bytes, ref CudaPipeline pipe) { }

                [CudaName("cuTensorMapEncodeTiled")]
                public static int cuTensorMapEncodeTiled(out CUtensorMap map, CUtensorMapDataType type) { map = default; return 0; }

                [CudaName("cuda::device::experimental::cp_async_bulk_tensor_2d_global_to_shared")]
                public static void cp_async_bulk_tensor_2d_global_to_shared(
                    void* dst, in CUtensorMap map, int c0, int c1, ref CudaBarrier bar) { }

                [CudaName("cuda::device::experimental::fence_proxy_async_shared_cta")]
                public static void fence_proxy_async_shared_cta() { }

                [CudaName("cuda::ptx::fence_proxy_async")]
                public static void fence_proxy_async() { }

                [CudaName("cuda::device::warp_shuffle_idx")]
                public static warp_shuffle_result<T> warp_shuffle_idx<T>(
                    in T value, int srcLane, [CudaTemplateArgument] int width = 32) => default;

                [CudaName("cuda::device::warp_match_all")]
                public static bool warp_match_all<T>(in T value, lane_mask mask) => false;

                [CudaName("cuda::std::assume_aligned")]
                public static T* assume_aligned<T>([CudaTemplateArgument] nuint alignment, T* address) => address;

                [CudaName("cuda::std::bit_cast")]
                public static TTo bit_cast<TTo, TFrom>(TFrom value) => default!;

                [CudaName("cuda::std::terminate")]
                public static void terminate() { }

                [CudaName("cuda::atomic_thread_fence")]
                public static void atomic_thread_fence(cuda_memory_order order, cuda_thread_scope scope) { }

                [CudaName("cuda::device::current_arch_traits")]
                public static arch_traits current_arch_traits() => default;

                [CudaName("cuda::device::is_address_from")]
                public static bool is_address_from(void* address, cuda_device_address_space space) => false;

                [CudaName("cuda::device::is_object_from")]
                public static bool is_object_from<T>(ref T obj, cuda_device_address_space space) => false;

                [CudaName("&")]
                public static T* make_ptr<T>(ReadOnlyMemory<T> memory) => null;
            }
        }
        """;

    private static CudaTranspilationResult TranspileModule(string members) => CudaTestCompiler.Transpile(
        $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        {{Stubs}}

        [TranspileToCUDA]
        public static unsafe class Module
        {
            {{members}}
        }
        """,
        new CudaTranspilationOptions { EmitLineDirectives = false });

    private static string Translate(string members) => CudaTestCompiler.Translated(TranspileModule(members));

    private static CudaTranspilationResult AssertTemplateRefusal(string members)
    {
        var result = TranspileModule(members);
        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA072", StringComparison.Ordinal));
        return result;
    }

    [Fact]
    public void Float128OperatorsConversionsAndFp128CallsIncludeHeader()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(double* output, __float128 a, __float128 b)
            {
                __float128 c = a + b - (-a);
                c = c * (__float128)2.0 / (__float128)3;
                c++;
                var sum = CudaCalls.__nv_fp128_add(c, CudaCalls.__nv_fp128_sin(b));
                if (sum >= a && sum < b)
                    output[0] = (double)sum;
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <crt/device_fp128_functions.h>",
            "__nv_fp128_add(",
            "__nv_fp128_sin(",
            "static_cast<double>(");
    }

    [Fact]
    public void StdComplexFloatAndDoubleOperatorsConversionsAndHeadersWork()
    {
        var floatResult = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(float* output, float x, float y)
            {
                var z1 = new CudaComplexFloat(x, y);
                var z2 = new CudaComplexFloat(x) + 1.0f;
                var z3 = CudaCalls.sin(2.0f + (-z1) * z2);
                var d = CudaCalls.exp((CudaComplexDouble)z3);
                output[0] = z3.real() + z3.imag() + CudaCalls.abs(CudaCalls.polar(x, y)) + (float)d.real();
            }
            """);
        Assert.Contains("#include <cuda/std/complex>", floatResult, StringComparison.Ordinal);
        Assert.DoesNotContain("#include <cuda_fp16.h>", floatResult, StringComparison.Ordinal);
        CudaTestCompiler.AssertContains(
            floatResult,
            "cuda::std::complex<float>(",
            "static_cast<cuda::std::complex<double>>(",
            "cuda::std::sin(",
            "cuda::std::exp(",
            "cuda::std::polar(",
            "cuda::std::abs(");
    }

    [Fact]
    public void StdComplexHalfAndBFloat16IncludePrecisionHeaders()
    {
        var halfBfResult = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(Half* outH, BFloat16* outB, Half h, BFloat16 b)
            {
                var zh = new CudaComplexHalf(h, h);
                var zh2 = (zh + zh - zh) * zh / zh;
                var zb = new CudaComplexBFloat16(b, b);
                var zb2 = (zb + zb - zb) * zb / zb;
                outH[0] = zh2.real();
                outB[0] = zb2.imag();
            }
            """);
        CudaTestCompiler.AssertContains(
            halfBfResult,
            "#include <cuda/std/complex>",
            "#include <cuda_fp16.h>",
            "#include <cuda_bf16.h>",
            "cuda::std::complex<__half>(",
            "cuda::std::complex<__nv_bfloat16>(");
    }

    [Fact]
    public void TexturesAndSurfacesDeviceCallsAndEnumConstantsWork()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(
                float* output,
                cudaTextureObject_t tex,
                cudaSurfaceObject_t surf,
                cudaChannelFormatKind* kindOut,
                CUarraySparseSubresourceType* sparseOut)
            {
                kindOut[0] = cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4;
                sparseOut[0] = CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL;
                output[0] = CudaCalls.tex2D(tex, 0.5f, 0.5f) + CudaCalls.surf2Dread(surf, 0, 0);
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <cuda.h>",
            "cudaChannelFormatKindSignedBlockCompressed4",
            "CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL",
            "tex2D(",
            "surf2Dread(");
    }

    [Fact]
    public void HostOnlyTextureDriverAndTensorMapApisAreRefusedInDeviceCode()
    {
        var texCreate = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                cudaTextureObject_t created;
                _ = CudaCalls.cudaCreateTextureObject(out created, cudaChannelFormatKind.cudaChannelFormatKindSignedBlockCompressed4);
            }
            """);
        CudaTestCompiler.AssertRefused(texCreate, "CS2CUDA005");

        var sparseMap = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                _ = CudaCalls.cuMemMapArrayAsync(CUarraySparseSubresourceType.CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL);
            }
            """);
        CudaTestCompiler.AssertRefused(sparseMap, "CS2CUDA005");

        var tmaEncode = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                CUtensorMap map;
                _ = CudaCalls.cuTensorMapEncodeTiled(out map, CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_FLOAT32);
            }
            """);
        CudaTestCompiler.AssertRefused(tmaEncode, "CS2CUDA005");
    }

    [Fact]
    public void WmmaFragmentsAndSyncOpsIncludeMmaHeader()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(float* aPtr, float* bPtr, float* cPtr)
            {
                fragment<matrix_a, m16n16k16, float, row_major> a = default;
                fragment<matrix_b, m16n16k16, float, col_major> b = default;
                fragment<accumulator, m16n16k16, float, no_layout> c = default;
                CudaCalls.fill_fragment(ref c, 0f);
                CudaCalls.load_matrix_sync(ref a, aPtr, 16u);
                CudaCalls.load_matrix_sync(ref b, bPtr, 16u);
                CudaCalls.mma_sync(ref c, in a, in b, in c);
                CudaCalls.bmma_sync(ref c, in a, in b, in c);
                CudaCalls.store_matrix_sync(cPtr, in c, 16u);
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <mma.h>",
            "nvcuda::wmma::mma_sync(",
            "nvcuda::wmma::experimental::bmma_sync(");
    }

    [Fact]
    public void TileOperatorsAndViewsIncludeTileHeader()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(Memory<float> data, int* flag)
            {
                var shape = new extents(4, 4);
                var span = new tensor_span<float>(data, shape);
                var view = new partition_view<float>(span, shape);
                _ = view;
                var a = CudaCalls.zeros<float, Dim16>();
                var b = a + 1.0f;
                var c = (2.0f + a) * b - a / b;
                var eq = c == a;
                var neq = c != b;
                var lt = a < b;
                var le = a <= b;
                var gt = a > b;
                var ge = a >= b;
                _ = eq;
                _ = neq;
                _ = lt;
                _ = le;
                _ = gt;
                _ = ge;
                flag[0] = 1;
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include \"cuda_tile.h\"",
            "cuda::tiles::extents{",
            "cuda::tiles::tensor_span{",
            "cuda::tiles::partition_view{",
            "cuda::tiles::zeros<cuda::tiles::tile<float, 16>>()");
    }

    [Fact]
    public void CooperativeGroupsCollectivesAndClusterGroupIncludeAllSubHeaders()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(int* dst, int* src, int val)
            {
                var cluster = CudaCalls.this_cluster();
                var block = CudaCalls.this_thread_block();
                var op = default(plus<int>);
                int r = CudaCalls.reduce(cluster, val, op);
                CudaCalls.reduce_store_async(block, dst, r, op);
                int s1 = CudaCalls.inclusive_scan(block, r, op);
                int s2 = CudaCalls.exclusive_scan_update(block, ref dst[0], s1, op);
                CudaCalls.memcpy_async(block, dst, src, 16);
                CudaCalls.wait_prior(block, 0);
                cluster.sync();
                dst[1] = s2;
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <cooperative_groups.h>",
            "#include <cooperative_groups/reduce.h>",
            "#include <cooperative_groups/scan.h>",
            "#include <cooperative_groups/memcpy_async.h>");
    }

    [Fact]
    public void PrintfAssertBreakptProfTriggerStreamLaunchAndDeviceGraphsWork()
    {
        var result = Translate("""
            [CudaGlobal(Name = "child")]
            public static void Child(int* outPtr) => outPtr[0] = 7;

            [CudaGlobal(Name = "parent")]
            public static void Parent(int* outPtr, cudaStream_t stream, cudaGraphExec_t? graphExec)
            {
                CudaCalls.printf("val=%d\n", outPtr[0]);
                CudaCalls.assert(outPtr != null);
                CudaCalls.__brkpt();
                CudaCalls.__prof_trigger(1);
                CudaCalls.launch(new dim3(1u), new dim3(1u), 0, stream, () => Child(outPtr));
                var handle = new cudaGraphConditionalHandle(1u);
                CudaCalls.cudaGraphSetConditional(handle, 0u);
                _ = CudaCalls.cudaGraphLaunch(graphExec, stream);
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <stdio.h>",
            "#include <assert.h>",
            "__brkpt()",
            "__prof_trigger(",
            "child<<<(dim3(((unsigned int)(1u)))), (dim3(((unsigned int)(1u)))), " +
                "(0), (stream)>>>(outPtr)",
            "cudaGraphConditionalHandle handle = cudaGraphConditionalHandle(((unsigned int)(1u)));",
            "cudaGraphSetConditional(handle,",
            "cudaGraphLaunch(graphExec, stream)");
    }

    [Fact]
    public void AsyncSyncPrimitivesTmaAndPtxEmitConcreteTemplatesAndHeaders()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(void* dst, void* src, nuint bytes, in CUtensorMap map, __mbarrier_t* mbar, CudaBarrier* bar)
            {
                CudaCalls.__mbarrier_init(ref *mbar, 1u);
                long maxBar = CudaBarrier.max();
                _ = maxBar;
                var bsem = new CudaBinarySemaphore(cuda_thread_scope.block, 1);
                bsem.acquire();
                bsem.release();
                var csem = new CudaCountingSemaphore(cuda_thread_scope.device, 0, 8);
                csem.release(1);
                var align = new aligned_size_t(16, bytes);
                var pipe = CudaCalls.make_pipeline();
                CudaCalls.memcpy_async(dst, src, align, ref pipe);
                CudaCalls.memcpy_async(dst, src, new aligned_size_t(16, bytes), ref pipe);
                CudaCalls.cp_async_bulk_tensor_2d_global_to_shared(dst, in map, 0, 0, ref *bar);
                CudaCalls.fence_proxy_async_shared_cta();
                CudaCalls.fence_proxy_async();
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <cuda_awbarrier_primitives.h>",
            "#include <cuda/semaphore>",
            "#include <cuda/barrier>",
            "#include <cuda/pipeline>",
            "#include <cuda/ptx>",
            "#include <cuda.h>");
        Assert.Matches(@"cuda::binary_semaphore<cuda::thread_scope_block> bsem = cuda::binary_semaphore<cuda::thread_scope_block>\(\(\(ptrdiff_t\)\((\(\(ptrdiff_t\)\()?1(\)\))?\)\)\);", result);
        Assert.Matches(@"cuda::counting_semaphore<cuda::thread_scope_device, 8(LL)?> csem = cuda::counting_semaphore<cuda::thread_scope_device, 8(LL)?>\(\(\(ptrdiff_t\)\((\(\(ptrdiff_t\)\()?0(\)\))?\)\)\);", result);
        Assert.Matches(@"cuda::aligned_size_t<16(u|ull)?> align = cuda::aligned_size_t<16(u|ull)?>\(\(\(size_t\)\(bytes\)\)\);", result);
        Assert.Contains("cuda::barrier<cuda::thread_scope_block>::max()", result, StringComparison.Ordinal);
    }

    [Fact]
    public void InvalidPipelineSharedStateReportsSingleTemplateDiagnostic()
    {
        var badPipe = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                var state = new CudaPipelineSharedState(0);
                _ = state;
            }
            """);
        Assert.False(badPipe.Succeeded);
        int count = badPipe.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA072", StringComparison.Ordinal));
        Assert.Equal(1, count);
    }

    [Fact]
    public void LibcuWarpLaneMaskShuffleResultMemoryArchTraitsAndReadOnlyMemoryWork()
    {
        var result = Translate("""
            [CudaGlobal(Name = "k")]
            public static void K(int* output, ReadOnlyMemory<float> roMem, float* raw)
            {
                var defaultMask = new lane_mask();
                var customMask = new lane_mask(0xFFu);
                var allMask = lane_mask.all();
                uint bits = (uint)defaultMask + (uint)customMask + (uint)allMask;
                int shuffledDefault = CudaCalls.warp_shuffle_idx(output[0], 0);
                int shuffledHalf = CudaCalls.warp_shuffle_idx(output[0], 1, 16);
                bool matched = CudaCalls.warp_match_all(shuffledDefault, allMask);
                float* aligned = CudaCalls.assume_aligned(16, raw);
                int reinterpreted = CudaCalls.bit_cast<int, float>(aligned[0]);
                CudaCalls.atomic_thread_fence(cuda_memory_order.release, cuda_thread_scope.device);
                var traits = CudaCalls.current_arch_traits();
                bool isGlobal = CudaCalls.is_address_from(raw, cuda_device_address_space.global);
                bool objGlobal = CudaCalls.is_object_from(ref output[0], cuda_device_address_space.global);
                float* roPtr = CudaCalls.make_ptr(roMem);
                if (matched && isGlobal && objGlobal && traits.max_threads_per_block > 0 && roPtr != null)
                    output[0] = (int)bits + shuffledHalf + reinterpreted;
                else
                    CudaCalls.terminate();
            }
            """);
        CudaTestCompiler.AssertContains(
            result,
            "#include <cuda/warp>",
            "#include <cuda/std/memory>",
            "#include <cuda/std/bit>",
            "#include <cuda/std/exception>",
            "#include <cuda/atomic>",
            "#include <cuda/devices>",
            "#include <cuda/memory>",
            "cuda::device::lane_mask::all()",
            "static_cast<uint32_t>(",
            "cuda::device::warp_shuffle_idx<32>(",
            "cuda::device::warp_shuffle_idx<16>(",
            "static_cast<int>(");
        Assert.DoesNotContain("static_cast<T>(", result, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplateConstructorTypesRefuseNonConstructorUses()
    {
        var semParam = AssertTemplateRefusal("""
            [CudaGlobal(Name = "k")]
            public static void K(CudaBinarySemaphore s) => s.release();
            """);
        Assert.DoesNotContain("cuda::binary_semaphore<cuda::thread_scope_block>", semParam.Source, StringComparison.Ordinal);

        var uninitCounting = AssertTemplateRefusal("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                CudaCountingSemaphore s;
                s = new CudaCountingSemaphore(cuda_thread_scope.block, 0);
                _ = s;
            }
            """);
        Assert.DoesNotContain("cuda::counting_semaphore<cuda::thread_scope_block>", uninitCounting.Source, StringComparison.Ordinal);

        var alignedField = AssertTemplateRefusal("""
            public struct Holder { public aligned_size_t Align; }
            [CudaGlobal(Name = "k")]
            public static void K(Holder h) { _ = h; }
            """);
        Assert.DoesNotContain("cuda::aligned_size_t<1>", alignedField.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void TemplateConstructorTypesRefuseCopiesAndReassignment()
    {
        AssertTemplateRefusal("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                var s1 = new CudaBinarySemaphore(cuda_thread_scope.block, 1);
                var s2 = s1;
                s2.release();
            }
            """);

        AssertTemplateRefusal("""
            [CudaGlobal(Name = "k")]
            public static void K(void* dst, void* src, nuint bytes)
            {
                var a1 = new aligned_size_t(16, bytes);
                var a2 = a1;
                var pipe = CudaCalls.make_pipeline();
                CudaCalls.memcpy_async(dst, src, a2, ref pipe);
            }
            """);

        var semReassign = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                var s = new CudaBinarySemaphore(cuda_thread_scope.block, 1);
                s = new CudaBinarySemaphore(cuda_thread_scope.block, 0);
                s.release();
            }
            """);
        Assert.False(semReassign.Succeeded);
    }

    [Fact]
    public void TileUnsignedRightShiftOperatorIsRefused()
    {
        var result = TranspileModule("""
            [CudaGlobal(Name = "k")]
            public static void K()
            {
                var a = CudaCalls.zeros<int, Dim16>();
                var b = a >>> 1;
                _ = b;
            }
            """);
        Assert.False(result.Succeeded);
    }
}
