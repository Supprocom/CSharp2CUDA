using Microsoft.CodeAnalysis;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMemoryWarningTests
{
    private static readonly string[] MemoryWarningIds =
    [
        "CS2CUDA055",
        "CS2CUDA056",
        "CS2CUDA057",
        "CS2CUDA058",
        "CS2CUDA059",
        "CS2CUDA060"
    ];

    private const string FunctionsStubs = """
        namespace Supprocom.CSharp2CUDA.Functions
        {
            [AttributeUsage(AttributeTargets.All)]
            public sealed class CudaNameAttribute(string name) : Attribute
            {
                public string Name { get; } = name;
            }

            [CudaName("uint3")]
            public struct uint3 { public uint x; public uint y; public uint z; }

            public static unsafe class CudaCalls
            {
                [CudaName("threadIdx")] public static uint3 threadIdx => default;
                [CudaName("__shared__")] public static ref T shared<T>(string name) where T : unmanaged => throw null!;
                [CudaName("__shared__")] public static Span<T> sharedArray<T>(string name, int length) where T : unmanaged => throw null!;
                [CudaName("extern __shared__")] public static Span<T> sharedDynamic<T>(string name) where T : unmanaged => throw null!;
                [CudaName("atomicAdd")] public static int atomicAdd(ref int address, int val) => val;
                [CudaName("volatile")] public static void volatileStore(ref int address, int val) => address = val;
            }
        }
        """;

    private static string FunctionsSource(string body) =>
        """
        using System;
        using Supprocom.CSharp2CUDA;
        using Supprocom.CSharp2CUDA.Functions;

        """ + FunctionsStubs + "\n\n" + body;

    [Fact]
    public void AllSixWarningsAreEnabledByDefaultWarningsInCatalog()
    {
        foreach (var id in MemoryWarningIds)
        {
            var matches = CudaDiagnostics.All.Where(item => string.Equals(item.Id, id, StringComparison.Ordinal)).ToArray();
            Assert.True(matches.Length == 1, $"Expected exactly one descriptor for {id}, found {matches.Length}.");
            var descriptor = matches[0];
            Assert.Equal(DiagnosticSeverity.Warning, descriptor.DefaultSeverity);
            Assert.True(descriptor.IsEnabledByDefault);
        }
    }

    [Theory]
    [InlineData(
        "shared_array_write_oob",
        "Span<int> lanes = sharedArray<int>(\"lanes_buf\", 16); lanes[16] = 3;",
        "'lanes_buf' has 16 elements, and this writes element 16.")]
    [InlineData(
        "shared_array_read_negative",
        "Span<int> lanes = sharedArray<int>(\"lanes_buf\", 16); lanes[0] = 1; result[0] = lanes[-1];",
        "'lanes_buf' has 16 elements, and this reads element -1.")]
    [InlineData(
        "stackalloc_offset_alias_oob",
        "int* lanes = stackalloc int[16]; int* q = lanes + 2; q[14] = 3;",
        "has 16 elements, and this writes element 16.")]
    [InlineData(
        "stackalloc_pointer_add_deref_oob",
        "int* lanes = stackalloc int[16]; *(lanes + 16) = 3;",
        "'lanes' has 16 elements, and this writes element 16.")]
    [InlineData(
        "stackalloc_self_offset_oob",
        "int* p = stackalloc int[16]; p = p + 16; *p = 3;",
        "'p' has 16 elements, and this writes element 16.")]
    [InlineData(
        "stackalloc_pointer_oob",
        "int* buf = stackalloc int[4]; buf[4] = 7;",
        "'buf' has 4 elements, and this writes element 4.")]
    public void CS2CUDA055WarnsOnOutOfBoundsWithoutAborting(string name, string body, string expectedText)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernel(body));
        var warning = AssertSingleWarning(result, "CS2CUDA055");
        Assert.Contains(expectedText, warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
        Assert.Contains("without an error.", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CS2CUDA055WarnsOnFunctionsSharedArraySpanOob()
    {
        var source = FunctionsSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal]
                public static void K(int* result)
                {
                    Span<int> lanes = CudaCalls.sharedArray<int>("lanes_buf", 16);
                    lanes[16] = 3;
                    result[CudaCalls.threadIdx.x] = lanes[0];
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        var warning = AssertSingleWarning(result, "CS2CUDA055");
        Assert.Contains("'lanes_buf' has 16 elements, and this writes element 16.", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("shared_in_bounds", "Span<int> lanes = sharedArray<int>(\"lanes_buf\", 16); if (threadIdx.x == 0) { lanes[0] = 1; lanes[15] = 2; } __syncthreads(); if (threadIdx.x == 0) result[0] = lanes[15];")]
    [InlineData("stackalloc_offset_in_bounds", "int* lanes = stackalloc int[16]; int* q = lanes + 2; q[13] = 3; result[(int)threadIdx.x] = lanes[15];")]
    [InlineData("shared_variable_index", "Span<int> lanes = sharedArray<int>(\"lanes_buf\", 16); int i = (int)threadIdx.x; lanes[i] = 1; result[i] = lanes[i];")]
    [InlineData("stackalloc_pointer_in_bounds", "int* buf = stackalloc int[4]; buf[0] = 1; buf[3] = 2; result[(int)threadIdx.x] = buf[3];")]
    [InlineData("checked_span_stackalloc", "Span<int> buf = stackalloc int[4]; buf[3] = 1; result[(int)threadIdx.x] = buf[3];")]
    [InlineData("branch_only_advances_pointer", "int* buf = stackalloc int[4]; if (threadIdx.x == 0) buf += 4; else result[(int)threadIdx.x] = buf[0];")]
    public void CS2CUDA055DoesNotWarnWhenInBoundsOrChecked(string name, string body)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernel(body)));
    }

    [Fact]
    public void CS2CUDA055RescalesBoundsAcrossPointerCast()
    {
        const string inBounds = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct Triple { public int A; public int B; public int C; }
                [CudaGlobal]
                public static void K(int* result)
                {
                    Triple* p = stackalloc Triple[1];
                    int* q = (int*)p;
                    q[0] = 1;
                    q[1] = 2;
                    q[2] = 3;
                    result[(int)threadIdx.x] = p[0].A + p[0].B + p[0].C;
                }
            }
            """;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(inBounds));

        const string outOfBounds = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;
            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct Triple { public int A; public int B; public int C; }
                [CudaGlobal]
                public static void K(int* result)
                {
                    Triple* p = stackalloc Triple[1];
                    int* q = (int*)p;
                    q[3] = 4;
                    result[(int)threadIdx.x] = p[0].A;
                }
            }
            """;
        var warning = AssertSingleWarning(CudaTestCompiler.Transpile(outOfBounds), "CS2CUDA055");
        Assert.Contains("'p' has 3 elements, and this writes element 3.", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("shared_array_read_before_write", "Span<int> lanes = sharedArray<int>(\"lanes_buf\", 8); result[(int)threadIdx.x] = lanes[0];")]
    [InlineData("shared_scalar_read_before_write", "ref int s = ref shared<int>(\"s_val\"); result[(int)threadIdx.x] = s;")]
    [InlineData("dynamic_shared_view_read_before_write", "Span<int> v = sharedDynamic<int>(); result[(int)threadIdx.x] = v[0];")]
    [InlineData("skip_locals_init_self_assign_zero_read", "int* s = stackalloc int[8]; s = s + 0; result[(int)threadIdx.x] = s[0];", true)]
    [InlineData("shared_written_only_on_one_branch", "Span<int> s = sharedArray<int>(\"s_buf\", 8); if (result[(int)threadIdx.x] > 0) s[0] = 1; result[(int)threadIdx.x] = s[0];")]
    [InlineData("skip_locals_init_written_only_on_one_branch", "int x; int* px = &x; if (result[(int)threadIdx.x] > 0) x = 1; result[(int)threadIdx.x] = *px;", true)]
    [InlineData("skip_locals_init_stackalloc_pointer", "int* buf = stackalloc int[4]; result[(int)threadIdx.x] = buf[0];", true)]
    [InlineData("skip_locals_init_stackalloc_span", "Span<int> buf = stackalloc int[4]; result[(int)threadIdx.x] = buf[0];", true)]
    [InlineData("skip_locals_init_local_via_pointer", "int x; int* p = &x; result[(int)threadIdx.x] = *p;", true)]
    [InlineData("skip_locals_init_compound_before_write", "int* buf = stackalloc int[4]; buf[0] += 1; result[(int)threadIdx.x] = buf[0];", true)]
    [InlineData("skip_locals_init_try_copy_to_not_guaranteed", "Span<int> src = stackalloc int[4] { 1, 2, 3, 4 }; Span<int> dst = stackalloc int[4]; _ = src.TryCopyTo(dst); result[(int)threadIdx.x] = dst[0];", true)]
    public void CS2CUDA056WarnsOnUninitializedReadWithoutAborting(string name, string body, bool skipLocalsInit = false)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernel(body, skipLocalsInit));
        var warning = AssertSingleWarning(result, "CS2CUDA056");
        Assert.Contains("before any value is written", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CS2CUDA056WarnsOnFunctionsSharedBeforeWrite()
    {
        var source = FunctionsSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal]
                public static void K(int* result)
                {
                    Span<int> buf = CudaCalls.sharedArray<int>("hist", 8);
                    result[CudaCalls.threadIdx.x] = buf[0];
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        AssertSingleWarning(result, "CS2CUDA056");
    }

    [Fact]
    public void CS2CUDA056WarnsOnFunctionsSharedScalarAndDynamicBeforeWrite()
    {
        var source = FunctionsSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal]
                public static void K(int* result)
                {
                    ref int slot = ref CudaCalls.shared<int>("slot_val");
                    Span<int> dyn = CudaCalls.sharedDynamic<int>("dyn");
                    result[CudaCalls.threadIdx.x] = slot + dyn[0];
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        Assert.Equal(2, result.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA056", StringComparison.Ordinal)));
    }

    [Theory]
    [InlineData("shared_written_by_thread_zero_before_sync", "Span<int> s = sharedArray<int>(\"s_buf\", 8); if (threadIdx.x == 0) s[0] = 1; __syncthreads(); result[(int)threadIdx.x] = s[0];")]
    [InlineData("shared_written_via_ref_atomic", "ref int c = ref shared<int>(\"c_val\"); ref int r = ref c; atomicAdd(ref r, 1); result[(int)threadIdx.x] = c;")]
    [InlineData("shared_written_via_alias", "Span<int> s = sharedArray<int>(\"s_buf\", 8); Span<int> p = s; if (threadIdx.x == 0) p[0] = 1; __syncthreads(); result[(int)threadIdx.x] = s[0];")]
    [InlineData("stackalloc_without_skip_locals_init", "int* buf = stackalloc int[4]; result[(int)threadIdx.x] = buf[0];", false)]
    [InlineData("skip_locals_init_stackalloc_with_initializer", "int* buf = stackalloc int[4] { 1, 2, 3, 4 }; result[(int)threadIdx.x] = buf[0];", true)]
    [InlineData("skip_locals_init_stackalloc_written_first", "int* buf = stackalloc int[4]; buf[0] = 9; result[(int)threadIdx.x] = buf[0];", true)]
    [InlineData("dynamic_shared_view_written_before_read", "Span<int> v = sharedDynamic<int>(); if (threadIdx.x == 0) v[0] = 1; __syncthreads(); result[(int)threadIdx.x] = v[0];")]
    [InlineData("skip_locals_init_span_cleared_first", "Span<int> buf = stackalloc int[4]; buf.Clear(); result[(int)threadIdx.x] = buf[0];", true)]
    public void CS2CUDA056DoesNotWarnWhenInitialized(string name, string body, bool skipLocalsInit = false)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernel(body, skipLocalsInit)));
    }

    [Theory]
    [InlineData("read_after_block", "int* p = null; { int x = 5; p = &x; } result[(int)threadIdx.x] = *p;")]
    [InlineData("write_after_block", "int* p = null; { int x = 5; p = &x; } *p = 7;")]
    [InlineData("read_after_if", "int* p = null; if (threadIdx.x == 0) { int x = 5; p = &x; } result[(int)threadIdx.x] = *p;")]
    [InlineData("read_after_loop", "int* p = null; for (int i = 0; i < 2; i++) { int x = i; p = &x; } result[(int)threadIdx.x] = *p;")]
    [InlineData("reassigned_only_on_one_branch", "int* p = null; { int x = 5; p = &x; } if (result[(int)threadIdx.x] > 0) p = result; result[(int)threadIdx.x] = *p;")]
    [InlineData("alias_after_block", "int* q = null; { int x = 5; int* p = &x; q = p; } result[(int)threadIdx.x] = *q;")]
    public void CS2CUDA057WarnsOnDanglingLocalPointerUse(string name, string body)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernel(body));
        var warning = AssertSingleWarning(result, "CS2CUDA057");
        Assert.Contains("goes out of scope or escapes", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CS2CUDA057PreservesDanglingTargetAcrossSelfAssign()
    {
        var result = CudaTestCompiler.Transpile(GlobalKernel("int* p = null; { int x = 5; p = &x; } p = p + 0; result[(int)threadIdx.x] = *p;"));
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        var warnings = result.Diagnostics
            .Where(static d => string.Equals(d.Id, "CS2CUDA057", StringComparison.Ordinal))
            .ToArray();
        Assert.Equal(2, warnings.Length);
        Assert.All(warnings, static w => Assert.Equal(DiagnosticSeverity.Warning, w.Severity));
    }

    [Fact]
    public void CS2CUDA057WarnsOnReturnAndCallerEscape()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaDevice]
                private static int* ReturnLocal()
                {
                    int x = 1;
                    return &x;
                }

                [CudaDevice]
                private static void StoreLocal(long* outAddress)
                {
                    int y = 2;
                    outAddress[0] = (long)&y;
                }

                [CudaDevice]
                private static void StorePointerLocal(int** slot)
                {
                    int z = 3;
                    *slot = &z;
                }

                [CudaGlobal]
                public static void K(long* addresses, int** slots)
                {
                    int tid = (int)threadIdx.x;
                    _ = ReturnLocal();
                    StoreLocal(addresses + tid);
                    StorePointerLocal(slots + tid);
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        Assert.Equal(3, result.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA057", StringComparison.Ordinal)));
    }

    [Theory]
    [InlineData("used_in_same_block", "{ int x = 5; int* p = &x; result[(int)threadIdx.x] = *p; }")]
    [InlineData("copy_value_out", "int x = 5; int* p = &x; result[(int)threadIdx.x] = *p;")]
    [InlineData("reassigned_after_block", "int* p = null; { int x = 5; p = &x; } p = result + threadIdx.x; *p = 7;")]
    [InlineData("dangling_branch_returns", "int* p = result + threadIdx.x; if (threadIdx.x == 0) { int x = 5; p = &x; return; } result[(int)threadIdx.x] = *p;")]
    [InlineData("caller_element_address", "int* p = &result[(int)threadIdx.x]; *p = 7;")]
    public void CS2CUDA057DoesNotWarnWhenPointerStaysLive(string name, string body)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernel(body)));
    }

    [Theory]
    [InlineData("write_result_zero_with_tid", "result[0] = (int)threadIdx.x;", "result[CudaCalls.threadIdx.x]")]
    [InlineData("write_result_zero_constant", "result[0] = 1;", "result[CudaCalls.threadIdx.x]")]
    [InlineData("rhs_varies_address_constant", "int t = (int)threadIdx.x; result[0] = t;", "result[CudaCalls.threadIdx.x]")]
    [InlineData("shared_scalar_unguarded", "ref int s = ref shared<int>(\"s_val\"); s = (int)threadIdx.x;", "Let one thread write")]
    [InlineData("shared_array_zero_unguarded", "Span<int> s = sharedArray<int>(\"s_buf\", 8); s[0] = 1;", "s[CudaCalls.threadIdx.x]")]
    [InlineData("self_assign_zero_global_pointer", "int* p = result; p = p + 0; *p = 1;", "p[CudaCalls.threadIdx.x]")]
    [InlineData("block_idx_alone_still_races", "if (blockIdx.x == 0) result[0] = 1;", "result[CudaCalls.threadIdx.x]")]
    [InlineData("volatile_store_unguarded", "Volatile.Write(ref result[0], 1);", "CudaCalls.threadIdx.x")]
    [InlineData("multi_thread_guard_still_races", "if (threadIdx.x > 0) result[0] = 1;", "result[CudaCalls.threadIdx.x]")]
    public void CS2CUDA058WarnsOnKernelDataRaceWithoutAborting(string name, string body, string expectedSuggestion)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernel(body));
        var warning = AssertSingleWarning(result, "CS2CUDA058");
        Assert.Contains(expectedSuggestion, warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CS2CUDA058WarnsOnMemberWritesAndFunctionsVolatileStore()
    {
        var source = FunctionsSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct Cell { public int X; }

                [CudaGlobal]
                public static void K(Cell* cells, int* data)
                {
                    cells[0].X = 1;
                    (*cells).X = 2;
                    CudaCalls.volatileStore(ref data[0], 3);
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        Assert.Equal(3, result.Diagnostics.Count(static d => string.Equals(d.Id, "CS2CUDA058", StringComparison.Ordinal)));
    }

    [Fact]
    public void CS2CUDA058SuggestsFunctionsThreadIdxWhenUsingCudaCalls()
    {
        var source = FunctionsSource("""
            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal]
                public static void K(int* result)
                {
                    result[0] = (int)CudaCalls.threadIdx.x;
                }
            }
            """);
        var result = CudaTestCompiler.Transpile(source);
        var warning = AssertSingleWarning(result, "CS2CUDA058");
        Assert.Contains("result[CudaCalls.threadIdx.x]", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("indexed_by_tid", "result[(int)threadIdx.x] = 1;")]
    [InlineData("indexed_by_tid_local", "int tid = (int)threadIdx.x; result[tid] = 1;")]
    [InlineData("pointer_offset_by_tid", "int* p = result + threadIdx.x; *p = 1;")]
    [InlineData("guarded_tid_zero", "if (threadIdx.x == 0) result[0] = 1;")]
    [InlineData("guarded_bid_and_tid_zero", "if (blockIdx.x == 0 && threadIdx.x == 0) result[0] = 1;")]
    [InlineData("advancing_pointer_handle", "int* s = result; s++; s += 1; result[(int)threadIdx.x] = s == null ? 0 : 1;")]
    [InlineData("early_return_guard", "if (threadIdx.x != 0) return; result[0] = 1;")]
    [InlineData("atomic_add", "atomicAdd(ref result[0], 1);")]
    [InlineData("local_scalar_write", "int x = 0; x = 1; result[(int)threadIdx.x] = x;")]
    [InlineData("stackalloc_write", "int* buf = stackalloc int[4]; buf[0] = 1; result[(int)threadIdx.x] = buf[0];")]
    public void CS2CUDA058DoesNotWarnWhenSafeOrGuarded(string name, string body)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernel(body)));
    }

    [Fact]
    public void CS2CUDA058DoesNotWarnInDeviceHelper()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            public static unsafe class M
            {
                [CudaDevice]
                private static void WriteOne(int* target) => target[0] = 1;

                [CudaGlobal]
                public static void K(int* result) => WriteOne(result + threadIdx.x);
            }
            """;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(source));
    }

    [Theory]
    [InlineData("bytes_plus_1_to_int", "int* p = (int*)(bytes + 1); result[(int)threadIdx.x] = p[0];", "requires 4-byte alignment")]
    [InlineData("int_cast_byte_plus_1_to_int", "int* p = (int*)((byte*)result + 1); result[(int)threadIdx.x] = p[0];", "byte offset 1")]
    [InlineData("int_plus_1_to_long", "long* p = (long*)(result + 1); result[(int)threadIdx.x] = (int)p[0];", "requires 8-byte alignment")]
    [InlineData("bytes_plus_1_to_short", "short* p = (short*)(bytes + 1); result[(int)threadIdx.x] = p[0];", "requires 2-byte alignment")]
    [InlineData("local_offset_byte_to_int", "byte* b = bytes + 1; int* p = (int*)b; result[(int)threadIdx.x] = p[0];", "byte offset 1")]
    [InlineData("self_offset_byte_to_int", "byte* b = bytes + 1; b = b + 0; int* p = (int*)b; result[(int)threadIdx.x] = p[0];", "byte offset 1")]
    public void CS2CUDA059WarnsOnMisalignedPointerCast(string name, string body, string expectedText)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernelWithBytes(body));
        var warning = AssertSingleWarning(result, "CS2CUDA059");
        Assert.Contains(expectedText, warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("aligned_zero_offset", "int* p = (int*)bytes; result[(int)threadIdx.x] = p[0];")]
    [InlineData("aligned_4_offset", "int* p = (int*)(bytes + 4); result[(int)threadIdx.x] = p[0];")]
    [InlineData("round_trip_int_offset", "int* p = (int*)(byte*)(result + 1); result[(int)threadIdx.x] = p[0];")]
    [InlineData("aligned_2_offset_short", "short* p = (short*)(bytes + 2); result[(int)threadIdx.x] = p[0];")]
    [InlineData("branch_only_misaligns_byte_pointer", "byte* b = bytes; if (threadIdx.x == 0) b += 1; else { int* q = (int*)b; result[(int)threadIdx.x] = q[0]; }")]
    [InlineData("to_byte_pointer", "byte* p = (byte*)(result + 1); result[(int)threadIdx.x] = p[0];")]
    public void CS2CUDA059DoesNotWarnOnAlignedOrByteCast(string name, string body)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernelWithBytes(body)));
    }

    [Theory]
    [InlineData("single_large_stackalloc_pointer", "int* buf = stackalloc int[2048]; buf[0] = 1; result[(int)threadIdx.x] = buf[0];", "8192 bytes")]
    [InlineData("element_limit_exceeded_under_byte_limit", "byte* buf = stackalloc byte[2048]; buf[0] = 1; result[(int)threadIdx.x] = buf[0];", "1024-element safe limit")]
    [InlineData("combined_stackalloc_pointers", "int* a = stackalloc int[300]; int* b = stackalloc int[300]; int* c = stackalloc int[300]; int* d = stackalloc int[300]; int* e = stackalloc int[300]; a[0] = 1; b[0] = 1; c[0] = 1; d[0] = 1; e[0] = 1; result[(int)threadIdx.x] = a[0] + b[0] + c[0] + d[0] + e[0];", "6000 bytes")]
    public void CS2CUDA060WarnsOnExcessiveLocalStorage(string name, string body, string expectedText)
    {
        _ = name;
        var result = CudaTestCompiler.Transpile(GlobalKernel(body));
        var warning = AssertSingleWarning(result, "CS2CUDA060");
        Assert.Contains(expectedText, warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Fact]
    public void CS2CUDA060WarnsOnLargeLocalInlineArrayStruct()
    {
        const string source = """
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            public static unsafe class M
            {
                public struct Big { public fixed int Data[1025]; }

                [CudaGlobal]
                public static void K(int* result)
                {
                    Big b = default;
                    b.Data[0] = 1;
                    result[(int)threadIdx.x] = b.Data[0];
                }
            }
            """;
        var result = CudaTestCompiler.Transpile(source);
        var warning = AssertSingleWarning(result, "CS2CUDA060");
        Assert.Contains("4100 bytes", warning.GetMessage(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal);
    }

    [Theory]
    [InlineData("exact_4096_bytes_with_scalars", "int* buf = stackalloc int[1024]; int i = 0; buf[i] = 1; result[(int)threadIdx.x] = buf[i];")]
    [InlineData("local_function_not_double_counted", "int Helper() { int* h = stackalloc int[600]; h[0] = 1; return h[0]; } int* buf = stackalloc int[600]; buf[0] = Helper(); result[(int)threadIdx.x] = buf[0];")]
    [InlineData("small_stackalloc", "int* buf = stackalloc int[16]; buf[0] = 1; result[(int)threadIdx.x] = buf[0];")]
    public void CS2CUDA060DoesNotWarnWithinSafeLimit(string name, string body)
    {
        _ = name;
        AssertNoMemoryWarnings(CudaTestCompiler.Transpile(GlobalKernel(body)));
    }

    [Fact]
    public void CS2CUDA058WarnsOnBitmaskedThreadIdxEqualityGuard()
    {
        var result = CudaTestCompiler.Transpile(
            GlobalKernel("if (((int)threadIdx.x & 1) == 0) result[0] = 1;"));
        _ = AssertSingleWarning(result, "CS2CUDA058");
    }

    private static string GlobalKernel(string body, bool skipLocalsInit = false)
    {
        var attribute = skipLocalsInit
            ? "[module: System.Runtime.CompilerServices.SkipLocalsInit]\n"
            : string.Empty;
        return $$"""
            using System;
            using System.Threading;
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            {{attribute}}[TranspileToCUDA]
            public static unsafe class M
            {
                [CudaGlobal]
                public static void K(int* result)
                {
                    {{body}}
                }
            }
            """;
    }

    private static string GlobalKernelWithBytes(string body) => $$"""
        using System;
        using Supprocom.CSharp2CUDA;
        using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

        [TranspileToCUDA]
        public static unsafe class M
        {
            [CudaGlobal]
            public static void K(byte* bytes, int* result)
            {
                {{body}}
            }
        }
        """;

    private static Diagnostic AssertSingleWarning(CudaTranspilationResult result, string expectedId)
    {
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        var matches = result.Diagnostics
            .Where(d => string.Equals(d.Id, expectedId, StringComparison.Ordinal))
            .ToArray();
        Assert.True(
            matches.Length == 1,
            $"Expected exactly one {expectedId} warning, found {matches.Length}: {string.Join(Environment.NewLine, result.Diagnostics)}");
        var warning = matches[0];
        Assert.Equal(DiagnosticSeverity.Warning, warning.Severity);
        return warning;
    }

    private static void AssertNoMemoryWarnings(CudaTranspilationResult result)
    {
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        Assert.NotEmpty(result.Source);
        var found = result.Diagnostics
            .Where(static d => MemoryWarningIds.Contains(d.Id, StringComparer.Ordinal))
            .ToArray();
        Assert.True(found.Length == 0, "Unexpected memory warning(s): " + string.Join(Environment.NewLine, found.Select(static d => d.ToString())));
    }
}
