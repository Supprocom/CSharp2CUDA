using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace Supprocom.CSharp2CUDA.Tests;

// Phase 2 bonus bug fixes and exhaustive edge-case coverage for newly lowered language features.
public sealed class CudaPhase2BonusLanguageTests
{
    private static CudaTranspilationResult Transpile(string body, bool allowUnsafe = false)
    {
        var source = CudaLanguageTestHarness.WrapModule(body);
        var tree = CSharpSyntaxTree.ParseText(
            SourceText.From(source, Encoding.UTF8),
            new CSharpParseOptions(LanguageVersion.CSharp14),
            "input.cs");
        var paths = ((string)AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")!)
            .Split(Path.PathSeparator)
            .Append(typeof(CudaTranspiler).Assembly.Location)
            .Distinct(StringComparer.Ordinal);
        var references = paths.Select(static path => (MetadataReference)MetadataReference.CreateFromFile(path));
        var compilation = CSharpCompilation.Create(
            "lang_bonus",
            [tree],
            references,
            new CSharpCompilationOptions(
                OutputKind.DynamicallyLinkedLibrary,
                optimizationLevel: OptimizationLevel.Release,
                checkOverflow: false,
                allowUnsafe: allowUnsafe,
                nullableContextOptions: NullableContextOptions.Enable));
        return CudaTestCompiler.Transpile(compilation, new CudaTranspilationOptions { EmitLineDirectives = false });
    }

    private static CudaTranspilationResult AssertSucceeded(string body)
    {
        var result = Transpile(body);
        Assert.True(result.Succeeded, string.Join(Environment.NewLine, result.Diagnostics));
        return result;
    }

    [Fact]
    public void ObsoleteAndSuppressMessageAttributesAreAcceptedOnDeviceMethods()
    {
        var result = AssertSucceeded("""
            [System.Obsolete("old")]
            [System.Diagnostics.CodeAnalysis.SuppressMessage("Style", "IDE0060")]
            [CudaDevice]
            static int Helper(int x) => x + 1;
            [CudaDevice]
            static long Run(int a, int b) => Helper(a);
            """);
        Assert.Contains("__device__ int Helper(int x)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnsupportedMethodImplOptionIsStillRefusedOnDeviceMethods()
    {
        var result = Transpile("""
            [System.Runtime.CompilerServices.MethodImpl(System.Runtime.CompilerServices.MethodImplOptions.Synchronized)]
            [CudaDevice]
            static int Helper(int x) => x + 1;
            """);
        Assert.False(result.Succeeded);
        Assert.Contains(result.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA005", StringComparison.Ordinal));
    }

    [Fact]
    public void PropertyGetterThroughGenericInterfaceConstraintEmitsPerTypeFunction()
    {
        var result = AssertSucceeded("""
            interface IDouble { double Val { get; } }
            struct A : IDouble { public double Val => 1.5; }
            struct B : IDouble { public double Val => 2.25; }
            [CudaDevice] static double Read<T>(T v) where T : struct, IDouble => v.Val;
            [CudaDevice] static double Run() => Read(new A()) + Read(new B());
            """);
        Assert.Contains("1.5", result.Source, StringComparison.Ordinal);
        Assert.Contains("2.25", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void IsNullAndIsNotNullOnReadOnlyArrayViewDoNotCreateMutableTemp()
    {
        var result = AssertSucceeded("""
            [CudaDevice] static int Run(int[]? a) => a is null ? 0 : (a is not null ? a[0] : -1);
            """);
        Assert.Contains("(a).is_null", result.Source, StringComparison.Ordinal);
        Assert.Contains("!((a).is_null)", result.Source, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_array_view<int> csharp2cuda_temp_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticAbstractProducesDistinctFunctionsForTwoTypeArguments()
    {
        var result = AssertSucceeded("""
            interface IN { static abstract int N { get; } }
            struct Four : IN { public static int N => 4; }
            struct Five : IN { public static int N => 5; }
            [CudaDevice] static int Scale<T>(int a) where T : IN => a * T.N;
            [CudaDevice] static long Run(int a, int b) => Scale<Four>(a) * 100 + Scale<Five>(a);
            """);
        Assert.Contains("return 4;", result.Source, StringComparison.Ordinal);
        Assert.Contains("return 5;", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void AllSixBitConverterMethodsEmitExactIntrinsics()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static long Run(float f, double d, int i, uint u, long l)
            {
                uint uf = System.BitConverter.SingleToUInt32Bits(f);
                float rf = System.BitConverter.UInt32BitsToSingle(uf + u);
                int si = System.BitConverter.SingleToInt32Bits(rf);
                float rf2 = System.BitConverter.Int32BitsToSingle(si + i);
                long ld = System.BitConverter.DoubleToInt64Bits(d + rf2);
                double rd = System.BitConverter.Int64BitsToDouble(ld + l);
                return System.BitConverter.DoubleToInt64Bits(rd);
            }
            """);
        Assert.Contains("__float_as_uint", result.Source, StringComparison.Ordinal);
        Assert.Contains("__uint_as_float", result.Source, StringComparison.Ordinal);
        Assert.Contains("__float_as_int", result.Source, StringComparison.Ordinal);
        Assert.Contains("__int_as_float", result.Source, StringComparison.Ordinal);
        Assert.Contains("__double_as_longlong", result.Source, StringComparison.Ordinal);
        Assert.Contains("__longlong_as_double", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void CompareToSupportsAllTwelvePrimitiveTypes()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static int Run(
                int i, uint u, long l, ulong ul, bool b,
                byte by, sbyte sb, short s, ushort us, char c,
                float f, double d)
            {
                return i.CompareTo(0)
                    + u.CompareTo(0u)
                    + l.CompareTo(0L)
                    + ul.CompareTo(0UL)
                    + b.CompareTo(false)
                    + by.CompareTo((byte)0)
                    + sb.CompareTo((sbyte)0)
                    + s.CompareTo((short)0)
                    + us.CompareTo((ushort)0)
                    + c.CompareTo('\0')
                    + f.CompareTo(0f)
                    + d.CompareTo(0d);
            }
            """);
        Assert.Contains("isnan", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void SystemNumericsOperatorInterfacesSupportCorePrimitives()
    {
        var result = AssertSucceeded("""
            [CudaDevice] static T Add<T>(T a, T b) where T : System.Numerics.IAdditionOperators<T, T, T> => a + b;
            [CudaDevice] static T Sub<T>(T a, T b) where T : System.Numerics.ISubtractionOperators<T, T, T> => a - b;
            [CudaDevice] static T Mul<T>(T a, T b) where T : System.Numerics.IMultiplyOperators<T, T, T> => a * b;
            [CudaDevice] static T Div<T>(T a, T b) where T : System.Numerics.IDivisionOperators<T, T, T> => a / b;
            [CudaDevice] static T Mod<T>(T a, T b) where T : System.Numerics.IModulusOperators<T, T, T> => a % b;
            [CudaDevice] static T Neg<T>(T a) where T : System.Numerics.IUnaryNegationOperators<T, T> => -a;
            [CudaDevice] static bool Lt<T>(T a, T b) where T : System.Numerics.IComparisonOperators<T, T, bool> => a < b;
            [CudaDevice] static bool Eq<T>(T a, T b) where T : System.Numerics.IEqualityOperators<T, T, bool> => a == b;
            [CudaDevice]
            static double Run(int a, uint u, long l, ulong ul, float f, double d)
            {
                return Add(a, 1) + Add(f, 1f) + Sub(u, 1u) + Mul(l, 2L) + Div(ul, 2UL)
                    + Mod(a, 3) + Neg(a) + (Lt(f, 1f) ? 1 : 0) + (Eq(d, 2d) ? 1 : 0);
            }
            """);
        Assert.Contains("__fadd_rn", result.Source, StringComparison.Ordinal);
        Assert.Contains("csharp2cuda_i32_add", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void GotoDefaultLowersToLabel()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static int Run(int a)
            {
                int s = 0;
                switch (a)
                {
                    case 1:
                        s = 10;
                        goto default;
                    default:
                        s += 5;
                        break;
                }
                return s;
            }
            """);
        Assert.Contains("goto csharp2cuda_switch_", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnicodeFunctionParameterAndLabelNamesMangleDeterministically()
    {
        var result = AssertSucceeded("""
            [CudaDevice] static int Calc(int ŝ) { int r = ŝ; goto λ; λ: return r; }
            [CudaDevice] static int Run(int a) => Calc(a);
            """);
        Assert.Contains("__device__ int Calc(", result.Source, StringComparison.Ordinal);
        Assert.Contains("goto ", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnsafeAddOnReadOnlySpanStillRejectsMutation()
    {
        var result = Transpile("""
            [CudaDevice]
            static void Bad(System.ReadOnlySpan<int> s)
            {
                ref int r = ref System.Runtime.CompilerServices.Unsafe.Add(
                    ref System.Runtime.CompilerServices.Unsafe.AsRef(in s[0]),
                    1);
                r = 5;
            }
            """);
        Assert.False(result.Succeeded);
    }

    [Fact]
    public void UnsafeIsAddressLessThanOnDistinctStackAllocsIsRefused()
    {
        var result = Transpile("""
            [CudaDevice]
            static bool Bad()
            {
                System.Span<int> a = stackalloc int[2];
                System.Span<int> b = stackalloc int[2];
                return System.Runtime.CompilerServices.Unsafe.IsAddressLessThan(ref a[0], ref b[0]);
            }
            """);
        Assert.False(result.Succeeded);
    }

    [Fact]
    public void UnsafeAddIntoAtomicAddOnStackAllocIsRefused()
    {
        var result = CudaTestCompiler.Transpile("""
            using Supprocom.CSharp2CUDA;
            using static Supprocom.CSharp2CUDA.Functions.CudaCalls;

            [TranspileToCUDA]
            internal static class M
            {
                [CudaDevice]
                static int Bad()
                {
                    System.Span<int> a = stackalloc int[2];
                    ref int r = ref System.Runtime.CompilerServices.Unsafe.Add(ref a[0], 1);
                    return atomicAdd(ref r, 1);
                }
            }
            """, new CudaTranspilationOptions { EmitLineDirectives = false });
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void UnsafeByteOffsetOnUnrelatedRefParamsIsRefused()
    {
        var result = Transpile("""
            [CudaDevice]
            static long Bad(ref int a, ref int b) =>
                (long)System.Runtime.CompilerServices.Unsafe.ByteOffset(ref a, ref b);
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void UnsafeByteOffsetOnSpanAndScalarRefParamIsRefused()
    {
        var result = Transpile("""
            [CudaDevice]
            static long Bad(System.Span<int> s, ref int x) =>
                (long)System.Runtime.CompilerServices.Unsafe.ByteOffset(ref s[0], ref x);
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void UnsafeByteOffsetOnUserDefinedIndexerIsRefused()
    {
        var result = Transpile("""
            unsafe struct TwoArrays
            {
                public int* A;
                public int* B;
                public ref int this[int i]
                {
                    get
                    {
                        if (i == 0)
                            return ref *A;
                        return ref *B;
                    }
                }
            }
            [CudaDevice]
            static long Bad(TwoArrays t) =>
                (long)System.Runtime.CompilerServices.Unsafe.ByteOffset(ref t[0], ref t[1]);
            """, allowUnsafe: true);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
        Assert.Contains(
            result.Diagnostics,
            static d => string.Equals(d.Id, "CS2CUDA005", StringComparison.Ordinal) &&
                d.GetMessage(System.Globalization.CultureInfo.InvariantCulture)
                    .Contains("InvocationExpression", StringComparison.Ordinal));
    }

    [Fact]
    public void LocalFunctionSingleVariableDesignationIsRegistered()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static int Run(int a)
            {
                int Inner(int v)
                {
                    if (v is var y)
                        return y;
                    return 0;
                }
                return Inner(a);
            }
            """);
        Assert.Contains("int y =", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void UnsafeByteOffsetOnSameSpanParamWithPureIndicesSucceeds()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static long Good(System.Span<int> s) =>
                (long)System.Runtime.CompilerServices.Unsafe.ByteOffset(ref s[1], ref s[3]);
            """);
        Assert.Contains("(const char*)", result.Source, StringComparison.Ordinal);
    }

    [Fact]
    public void OpenGenericGlobalKernelOnModuleIsRefused()
    {
        var result = Transpile("""
            [CudaGlobal] public static void K<T>(T x) { }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA029");
    }

    [Fact]
    public void UnicodeIdentifierCollidingWithMangledAsciiLocalIsRefused()
    {
        var result = Transpile("""
            [CudaDevice]
            static int Bad()
            {
                int ŝ = 5;
                int cs2cu_x015d = 6;
                return ŝ + cs2cu_x015d;
            }
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA011");
    }

    [Fact]
    public void UnsafeSizeOfManagedArrayIsRefused()
    {
        var result = Transpile("""
            [CudaDevice]
            static int Bad() => System.Runtime.CompilerServices.Unsafe.SizeOf<int[]>();
            """);
        CudaTestCompiler.AssertRefused(result, "CS2CUDA005");
    }

    [Fact]
    public void CompareToEdgeCasesVerifyNaNOrderNegativeZeroAndNarrowBounds()
    {
        var result = AssertSucceeded("""
            [CudaDevice]
            static int Run(float f, double d, short s)
            {
                return f.CompareTo(float.NaN)
                    + double.NaN.CompareTo(d)
                    + (-0.0).CompareTo(0.0)
                    + short.MinValue.CompareTo(short.MaxValue)
                    + s.CompareTo(short.MinValue);
            }
            """);
        Assert.Contains("isnan", result.Source, StringComparison.Ordinal);
        Assert.Contains("((int)(", result.Source, StringComparison.Ordinal);
    }
}
