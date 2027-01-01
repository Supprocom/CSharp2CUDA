using System.Collections.Immutable;
using System.Globalization;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Supprocom.CSharp2CUDA.LoopAnalysis;
using Supprocom.CSharp2CUDA.MarkedMethods;
using Xunit;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedContext;
using static Supprocom.CSharp2CUDA.MarkedMethods.MarkedGenericMathSpecializer;
using static Supprocom.CSharp2CUDA.Tests.CudaTestCompiler;

namespace Supprocom.CSharp2CUDA.Tests;

public sealed class CudaMarkedMethodGenericMathTests
{
    [Fact]
    public void SumGenericMethodMonomorphizesForIntDoubleAndFloat()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T Sum<T>(ReadOnlySpan<T> v) where T : INumber<T>
            {
                T s = T.Zero;
                foreach (T x in v)
                    s += x;
                return s;
            }

            [TranspileToCUDA]
            public static double Run(int[] ints, double[] doubles, float[] floats)
            {
                int si = Sum<int>(ints);
                double sd = Sum<double>(doubles);
                float sf = Sum<float>(floats);
                return si + sd + sf;
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ int Sum_int(const int* v, int v_length)",
            "int s = 0;",
            "s = csharp2cuda_i32_add(s, x);");

        AssertContains(output,
            "__device__ double Sum_double(const double* v, int v_length)",
            "double s = 0.0;",
            "s = __dadd_rn(s, x);");

        AssertContains(output,
            "__device__ float Sum_float(const float* v, int v_length)",
            "float s = 0.0f;",
            "s = __fadd_rn(s, x);");
    }

    [Fact]
    public void DotProductGenericMethodMonomorphizesForFloatAndDouble()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T Dot<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b) where T : INumber<T>
            {
                T acc = T.Zero;
                for (int i = 0; i < a.Length; i++)
                    acc += a[i] * b[i];
                return acc;
            }

            [TranspileToCUDA]
            public static double Run(float[] af, float[] bf, double[] ad, double[] bd)
            {
                return Dot<float>(af, bf) + Dot<double>(ad, bd);
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ float Dot_float(const float* a, int a_length, const float* b, int b_length)",
            "acc = __fadd_rn(acc, __fmul_rn(a[i], b[i]));",
            "__device__ double Dot_double(const double* a, int a_length, const double* b, int b_length)",
            "acc = __dadd_rn(acc, __dmul_rn(a[i], b[i]));");
    }

    [Fact]
    public void StaticAbstractConstantsResolveExactBitsAcrossNumericTypes()
    {
        var compilation = CudaTestCompiler.CreateCompilation("public static class Empty {}");
        var intType = compilation.GetSpecialType(SpecialType.System_Int32);
        var longType = compilation.GetSpecialType(SpecialType.System_Int64);
        var ulongType = compilation.GetSpecialType(SpecialType.System_UInt64);
        var sbyteType = compilation.GetSpecialType(SpecialType.System_SByte);
        var floatType = compilation.GetSpecialType(SpecialType.System_Single);
        var doubleType = compilation.GetSpecialType(SpecialType.System_Double);

        Assert.True(TryResolveStaticAbstractProperty("Zero", intType, out var iZero));
        Assert.Equal("0", iZero);
        Assert.True(TryResolveStaticAbstractProperty("One", intType, out var iOne));
        Assert.Equal("1", iOne);
        Assert.True(TryResolveStaticAbstractProperty("AdditiveIdentity", doubleType, out var dAddId));
        Assert.Equal("0.0", dAddId);
        Assert.True(TryResolveStaticAbstractProperty("MultiplicativeIdentity", floatType, out var fMulId));
        Assert.Equal("1.0f", fMulId);
        Assert.True(TryResolveStaticAbstractProperty("NegativeOne", longType, out var lNegOne));
        Assert.Equal("-1LL", lNegOne);
        Assert.True(TryResolveStaticAbstractProperty("MinValue", intType, out var iMin));
        Assert.Equal("(-2147483647 - 1)", iMin);
        Assert.True(TryResolveStaticAbstractProperty("MaxValue", ulongType, out var ulMax));
        Assert.Equal("18446744073709551615ull", ulMax);
        Assert.True(TryResolveStaticAbstractProperty("MinValue", sbyteType, out var sbMin));
        Assert.Equal("(signed char)(-128)", sbMin);

        Assert.True(TryResolveStaticAbstractProperty("NaN", doubleType, out var dNaN));
        Assert.Contains("__longlong_as_double(", dNaN, StringComparison.Ordinal);
        Assert.True(TryResolveStaticAbstractProperty("PositiveInfinity", floatType, out var fInf));
        Assert.Equal("__int_as_float(0x7f800000)", fInf);
        Assert.True(TryResolveStaticAbstractProperty("NegativeInfinity", floatType, out var fNegInf));
        Assert.Equal("__int_as_float(0xff800000)", fNegInf);
        Assert.True(TryResolveStaticAbstractProperty("Epsilon", doubleType, out var dEps));
        Assert.False(string.IsNullOrWhiteSpace(dEps));
        Assert.True(TryResolveStaticAbstractProperty("Pi", doubleType, out var dPi));
        Assert.Contains("3.141592653589793", dPi, StringComparison.Ordinal);
        Assert.True(TryResolveStaticAbstractProperty("E", doubleType, out var dE));
        Assert.Contains("2.718281828459045", dE, StringComparison.Ordinal);
        Assert.True(TryResolveStaticAbstractProperty("Tau", doubleType, out var dTau));
        Assert.Contains("6.283185307179586", dTau, StringComparison.Ordinal);
    }

    [Fact]
    public void StaticAbstractAbsChecksMinValueOverflowForSignedIntegersAndUsesFabsForFloats()
    {
        var (output, context) = EmitValidGenericMath(Methods("""
            private static T Magnitude<T>(T x) where T : INumber<T> => T.Abs(x);

            [TranspileToCUDA]
            public static double Run(int i, long l, uint u, double d, float f)
            {
                return Magnitude<int>(i) + Magnitude<long>(l) + Magnitude<uint>(u) + Magnitude<double>(d) + Magnitude<float>(f);
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ int Magnitude_int(int x, csharp2cuda_error* error)",
            "(-2147483647 - 1)",
            "csharp2cuda_i32_neg(",
            "__device__ long long Magnitude_long(long long x, csharp2cuda_error* error)",
            "(-9223372036854775807LL - 1LL)",
            "csharp2cuda_i64_neg(",
            "__device__ unsigned int Magnitude_uint(unsigned int x)",
            "__device__ double Magnitude_double(double x)",
            "fabs(x)",
            "__device__ float Magnitude_float(float x)",
            "fabsf(x)");
        Assert.Contains(context.Errors, static e => string.Equals(e.ExceptionName, "OverflowException", StringComparison.Ordinal));
    }

    [Fact]
    public void StaticAbstractCreateCheckedTruncatingSaturatingResolveExactConversions()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T CheckedConv<T, U>(U v) where T : INumberBase<T> where U : INumberBase<U> => T.CreateChecked(v);
            private static T TruncConv<T, U>(U v) where T : INumberBase<T> where U : INumberBase<U> => T.CreateTruncating(v);
            private static T SatConv<T, U>(U v) where T : INumberBase<T> where U : INumberBase<U> => T.CreateSaturating(v);

            [TranspileToCUDA]
            public static double Run(double d, long l, int i)
            {
                int a = CheckedConv<int, double>(d);
                int b = CheckedConv<int, long>(l);
                double c = CheckedConv<double, int>(i);
                int t = TruncConv<int, double>(d);
                int s = SatConv<int, long>(l);
                return a + b + c + t + s;
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ int CheckedConv_int_double(double v, csharp2cuda_error* error)",
            "-2147483649.0",
            "2147483648.0",
            "__device__ int CheckedConv_int_long(long long v, csharp2cuda_error* error)",
            "-2147483648LL",
            "__device__ double CheckedConv_double_int(int v)",
            "((double)(v))",
            "csharp2cuda_f64_to_i32(v)",
            "__device__ int SatConv_int_long(long long v)",
            "(-2147483647 - 1)");
    }

    [Fact]
    public void StaticAbstractSqrtFmaMinMaxClampSignAndPredicatesEmitExactCuda()
    {
        var (output, context) = EmitValidGenericMath(Methods("""
            private static T ExactFloatOps<T>(T a, T b, T c) where T : IFloatingPointIeee754<T>
            {
                if (T.IsNaN(a) || T.IsInfinity(b) || !T.IsFinite(c))
                    return T.Zero;
                T r = T.Sqrt(T.FusedMultiplyAdd(a, b, c));
                T m = T.Min(r, T.Max(a, b));
                return T.Clamp(m, T.Zero, T.One);
            }

            private static bool Classify<T>(T x) where T : INumber<T>
            {
                int s = T.Sign(x);
                return T.IsNegative(x) || T.IsZero(x) || s > 0;
            }

            [TranspileToCUDA]
            public static double Run(double a, double b, double c, float fa, float fb, float fc, int n)
            {
                double rd = ExactFloatOps<double>(a, b, c);
                float rf = ExactFloatOps<float>(fa, fb, fc);
                return Classify<double>(rd) && Classify<int>(n) ? rd + rf : 0.0;
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__dsqrt_rn(fma(a, b, c))",
            "__fsqrt_rn(fmaf(a, b, c))",
            "csharp2cuda_f64_min(",
            "csharp2cuda_f64_max(",
            "csharp2cuda_f32_min(",
            "csharp2cuda_f32_max(",
            "isnan(a)",
            "isinf(b)",
            "isfinite(c)",
            "__double_as_longlong(x)");
        Assert.Contains(context.Errors, static e => string.Equals(e.ExceptionName, "ArgumentException", StringComparison.Ordinal));
        Assert.Contains(context.Errors, static e => string.Equals(e.ExceptionName, "ArithmeticException", StringComparison.Ordinal));
    }

    [Fact]
    public void StaticAbstractBitOperationsEmitExactBitWidthIntrinsics()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T CountBits<T>(T x) where T : IBinaryInteger<T>
            {
                return T.PopCount(x) + T.LeadingZeroCount(x) + T.TrailingZeroCount(x);
            }

            [TranspileToCUDA]
            public static long Run(int a, ulong b, byte c)
            {
                return CountBits<int>(a) + (long)CountBits<ulong>(b) + CountBits<byte>(c);
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ int CountBits_int(int x)",
            "__popc((unsigned int)(x))",
            "__clz((int)(unsigned int)(x))",
            "__ffs((int)");

        AssertContains(output,
            "__device__ unsigned long long CountBits_ulong(unsigned long long x)",
            "__popcll((unsigned long long)(x))",
            "__clzll((long long)(unsigned long long)(x))",
            "__ffsll((long long)");

        AssertContains(output,
            "__device__ unsigned char CountBits_byte(unsigned char x)",
            "__popc((unsigned int)(unsigned char)(x))",
            "- 24",
            "? 8 :");
    }

    [Fact]
    public void NonExactGenericMathTranscendentalsAreRefusedWithCS2CUDA061()
    {
        var (_, context) = AnalyzeAndEmitGenericMath(Methods("""
            private static T BadExp<T>(T x) where T : IExponentialFunctions<T> => T.Exp(x);
            private static T BadSin<T>(T x) where T : ITrigonometricFunctions<T> => T.Sin(x);
            private static T BadLog<T>(T x) where T : ILogarithmicFunctions<T> => T.Log(x);
            private static T BadPow<T>(T x, T y) where T : IPowerFunctions<T> => T.Pow(x, y);

            [TranspileToCUDA]
            public static double Run(double x, float f)
            {
                return BadExp<double>(x) + BadSin<float>(f) + BadLog<double>(x) + BadPow<double>(x, 2.0);
            }
            """, usings: "using System.Numerics;"), "Run");
        var cs2cuda061 = context.Diagnostics.Where(static d => string.Equals(d.Id, "CS2CUDA061", StringComparison.Ordinal)).ToList();
        Assert.Equal(4, cs2cuda061.Count);
        Assert.All(cs2cuda061, static d => Assert.Equal(DiagnosticSeverity.Error, d.Severity));
        Assert.Contains(cs2cuda061, static d => d.GetMessage(CultureInfo.InvariantCulture).Contains("Exp", StringComparison.Ordinal));
        Assert.Contains(cs2cuda061, static d => d.GetMessage(CultureInfo.InvariantCulture).Contains("Sin", StringComparison.Ordinal));
        Assert.Contains(cs2cuda061, static d => d.GetMessage(CultureInfo.InvariantCulture).Contains("Log", StringComparison.Ordinal));
        Assert.Contains(cs2cuda061, static d => d.GetMessage(CultureInfo.InvariantCulture).Contains("Pow", StringComparison.Ordinal));
    }

    [Fact]
    public void UserDefinedInterfaceClosedWorldDiscoveryEmitsSwitchDispatch()
    {
        var (compilation, context, iface, areaMethod, _) = PrepareShapeInterfaceTest();
        var dispatchPlan = RegisterUserInterface(iface, context);
        EnsureInterfaceMethodImplementationsRegistered(iface, areaMethod, context);

        Assert.Equal(2, dispatchPlan.Implementers.Length);
        Assert.Equal("Circle", dispatchPlan.Implementers[0].ConcreteType.Name);
        Assert.Equal(1, dispatchPlan.Implementers[0].DispatchTag);
        Assert.False(dispatchPlan.Implementers[0].IsValueType);
        Assert.Equal("Square", dispatchPlan.Implementers[1].ConcreteType.Name);
        Assert.Equal(2, dispatchPlan.Implementers[1].DispatchTag);
        Assert.True(dispatchPlan.Implementers[1].IsValueType);
        Assert.True(dispatchPlan.Implementers[1].NeedsHeapBox);

        var emitter = new CudaMarkedMethodEmitter(context);
        var callerPlan = BuildMethodPlan(compilation, "Compute", context);
        var dispatchCuda = emitter.EmitInterfaceMethodDispatch(iface, areaMethod, "shape", [], Location.None, callerPlan, out var usesError);
        Assert.True(usesError);
        AssertContains(dispatchCuda,
            "c2c_iface_IShape* c2c_obj_0 = shape;",
            "if (c2c_obj_0 == nullptr)",
            "switch (c2c_obj_0->type)",
            "case 1: c2c_iface_1 = Circle_Area((Circle*)(c2c_obj_0)); break;",
            "case 2: c2c_iface_1 = Square_Area(&(((c2c_box_Square*)(c2c_obj_0))->value)); break;");
    }

    [Fact]
    public void UserDefinedInterfaceStructBoxingEmitsTaggedBoxAllocation()
    {
        var (compilation, context, iface, areaMethod, squareType) = PrepareShapeInterfaceTest();
        RegisterUserInterface(iface, context);
        EnsureInterfaceMethodImplementationsRegistered(iface, areaMethod, context);

        var emitter = new CudaMarkedMethodEmitter(context);
        var decls = emitter.EmitGenericMathAndInterfacesBundle();
        AssertContains(decls, "struct c2c_iface_IShape", "struct c2c_box_Square");

        var callerPlan = BuildMethodPlan(compilation, "Compute", context);
        var boxCuda = emitter.EmitBoxStructToInterface(iface, squareType, "sq", Location.None, callerPlan);
        AssertContains(boxCuda,
            "csharp2cuda_new<c2c_box_Square>(",
            "->type = 2;",
            "->value = sq;",
            "(c2c_iface_IShape*)");
    }

    private static (CSharpCompilation Compilation, MarkedContext Context, INamedTypeSymbol Iface, IMethodSymbol AreaMethod, INamedTypeSymbol SquareType) PrepareShapeInterfaceTest()
    {
        var compilation = CreateCleanCompilation("""
            using Supprocom.CSharp2CUDA;

            public interface IShape { double Area(); }
            public sealed class Circle : IShape
            {
                public double Radius;
                public Circle(double r) { Radius = r; }
                public double Area() => 3.141592653589793 * Radius * Radius;
            }
            public struct Square : IShape
            {
                public double Side;
                public Square(double s) { Side = s; }
                public double Area() => Side * Side;
            }
            public static class InterfaceSample
            {
                [TranspileToCUDA]
                public static double Compute(double r, double s, bool pickCircle)
                {
                    IShape shape = pickCircle ? (IShape)new Circle(r) : new Square(s);
                    return shape.Area();
                }
            }
            """);
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var context = new MarkedContext(compilation, new CudaTranspilationOptions(), diagnostics);
        var iface = compilation.GetTypeByMetadataName("IShape")!;
        var areaMethods = iface.GetMembers("Area").OfType<IMethodSymbol>().ToArray();
        Assert.True(areaMethods.Length == 1);
        var areaMethod = areaMethods[0];
        var squareType = compilation.GetTypeByMetadataName("Square")!;
        return (compilation, context, iface, areaMethod, squareType);
    }

    [Fact]
    public void ConstrainedGenericUserInterfaceMonomorphizesDirectCallsWithoutSwitch()
    {
        var (output, _) = EmitValidGenericMath("""
            using Supprocom.CSharp2CUDA;

            public interface IMetric
            {
                double Measure();
            }

            public struct PointMetric : IMetric
            {
                public double X;
                public double Measure() => X;
            }

            public sealed class CircleMetric : IMetric
            {
                public double R;
                public double Measure() => R * R;
            }

            public static class GenericInterfaceSample
            {
                private static double DoubleMeasure<T>(T item) where T : IMetric => item.Measure() * 2.0;

                [TranspileToCUDA]
                public static double Run(double x)
                {
                    var p = new PointMetric { X = x };
                    var c = new CircleMetric { R = x };
                    return DoubleMeasure(p) + DoubleMeasure(c);
                }
            }
            """, "Run");

        AssertContains(output,
            "__device__ double DoubleMeasure_PointMetric(PointMetric item)",
            "__dmul_rn(PointMetric_Measure(&(item)), 2.0)",
            "__device__ double DoubleMeasure_CircleMetric(CircleMetric* item, csharp2cuda_error* error)",
            "if (item == nullptr)",
            "__dmul_rn(CircleMetric_Measure(item), 2.0)");
        Assert.DoesNotContain("switch (", output, StringComparison.Ordinal);
    }

    [Fact]
    public void NestedGenericCallPropagatesErrorParameterFromCalleeToCaller()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T Outer<T>(T x) where T : INumber<T> => Inner(x);
            private static T Inner<T>(T x) where T : INumber<T> => T.Abs(x);

            [TranspileToCUDA]
            public static double Run(int n, double d) => Outer(n) + Outer(d);
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "__device__ int Outer_int(int x, csharp2cuda_error* error);",
            "__device__ int Outer_int(int x, csharp2cuda_error* error)\n{\n    return Inner_int(x, error);",
            "__device__ int Inner_int(int x, csharp2cuda_error* error);",
            "__device__ double Outer_double(double x);",
            "return Inner_double(x);");
    }

    [Fact]
    public void CreateTruncatingFloatToSmallIntegersSaturatesLikeDotNet()
    {
        var (output, _) = EmitValidGenericMath(Methods("""
            private static T Trunc<T>(double v) where T : INumberBase<T> => T.CreateTruncating(v);

            [TranspileToCUDA]
            public static int Run(double a, double b)
            {
                byte u8 = Trunc<byte>(a);
                sbyte i8 = Trunc<sbyte>(b);
                short i16 = Trunc<short>(a);
                ushort u16 = Trunc<ushort>(b);
                return u8 + i8 + i16 + u16;
            }
            """, usings: "using System.Numerics;"), "Run");

        AssertContains(output,
            "(unsigned char)255u",
            "(signed char)127",
            "(signed char)(-128)",
            "(short)32767",
            "(unsigned short)65535u");
        Assert.DoesNotContain("csharp2cuda_f64_to_u8", output, StringComparison.Ordinal);
        Assert.DoesNotContain("csharp2cuda_f64_to_i8", output, StringComparison.Ordinal);
    }

    [Fact]
    public void UserInterfaceStaticAbstractExpIsNotRefusedAsNonExactMath()
    {
        var (output, context) = EmitValidGenericMath("""
            using Supprocom.CSharp2CUDA;

            public interface ICustom
            {
                static abstract double Exp(double x);
            }

            public struct CustomOp : ICustom
            {
                public static double Exp(double x) => x + 1.0;
            }

            public static class CustomStaticSample
            {
                private static double Apply<T>(double x) where T : ICustom => T.Exp(x);

                [TranspileToCUDA]
                public static double Run(double x) => Apply<CustomOp>(x);
            }
            """, "Run");
        Assert.DoesNotContain(context.Diagnostics, static d => string.Equals(d.Id, "CS2CUDA061", StringComparison.Ordinal));
        Assert.Contains("CustomOp_Exp(x)", output, StringComparison.Ordinal);
    }

    [Fact]
    public void MonomorphizedStructRvalueReceiverBindsTempBeforeTakingAddress()
    {
        var (output, _) = EmitValidGenericMath("""
            using Supprocom.CSharp2CUDA;

            public interface IValueMetric { double Measure(); }
            public struct ValMetric : IValueMetric
            {
                public double V;
                public double Measure() => V;
            }

            public static class RvalueMetricSample
            {
                private static T MakeMetric<T>(T v) => v;
                private static double EvalRvalue<T>(T item) where T : IValueMetric => MakeMetric(item).Measure();

                [TranspileToCUDA]
                public static double Run(double x) => EvalRvalue(new ValMetric { V = x });
            }
            """, "Run");

        AssertContains(output,
            "ValMetric c2c_recv_0 = MakeMetric_ValMetric(item);",
            "ValMetric_Measure(&(c2c_recv_0))");
        Assert.DoesNotContain("&(MakeMetric_ValMetric(", output, StringComparison.Ordinal);
    }

    private static (string Output, MarkedContext Context) EmitValidGenericMath(string source, string entryMethodName)
    {
        var (output, context) = AnalyzeAndEmitGenericMath(source, entryMethodName);
        Assert.False(context.HasErrors(), FormatDiagnostics(context.Diagnostics));
        return (output, context);
    }

    private static (string Output, MarkedContext Context) AnalyzeAndEmitGenericMath(string source, string entryMethodName)
    {
        var compilation = CreateCleanCompilation(source);
        var diagnostics = ImmutableArray.CreateBuilder<Diagnostic>();
        var context = new MarkedContext(compilation, new CudaTranspilationOptions(), diagnostics);
        var callerPlan = BuildMethodPlan(compilation, entryMethodName, context);
        DiscoverGenericCallsInMethod(callerPlan, context);
        var emitter = new CudaMarkedMethodEmitter(context);
        var output = emitter.EmitGenericMathAndInterfacesBundle();
        return (output, context);
    }

    private static CSharpCompilation CreateCleanCompilation(string source)
    {
        var compilation = CudaTestCompiler.CreateCompilation(source);
        var csharpErrors = compilation.GetDiagnostics()
            .Where(static d => d.Severity == DiagnosticSeverity.Error)
            .ToList();
        Assert.Empty(csharpErrors);
        return compilation;
    }

    private static MarkedMethodPlan BuildMethodPlan(CSharpCompilation compilation, string methodName, MarkedContext context)
    {
        var tree = compilation.SyntaxTrees[0];
        var model = compilation.GetSemanticModel(tree, ignoreAccessibility: true);
        var matches = tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>()
            .Where(m => string.Equals(m.Identifier.ValueText, methodName, StringComparison.Ordinal))
            .ToArray();
        Assert.True(matches.Length == 1);
        var syntax = matches[0];
        var symbol = model.GetDeclaredSymbol(syntax)!;
        var parameters = symbol.Parameters.Select(CudaMarkedMethodTranspiler.CreateParam).ToImmutableArray();
        var (retKind, retElem, tupleFields) = CudaMarkedMethodTranspiler.ClassifyReturnType(symbol.ReturnType);
        var plan = new MarkedMethodPlan(
            symbol,
            syntax,
            model,
            symbol.Name,
            isEntryPoint: true,
            parameters,
            retKind,
            retElem,
            tupleFields);
        context.Methods[symbol] = plan;
        return plan;
    }

    private static string FormatDiagnostics(ImmutableArray<Diagnostic>.Builder diagnostics) =>
        string.Join(Environment.NewLine, diagnostics.Select(static d => d.ToString()));
}
